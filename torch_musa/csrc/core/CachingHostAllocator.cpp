#include "torch_musa/csrc/core/CachingHostAllocator.h"

#include <future>

#include <ATen/DeviceGuard.h>
#include <c10/util/Gauge.h>

#include "torch_musa/csrc/aten/musa/Exceptions.h"
#include "torch_musa/csrc/core/MUSAAllocatorConfig.h"
#include "torch_musa/csrc/core/MUSAGraphsC10Utils.h"
#include "torch_musa/csrc/core/Pool.h"

namespace at::musa {
namespace {

using EventPool = detail::EventPool<MUSAEvent, true>;

using Block = HostBlock<MUSAStream>;

struct MUSACachingHostAllocatorImpl
    : public CachingHostAllocatorImpl<MUSAStream, EventPool::Event> {
  void free(void* ctx) override {
    using Base = CachingHostAllocatorImpl<MUSAStream, EventPool::Event>;
    try {
      Base::free(ctx);
    } catch (...) {
      if (!c10::musa::MUSACachingAllocator::MUSAAllocatorConfig::
              pinned_free_catch_all()) {
        TORCH_WARN("Exception in pinned allocator free(), rethrowing");
        throw;
      }
      STATIC_GAUGE(pytorch.MUSACachingHostAllocator.free_fail_catch_all)
          .record(1);
      TORCH_WARN("Suppressed exception in pinned allocator free()");
    }
  }

 private:
  ska::flat_hash_map<void*, bool> use_host_register;

  void allocate_host_memory(size_t size, void** ptr) override {
    // Try the reserved pinned segment before calling the runtime allocator.
    if (get_reserve_segment().initialized()) {
      *ptr = get_reserve_segment().allocate(size);
      if (*ptr != nullptr) {
        return;
      }
    }
    allocate_host_memory_slowpath(size, ptr);
  }

  void allocate_host_memory_slowpath(size_t size, void** ptr) {
    // Pinned memory pointers allocated by any device can be directly used by
    // any other device, regardless of the current device at the time of
    // allocation, since we assume unified addressing. So we grab any existing
    // primary context, if available. See pytorch/pytorch#21081.
    // This can be a large performance hit if we cross NUMA nodes by allocating
    // and pinning memory on one side of the NUMA node and then using it on the
    // other side. Thankfully, we use one process per GPU, so we don't run into
    // this issue.
    at::OptionalDeviceGuard device_guard;
    auto primary_ctx_device_index =
        c10::musa::getDeviceIndexWithPrimaryContext();
    if (primary_ctx_device_index.has_value()) {
      device_guard.reset_device(at::Device(kMUSA, *primary_ctx_device_index));
    }

    auto start = std::chrono::steady_clock::now();
    bool use_register = c10::musa::MUSACachingAllocator::MUSAAllocatorConfig::
        pinned_use_musa_host_register();
    if (use_register) {
      allocWithMusaHostRegister(ptr, size);
    } else {
      // Use musaHostAlloc for allocating pinned memory (global lock in driver)
      if (current_stream_is_capturing_fast_path()) {
        c10::musa::MUSAStreamCaptureModeGuard g{musaStreamCaptureModeRelaxed};
        C10_MUSA_CHECK(musaHostAlloc(ptr, size, musaHostAllocDefault));
      } else {
        C10_MUSA_CHECK(musaHostAlloc(ptr, size, musaHostAllocDefault));
      }
    }

    auto end = std::chrono::steady_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    // Update the statistics on the time spent on musaHostAlloc/hostRegister
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(use_host_register.count(*ptr) == 0);
      use_host_register[*ptr] = use_register;
      stats_.host_alloc_time.increase(duration.count());
    }
  }

  void free_block(Block* block) override {
    // The reserved segment stays allocated for the lifetime of this allocator.
    if (get_reserve_segment().initialized() &&
        get_reserve_segment().owns(block->ptr_)) {
      return;
    }
    free_block_slowpath(block);
  }

  void free_block_slowpath(Block* block) {
    auto start = std::chrono::steady_clock::now();
    // Users may change the allocator config at will. torch unit tests do this.
    // However, allocations using musaHostRegister should use corresonding
    // musaHostUnregister and similarly for musaHostAlloc / musaFreeHost.
    void* ptr = block->ptr_;
    bool use_register = false;
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      TORCH_INTERNAL_ASSERT_DEBUG_ONLY(use_host_register.count(ptr) == 1);
      use_register = use_host_register[ptr];
    }
    if (use_register) {
      AT_MUSA_CHECK(musaHostUnregister(ptr));
      std::free(ptr);
    } else {
      AT_MUSA_CHECK(musaFreeHost(ptr));
    }
    auto end = std::chrono::steady_clock::now();
    auto duration =
        std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    // Update the statistics on the time spent on musaFreeHost/hostUnregister
    {
      std::lock_guard<std::mutex> g(stats_.timing_mutex_);
      use_host_register.erase(ptr);
      stats_.host_free_time.increase(duration.count());
    }
  }

  void record_stream(
      std::optional<std::vector<EventPool::Event>>& events,
      MUSAStream stream) override {
    auto event = create_event_internal(stream.device_index());
    event->record(stream);
    events->push_back(std::move(event));
  }

  bool query_event(EventPool::Event& event) override {
    musaError_t err = musaEventQuery(*event);
    if (err == musaErrorNotReady) {
      (void)musaGetLastError(); // clear MUSA error
      return false;
    } else if (err != musaSuccess) {
      C10_MUSA_CHECK(err);
    }
    return true;
  }

  bool pinned_use_background_threads() override {
    return c10::CachingAllocator::AcceleratorAllocatorConfig::
        pinned_use_background_threads();
  }

  EventPool::Event create_event_internal(DeviceIndex idx) {
    // Leak the event pool to avoid shutdown issue.
    static auto* event_pool = new EventPool();
    return event_pool->get(idx);
  }

  PinnedReserveSegment& get_reserve_segment() {
    static auto reserve_segment = [&]() {
      const auto size_mb = c10::musa::MUSACachingAllocator::
          MUSAAllocatorConfig::pinned_reserve_segment_size_mb();
      if (size_mb > 0) {
        void* ptr = nullptr;
        size_t size = size_mb * 1024 * 1024;
        allocate_host_memory_slowpath(size, &ptr);
        return PinnedReserveSegment(ptr, size);
      }
      return PinnedReserveSegment();
    }();
    return reserve_segment;
  }

  TaskThreadPool* getThreadPool() {
    static TaskThreadPool* pool = new TaskThreadPool(
        static_cast<int>(c10::musa::MUSACachingAllocator::MUSAAllocatorConfig::
                             pinned_max_register_threads()));
    return pool;
  }

  void mapPagesForRegister(
      const void* ptr,
      size_t size,
      size_t i,
      size_t numThreads,
      size_t pageSize) {
    uintptr_t start = (uintptr_t)ptr + (size * i / numThreads);
    uintptr_t end = (uintptr_t)start + (size / numThreads);
    if (i == (numThreads - 1)) {
      end = (uintptr_t)ptr + size;
    }

    // pre-fault/map the pages by setting the first byte of the page
    uintptr_t alignedStart =
        (((uintptr_t)start + pageSize - 1) & ~(pageSize - 1));
    for (uintptr_t p = alignedStart; p < ((uintptr_t)end); p += pageSize) {
      memset((void*)p, 0, 1);
    }
  }

  void allocWithMusaHostRegister(void** ptr, size_t roundSize) {
    // Here we do regular allocation, pre-fault/map the pages, and then do
    // musaHostRegister with GPU mapping flags to lock the pages, so we
    // can minimize the cost for the musa global lock.
    *ptr = std::malloc(roundSize);

    // Parallelize the mapping/registering of pages to reduce wall time
    size_t pageSize = (1 << 12); // 4kB pages
    size_t numMapThreads = c10::musa::MUSACachingAllocator::
        MUSAAllocatorConfig::pinned_num_register_threads();
    if ((numMapThreads > 1) && (roundSize >= (pageSize * numMapThreads))) {
      // parallelize the mapping of pages with a threadpool
      auto* pool = getThreadPool();
      std::vector<std::promise<void>> promises;
      std::vector<std::future<void>> futures;
      promises.reserve(numMapThreads);
      futures.reserve(numMapThreads);

      for (size_t i = 0; i < numMapThreads; i++) {
        promises.emplace_back();
        futures.push_back(promises[i].get_future());
        auto task = [this,
                     i,
                     ptr,
                     roundSize,
                     numMapThreads,
                     pageSize,
                     &promises]() mutable {
          mapPagesForRegister(
              *ptr,
              roundSize,
              i, // thread task-id
              numMapThreads,
              pageSize);
          // set the promise when mapping pages are done
          promises[i].set_value();
        };
        pool->run(task);
      }
      for (auto& future : futures) {
        future.wait();
      }
    } else {
      // Map pages in the same thread
      mapPagesForRegister(*ptr, roundSize, 0, 1, pageSize);
    }

    // Register the mapped pages using musaHostRegister.
    if (current_stream_is_capturing_fast_path()) {
      c10::musa::MUSAStreamCaptureModeGuard g{musaStreamCaptureModeRelaxed};
      AT_MUSA_CHECK(musaHostRegister(*ptr, roundSize, musaHostRegisterDefault));
    } else {
      AT_MUSA_CHECK(musaHostRegister(*ptr, roundSize, musaHostRegisterDefault));
    }
  }

  MUSAStream get_current_stream() const override {
    at::OptionalDeviceGuard device_guard;
    auto primary_ctx_device_index =
        c10::musa::getDeviceIndexWithPrimaryContext();
    if (primary_ctx_device_index.has_value()) {
      device_guard.reset_device(at::Device(kMUSA, *primary_ctx_device_index));
    }
    return at::musa::getCurrentMUSAStream();
  }

  bool stream_is_capturing(MUSAStream stream) const override {
    return c10::musa::isStreamCapturingMayInitCtx(stream);
  }
};

DECLARE_HOST_ALLOCATOR(
    MUSACachingHostAllocator,
    MUSACachingHostAllocatorImpl,
    raw_local_deleter,
    caching_host_allocator)

REGISTER_HOST_ALLOCATOR(at::kMUSA, &caching_host_allocator)

} // anonymous namespace
} // namespace at::musa
