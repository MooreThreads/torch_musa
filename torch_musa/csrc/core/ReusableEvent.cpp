#include "torch_musa/csrc/core/ReusableEvent.h"

#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "torch_musa/csrc/core/MUSAGuard.h"

namespace at::musa::detail {
namespace {

// A wait captures the record at submission. Re-recording the handle is safe
// even if the waiting stream hasn't reached that record yet. Destroying it on
// producer completion alone can strand that wait.
struct Cache {
  struct Slot {
    musaEvent_t& head;
    musaEvent_t next;
  };

  std::mutex mutex;
  std::map<unsigned, musaEvent_t> heads;
  // The device guard API returns only a raw handle on destruction. Register
  // each handle once so returning it to its original bin cannot allocate.
  std::unordered_map<musaEvent_t, Slot> slots;
};

Cache& cache(int device) {
  static auto* pools = new std::vector<Cache>(c10::musa::device_count());
  return pools->at(device);
}

} // namespace

musaError_t acquireEventForRecord(
    musaEvent_t* event,
    int device,
    unsigned flags) {
  auto& pool = cache(device);
  {
    std::lock_guard<std::mutex> lock(pool.mutex);
    auto& head = pool.heads[flags];
    if (head) {
      *event = head;
      head = pool.slots.at(head).next;
      return musaSuccess;
    }
  }

  musaEvent_t created;
  auto status = musaEventCreateWithFlags(&created, flags);
  if (status == musaSuccess) {
    try {
      std::lock_guard<std::mutex> lock(pool.mutex);
      pool.slots.emplace(created, Cache::Slot{pool.heads.at(flags), nullptr});
    } catch (...) {
      (void)musaEventDestroy(created); // Never recorded or published.
      throw;
    }
    *event = created;
  }
  return status;
}

void releaseEvent(musaEvent_t event, int device) noexcept {
  try {
    {
      auto& pool = cache(device);
      std::lock_guard<std::mutex> lock(pool.mutex);
      auto it = pool.slots.find(event);
      if (it != pool.slots.end()) {
        auto& slot = it->second;
        slot.next = std::exchange(slot.head, event);
        return;
      }
    }
    // IPC and explicit external graph events have dedicated handles.
    const c10::musa::MUSAGuard guard(device);
    TORCH_MUSA_CHECK_WARN(musaEventDestroy(event));
  } catch (...) {
    // Event destruction must not throw during runtime teardown.
  }
}

} // namespace at::musa::detail
