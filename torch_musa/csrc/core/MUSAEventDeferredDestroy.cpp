#include "torch_musa/csrc/core/MUSAEventDeferredDestroy.h"

#include <mutex>
#include <vector>

#include "torch_musa/csrc/core/MUSAGuard.h"

namespace at::musa::detail {
namespace {

struct DeferredEvent {
  musaEvent_t event;
  c10::DeviceIndex device_index;
};

enum class QueryResult {
  kReady,
  kPending,
  kFailed,
};

QueryResult queryEvent(musaEvent_t event) noexcept {
  const musaError_t status = musaEventQuery(event);
  if (status == musaSuccess) {
    return QueryResult::kReady;
  }
  (void)musaGetLastError();
  return status == musaErrorNotReady ? QueryResult::kPending
                                     : QueryResult::kFailed;
}

void destroyEvent(musaEvent_t event, c10::DeviceIndex device_index) noexcept {
  try {
    const c10::musa::MUSAGuard guard(device_index);
    if (musaEventDestroy(event) != musaSuccess) {
      (void)musaGetLastError();
    }
  } catch (...) {
  }
}

class DeferredEventQueue {
 public:
  void enqueue(musaEvent_t event, c10::DeviceIndex device_index) noexcept {
    try {
      std::vector<DeferredEvent> ready;
      std::vector<DeferredEvent> pending;
      {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& deferred : pending_) {
          switch (queryEvent(deferred.event)) {
            case QueryResult::kReady:
              ready.push_back(deferred);
              break;
            case QueryResult::kPending:
              pending.push_back(deferred);
              break;
            case QueryResult::kFailed:
              break;
          }
        }

        switch (queryEvent(event)) {
          case QueryResult::kReady:
            ready.push_back({event, device_index});
            break;
          case QueryResult::kPending:
            pending.push_back({event, device_index});
            break;
          case QueryResult::kFailed:
            break;
        }
        pending_.swap(pending);
      }

      for (const auto& deferred : ready) {
        destroyEvent(deferred.event, deferred.device_index);
      }
    } catch (...) {
      // Leaking an event is safer than destroying one that may still be
      // pending.
    }
  }

 private:
  std::mutex mutex_;
  std::vector<DeferredEvent> pending_;
};

DeferredEventQueue& deferredEventQueue() {
  // Deliberately leaked so process teardown cannot destroy events after the
  // MUSA runtime has started shutting down.
  static auto* queue = new DeferredEventQueue();
  return *queue;
}

} // namespace

void deferDestroyMUSAEvent(
    musaEvent_t event,
    c10::DeviceIndex device_index) noexcept {
  deferredEventQueue().enqueue(event, device_index);
}

} // namespace at::musa::detail
