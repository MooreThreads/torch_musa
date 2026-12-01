#ifndef TORCH_MUSA_CSRC_CORE_MUSAEVENTDEFERREDDESTROY_H_
#define TORCH_MUSA_CSRC_CORE_MUSAEVENTDEFERREDDESTROY_H_

#include <musa_runtime_api.h>

#include <c10/core/Device.h>

namespace at::musa::detail {

// Takes ownership of event and destroys it only after all pending work
// finishes.
void deferDestroyMUSAEvent(
    musaEvent_t event,
    c10::DeviceIndex device_index) noexcept;

} // namespace at::musa::detail

#endif // TORCH_MUSA_CSRC_CORE_MUSAEVENTDEFERREDDESTROY_H_
