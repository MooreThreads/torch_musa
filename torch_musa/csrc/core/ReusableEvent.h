#pragma once

#include <musa_runtime_api.h>

namespace at::musa::detail {

// Only for a private event about to be recorded on the current device.
musaError_t acquireEventForRecord(
    musaEvent_t* event,
    int device,
    unsigned flags);
void releaseEvent(musaEvent_t event, int device) noexcept;

} // namespace at::musa::detail
