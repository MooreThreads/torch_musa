#include <cstdint>
#include <cstdlib>
#include <cstring>

#include <c10/util/Exception.h>
#if defined(REAL_MUSA_VERSION) && REAL_MUSA_VERSION >= 5030
#include <mttx/mtToolsExt.h>
#include <musa_runtime.h>
#endif
#include <pybind11/pybind11.h>
#include <torch/csrc/utils/pybind.h>

#if defined(REAL_MUSA_VERSION) && REAL_MUSA_VERSION >= 5030
#include "torch_musa/csrc/core/MUSAException.h"
#endif

namespace py = pybind11;

namespace torch::musa {
namespace {

#if defined(REAL_MUSA_VERSION) && REAL_MUSA_VERSION >= 5030

struct RangeHandle {
  mttxRangeId_t id;
  char* msg;
};

void deviceRangeEndCallback(void* user_data) {
  auto* handle = static_cast<RangeHandle*>(user_data);
  mttxRangeEnd(handle->id);
  std::free(handle->msg);
  std::free(handle);
}

void deviceRangeStartCallback(void* user_data) {
  auto* handle = static_cast<RangeHandle*>(user_data);
  handle->id = mttxRangeStartA(handle->msg);
}

void* deviceRangeStart(const char* msg, std::intptr_t stream) {
  auto* handle = static_cast<RangeHandle*>(std::calloc(1, sizeof(RangeHandle)));
  TORCH_CHECK(handle != nullptr, "Failed to allocate an MTTX range handle");

  handle->msg = ::strdup(msg);
  if (handle->msg == nullptr) {
    std::free(handle);
    TORCH_CHECK(false, "Failed to allocate an MTTX range message");
  }

  auto error = musaLaunchHostFunc(
      reinterpret_cast<musaStream_t>(stream), deviceRangeStartCallback, handle);
  if (error != musaSuccess) {
    std::free(handle->msg);
    std::free(handle);
    C10_MUSA_CHECK(error);
  }
  return handle;
}

void deviceRangeEnd(void* handle, std::intptr_t stream) {
  C10_MUSA_CHECK(musaLaunchHostFunc(
      reinterpret_cast<musaStream_t>(stream), deviceRangeEndCallback, handle));
}

#else

// Raise RuntimeError, matching what `torch.cuda.nvtx` does when the extension
// was built without NVTX support, so CUDA-ported code that catches
// RuntimeError keeps working.
[[noreturn]] void throwMttxUnavailable() {
  C10_THROW_ERROR(
      Error,
      "MTTX requires MUSA rc5.3.0 or newer, but torch_musa was built "
      "without a supported MTTX runtime");
}

int rangePushA(const char*) {
  throwMttxUnavailable();
}

int rangePop() {
  throwMttxUnavailable();
}

std::uint64_t rangeStartA(const char*) {
  throwMttxUnavailable();
}

void rangeEnd(std::uint64_t) {
  throwMttxUnavailable();
}

void markA(const char*) {
  throwMttxUnavailable();
}

void* deviceRangeStart(const char*, std::intptr_t) {
  throwMttxUnavailable();
}

void deviceRangeEnd(void*, std::intptr_t) {
  throwMttxUnavailable();
}

#endif

} // namespace

void initMttxBindings(PyObject* module) {
  auto m = py::handle(module).cast<py::module>();
  auto mttx =
      m.def_submodule("_mttx", "MUSA Tools Extension compatible bindings");
#if defined(REAL_MUSA_VERSION) && REAL_MUSA_VERSION >= 5030
  mttx.def("rangePushA", mttxRangePushA);
  mttx.def("rangePop", mttxRangePop);
  mttx.def("rangeStartA", mttxRangeStartA);
  mttx.def("rangeEnd", mttxRangeEnd);
  mttx.def("markA", mttxMarkA);
#else
  mttx.def("rangePushA", rangePushA);
  mttx.def("rangePop", rangePop);
  mttx.def("rangeStartA", rangeStartA);
  mttx.def("rangeEnd", rangeEnd);
  mttx.def("markA", markA);
#endif
  mttx.def("deviceRangeStart", deviceRangeStart);
  mttx.def("deviceRangeEnd", deviceRangeEnd);
  // Unlike the `mttxXxxA` bindings above, this one has no C counterpart to
  // mirror, so use the snake_case name the Python API expects.
  mttx.def("is_available", []() {
#if defined(REAL_MUSA_VERSION) && REAL_MUSA_VERSION >= 5030
    return true;
#else
    return false;
#endif
  });
}

} // namespace torch::musa
