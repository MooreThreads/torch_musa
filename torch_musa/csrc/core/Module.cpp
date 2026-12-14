#include <ATen/Parallel.h>
#include <ATen/Utils.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/CachingHostAllocator.h>
#include <c10/core/ScalarTypeToTypeMeta.h>
#include <c10/util/Backtrace.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <torch/csrc/Device.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/Generator.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/profiler/python/combined_traceback.h>
#include <torch/csrc/utils.h>
#include <torch/csrc/utils/device_lazy_init.h>
#include <torch/csrc/utils/invalid_arguments.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/python_numbers.h>
#include <torch/csrc/utils/python_strings.h>
#include <vector>

#include "torch_musa/csrc/aten/musa/MUSAContext.h"
#include "torch_musa/csrc/aten/musa/MUSAGeneratorImpl.h"
#include "torch_musa/csrc/aten/utils/ContextPython.h"
#include "torch_musa/csrc/aten/utils/Utils.h"
#include "torch_musa/csrc/core/Device.h"
#include "torch_musa/csrc/core/Event.h"
#include "torch_musa/csrc/core/MUSAAllocatorConfig.h"
#include "torch_musa/csrc/core/MUSACachingAllocator.h"
#include "torch_musa/csrc/core/MUSAFunctions.h"
#include "torch_musa/csrc/core/MUSAGraphsC10Utils.h"
#include "torch_musa/csrc/core/MUSAPluggableAllocator.h"
#include "torch_musa/csrc/core/PythonMCCL.h"
#include "torch_musa/csrc/core/PythonTensor.h"
#include "torch_musa/csrc/core/Sleep.h"
#include "torch_musa/csrc/core/Stream.h"
#ifdef USE_MCCL
#include "torch_musa/csrc/core/PythonComm.h"
#include "torch_musa/csrc/distributed/Register.h"
#endif
#include "torch_musa/csrc/aten/ConvUtils.h"
#include "torch_musa/csrc/aten/musa/MUSAGraphsUtils.muh"
#include "torch_musa/csrc/aten/ops/TensorFactory.h"
#include "torch_musa/csrc/aten/utils/Context.h"
#include "torch_musa/csrc/core/MUSAHooks.h"
#include "torch_musa/csrc/core/MUSAUnifiedAllocator.h"
#include "torch_musa/csrc/core/MusaIPCTypes.h"
#include "torch_musa/csrc/core/StorageSharing.h"
#include "torch_musa/csrc/core/UMACPUAllocator.h"
#include "torch_musa/csrc/core/memory_snapshot.h"
#include "torch_musa/csrc/inductor/aoti_runner/pybind.h"
#include "torch_musa/csrc/utils/Logging.h"

#include <pthread.h>

bool in_bad_fork = false; // True for children forked after musa init

// Called in the forked child if musa has already been initialized
static void forked_child() {
  in_bad_fork = true;
  torch::utils::set_requires_device_init(at::musa::kMUSA, true);
}

static void poison_fork() {
  static c10::once_flag flag;
  c10::call_once(flag, [] { pthread_atfork(nullptr, nullptr, forked_child); });
}

void MusaMemcpyAsyncTensor(
    const at::Tensor& dst,
    const at::Tensor& src,
    bool use_ce = false) {
  TORCH_CHECK(
      dst.device().type() == c10::kPrivateUse1 &&
          src.device().type() == c10::kPrivateUse1,
      "_musa_memcpy_async expects MUSA tensors");
  TORCH_CHECK(
      dst.device() == src.device(),
      "_musa_memcpy_async only supports same-device tensors, got dst=",
      dst.device(),
      " src=",
      src.device());
  TORCH_CHECK(
      dst.is_contiguous() && src.is_contiguous(),
      "_musa_memcpy_async expects contiguous tensors");
  TORCH_CHECK(
      dst.nbytes() == src.nbytes(),
      "_musa_memcpy_async expects equal nbytes, got dst=",
      dst.nbytes(),
      " src=",
      src.nbytes());

  const auto device = src.device();
  c10::musa::MUSAGuard guard(device);
  auto stream = c10::musa::getCurrentMUSAStream(device.index());

  void* dst_ptr = const_cast<void*>(dst.data_ptr());
  const void* src_ptr = src.data_ptr();
  pybind11::gil_scoped_release no_gil;
  if (use_ce) {
    C10_MUSA_CHECK(
        musaMemoryTransferAsync(dst_ptr, src_ptr, src.nbytes(), stream));
  } else {
    C10_MUSA_CHECK(c10::musa::MUSACachingAllocator::memcpyAsync(
        dst_ptr,
        device.index(),
        src_ptr,
        device.index(),
        src.nbytes(),
        stream,
        true));
  }
}

/**
 * @brief Forward declaration of `THCPGraph_init`, which is defined at Graph.cpp
 */
void THCPGraph_init(PyObject* module);

PyObject* PyMusaEmptyCache(PyObject* unused0, PyObject* unused1) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    c10::musa::MUSACachingAllocator::emptyCache();
  }
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaHostEmptyCache(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    at::getHostAllocator(at::kMUSA)->empty_cache();
  }
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaHostMemoryStats(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS

  using at::HostStats;
  using c10::CachingAllocator::DurationStat;
  using c10::CachingAllocator::Stat;

  const auto statToDict = [](const Stat& stat) {
    py::dict dict;

    dict["current"] = stat.current;
    dict["peak"] = stat.peak;
    dict["allocated"] = stat.allocated;
    dict["freed"] = stat.freed;
    return dict;
  };

  const auto durationStatToDict = [](const DurationStat& stat) {
    py::dict dict;

    dict["total"] = stat.total;
    dict["max"] = stat.max;
    dict["min"] = stat.min;
    dict["count"] = stat.count;
    dict["avg"] = stat.count == 0 ? 0 : stat.total / stat.count;
    return dict;
  };

  const HostStats stats = at::getHostAllocator(at::kMUSA)->get_stats();

  py::dict result;
  result["num_host_alloc"] = stats.num_host_alloc;
  result["num_host_free"] = stats.num_host_free;
  result["allocations"] = statToDict(stats.allocations);
  result["active_requests"] = statToDict(stats.active_requests);
  result["allocated_bytes"] = statToDict(stats.allocated_bytes);
  result["active_bytes"] = statToDict(stats.active_bytes);
  result["host_alloc_time"] = durationStatToDict(stats.host_alloc_time);
  result["host_free_time"] = durationStatToDict(stats.host_free_time);

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaResetAccumulatedHostMemoryStats(
    PyObject* _unused,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::getHostAllocator(at::kMUSA)->reset_accumulated_stats();
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaResetPeakHostMemoryStats(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::getHostAllocator(at::kMUSA)->reset_peak_stats();
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaMemoryStats(PyObject* /* unused */, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to memory_allocated");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);

  using c10::CachingDeviceAllocator::DeviceStats;
  using c10::CachingDeviceAllocator::Stat;
  using c10::CachingDeviceAllocator::StatArray;
  using c10::CachingDeviceAllocator::StatType;

  const auto statToDict = [](const Stat& stat) {
    py::dict dict;

    dict["current"] = stat.current;
    dict["peak"] = stat.peak;
    dict["allocated"] = stat.allocated;
    dict["freed"] = stat.freed;
    return dict;
  };

  const auto statArrayToDict = [=](const StatArray& statArray) {
    const std::array<const char*, static_cast<size_t>(StatType::NUM_TYPES)>
        statTypeNames = {"all", "small_pool", "large_pool"};
    py::dict dict;
    for (size_t i = 0; i < statTypeNames.size(); ++i) {
      dict[statTypeNames[i]] = statToDict(statArray[i]);
    }
    return dict;
  };
  const auto statArrayMapToDict = [&](const auto& stat_array_map) {
    py::dict dict;
    for (const auto& [mempool_id, stat_array] : stat_array_map) {
      dict[py::make_tuple(mempool_id.first, mempool_id.second)] =
          statArrayToDict(stat_array);
    }
    return dict;
  };

  const DeviceStats stats =
      c10::musa::MUSACachingAllocator::getDeviceStats(device_index);

  py::dict result;
  result["num_alloc_retries"] = stats.num_alloc_retries;
  result["num_ooms"] = stats.num_ooms;
  result["max_split_size"] = stats.max_split_size;
  result["num_sync_all_streams"] = stats.num_sync_all_streams;
  result["num_device_alloc"] = stats.num_device_alloc;
  result["num_device_free"] = stats.num_device_free;
  result["num_oom_rejections"] = stats.num_oom_rejections;
  result["allocation"] = statArrayToDict(stats.allocation);
  result["segment"] = statArrayToDict(stats.segment);
  result["active"] = statArrayToDict(stats.active);
  result["inactive_split"] = statArrayToDict(stats.inactive_split);
  result["allocated_bytes"] = statArrayToDict(stats.allocated_bytes);
  result["reserved_bytes"] = statArrayToDict(stats.reserved_bytes);
  result["reserved_bytes_by_private_pools"] =
      statArrayMapToDict(stats.reserved_bytes_by_private_pools);
  result["active_bytes"] = statArrayToDict(stats.active_bytes);
  result["inactive_split_bytes"] = statArrayToDict(stats.inactive_split_bytes);
  result["requested_bytes"] = statArrayToDict(stats.requested_bytes);
  result["oversize_allocations"] = statToDict(stats.oversize_allocations);
  result["oversize_segments"] = statToDict(stats.oversize_segments);

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaResetAccumulatedMemoryStats(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg),
      "invalid argument to reset_accumulated_memory_stats");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::musa::MUSACachingAllocator::resetAccumulatedStats(device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaResetPeakMemoryStats(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to reset_peak_memory_stats");
  const auto device_index = THPUtils_unpackDeviceIndex(arg);
  c10::musa::MUSACachingAllocator::resetPeakStats(device_index);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

using torch::CapturedTraceback;

PyObject* PyMusaAllocationTraceback(PyObject* _unused, PyObject* obj) {
  HANDLE_TH_ERRORS
  void* ptr = PyLong_AsVoidPtr(obj);
  if (!ptr && PyErr_Occurred()) {
    return nullptr;
  }
  auto ctx = c10::musa::MUSACachingAllocator::getContextForPointer(ptr);
  if (!ctx) {
    Py_RETURN_NONE;
  }
  auto* tb = torch::getCapturedTracebackFromContext(ctx);
  std::vector<CapturedTraceback*> tbs = {tb};
  auto frames = py_symbolize(tbs);
  return frames.at(0).release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaMemorySnapshot(PyObject* _unused, PyObject* arg) {
  HANDLE_TH_ERRORS
  c10::musa::MempoolId_t mempool_id = {0, 0};
  bool include_traces = true;

  if (arg && arg != Py_None) {
    TORCH_CHECK(PyTuple_Check(arg), "mempool_id must be a tuple");
    Py_ssize_t size = PyTuple_Size(arg);

    if (size == 2) {
      auto id1 = THPObjectPtr(PyTuple_GetItem(arg, 0));
      auto id2 = THPObjectPtr(PyTuple_GetItem(arg, 1));
      TORCH_CHECK(
          THPUtils_checkLong(id1) && THPUtils_checkLong(id2),
          "mempool_id elements must be integers");

      mempool_id = c10::musa::MempoolId_t(
          static_cast<int64_t>(THPUtils_unpackLong(id1)),
          static_cast<int64_t>(THPUtils_unpackLong(id2)));
    } else if (size == 3) {
      // (int, int, bool) - mempool_id + include_traces
      auto id1 = THPObjectPtr(PyTuple_GetItem(arg, 0));
      auto id2 = THPObjectPtr(PyTuple_GetItem(arg, 1));
      auto traces = THPObjectPtr(PyTuple_GetItem(arg, 2));
      TORCH_CHECK(
          THPUtils_checkLong(id1) && THPUtils_checkLong(id2),
          "mempool_id elements must be integers");
      TORCH_CHECK(
          PyBool_Check(traces.get()), "include_traces must be a boolean");
      mempool_id = c10::musa::MempoolId_t(
          THPUtils_unpackLong(id1), THPUtils_unpackLong(id2));
      include_traces = (traces.get() == Py_True);
    } else {
      TORCH_CHECK(false, "Expected tuple of size 2 or 3");
    }
  }

  using c10::musa::MUSACachingAllocator::BlockInfo;
  using c10::musa::MUSACachingAllocator::SegmentInfo;

  py::str device_s = "device";
  py::str address_s = "address";
  py::str total_size_s = "total_size";
  py::str allocated_size_s = "allocated_size";
  py::str active_size_s = "active_size";
  py::str requested_size_s = "requested_size";
  py::str stream_s = "stream";
  py::str segment_type_s = "segment_type";
  py::str segment_pool_id = "segment_pool_id";
  py::str large_s = "large";
  py::str small_s = "small";
  py::str size_s = "size";
  py::str state_s = "state";
  py::str active_allocated_s = "active_allocated";
  py::str active_pending_free_s = "active_pending_free";
  py::str inactive_s = "inactive";
  py::str addr_s = "addr";
  py::str blocks_s = "blocks";
  py::str is_expandable_s = "is_expandable";
  py::str frames_s = "frames";
  py::str forward_frames_s = "forward_frames";
  py::str time_us_s = "time_us";
  py::str pool_id_s = "pool_id";
  py::str compile_context_s = "compile_context";
  py::str user_metadata_s = "user_metadata";

  py::list empty_frames;
  std::vector<CapturedTraceback*> to_gather_frames;
  std::vector<py::dict> to_gather_dest;

  auto add_frame_key = [&](const py::dict& d,
                           const std::shared_ptr<c10::GatheredContext>& ctx) {
    if (ctx) {
      auto sc = torch::getCapturedTracebackFromContext(ctx);
      to_gather_frames.emplace_back(sc);
      to_gather_dest.emplace_back(d);
    } else {
      d[frames_s] = empty_frames;
    }
  };

  const auto segmentInfoToDict = [&](const SegmentInfo& segmentInfo) {
    py::dict segmentDict;
    segmentDict[device_s] = segmentInfo.device;
    segmentDict[address_s] = segmentInfo.address;
    segmentDict[total_size_s] = segmentInfo.total_size;
    segmentDict[allocated_size_s] = segmentInfo.allocated_size;
    segmentDict[active_size_s] = segmentInfo.active_size;
    segmentDict[requested_size_s] = segmentInfo.requested_size;
    segmentDict[stream_s] = int64_t(segmentInfo.stream);
    segmentDict[segment_type_s] = (segmentInfo.is_large ? large_s : small_s);
    segmentDict[segment_pool_id] = segmentInfo.owner_private_pool_id;
    segmentDict[is_expandable_s] = segmentInfo.is_expandable;
    add_frame_key(segmentDict, segmentInfo.context_when_allocated);

    auto address = segmentInfo.address;
    py::list blocks;
    for (const auto& blockInfo : segmentInfo.blocks) {
      py::dict blockDict;
      blockDict[address_s] = address;
      blockDict[size_s] = blockInfo.size;
      blockDict[requested_size_s] = blockInfo.requested_size;
      blockDict[state_s] =
          (blockInfo.allocated
               ? active_allocated_s
               : (blockInfo.active ? active_pending_free_s : inactive_s));
      add_frame_key(blockDict, blockInfo.context_when_allocated);
      blocks.append(blockDict);
      address += blockInfo.size;
    }
    segmentDict[blocks_s] = blocks;

    return segmentDict;
  };

  auto snapshot =
      c10::musa::MUSACachingAllocator::snapshot(mempool_id, include_traces);

  py::list segments;

  for (const auto& segmentInfo : snapshot.segments) {
    segments.append(segmentInfoToDict(segmentInfo));
  }

  py::list traces;
  py::str action_s = "action";
  py::str alloc_s = "alloc";
  py::str free_requested_s = "free_requested";
  py::str free_completed_s = "free_completed";
  py::str segment_alloc_s = "segment_alloc";
  py::str segment_free_s = "segment_free";
  py::str segment_map_s = "segment_map";
  py::str segment_unmap_s = "segment_unmap";

  py::str snapshot_s = "snapshot";
  py::str oom_s = "oom";
  py::str device_free_s = "device_free";

  using namespace c10::musa::MUSACachingAllocator;

  auto action_to_str = [&](TraceEntry::Action action) {
    switch (action) {
      case TraceEntry::ALLOC:
        return alloc_s;
      case TraceEntry::FREE_REQUESTED:
        return free_requested_s;
      case TraceEntry::FREE_COMPLETED:
        return free_completed_s;
      case TraceEntry::SEGMENT_ALLOC:
        return segment_alloc_s;
      case TraceEntry::SEGMENT_FREE:
        return segment_free_s;
      case TraceEntry::OOM:
        return oom_s;
      case TraceEntry::SNAPSHOT:
        return snapshot_s;
      case TraceEntry::SEGMENT_UNMAP:
        return segment_unmap_s;
      case TraceEntry::SEGMENT_MAP:
        return segment_map_s;
    }
    TORCH_CHECK(false, "unreachable");
  };

  for (const auto& traceInfo : snapshot.device_traces) {
    py::list trace;
    for (const auto& te : traceInfo) {
      py::dict trace_entry;
      if (te.context_) {
        // without further compression frames can get really large on dump
        auto sc = torch::getCapturedTracebackFromContext(te.context_);
        to_gather_frames.emplace_back(sc);
        to_gather_dest.emplace_back(trace_entry);
      }
      trace_entry[action_s] = action_to_str(te.action_);
      trace_entry[TraceEntry::OOM == te.action_ ? device_free_s : addr_s] =
          te.addr_;
      trace_entry[size_s] = te.size_;
      trace_entry[stream_s] = int64_t(te.stream_);
      trace_entry[time_us_s] = te.time_.t_;
      trace_entry[pool_id_s] =
          py::make_tuple(te.mempool_.first, te.mempool_.second);
      trace_entry[compile_context_s] = te.compile_context_;
      trace_entry[user_metadata_s] = te.user_metadata_;
      trace.append(trace_entry);
    }
    traces.append(trace);
  }

  py::list external_annotations;
  for (const auto& ae : snapshot.external_annotations) {
    py::dict annotation_entry;
    for (const auto& md : ae.metadata_) {
      annotation_entry[(py::str)md.first] = md.second;
    }
    annotation_entry[device_s] = ae.device_;
    annotation_entry[time_us_s] = ae.time_.t_;
    external_annotations.append(annotation_entry);
  }

  py::dict allocator_settings;
  py::str last_allocator_settings_s = "PYTORCH_MUSA_ALLOC_CONF";
  py::str max_split_size_s = "max_split_size";
  py::str garbage_collection_threshold_s = "garbage_collection_threshold";
  py::str expandable_segments_s = "expandable_segments";
  py::str pinned_num_register_threads_s = "pinned_num_register_threads";
  py::str release_lock_on_malloc_s = "release_lock_on_musamalloc";
  py::str pinned_use_host_register_s = "pinned_use_musa_host_register";
  py::str roundup_power2_divisions_s = "roundup_power2_divisions";
  py::str graph_capture_record_stream_reuse_s =
      "graph_capture_record_stream_reuse";
  py::str max_round_threshold_s = "max_round_threshold";
  py::str max_cached_size_s = "max_cached_size";

  allocator_settings[last_allocator_settings_s] =
      snapshot.config_metadata.last_allocator_settings;
  allocator_settings[max_split_size_s] =
      int64_t(snapshot.config_metadata.max_split_size);
  allocator_settings[garbage_collection_threshold_s] =
      snapshot.config_metadata.garbage_collection_threshold;
  allocator_settings[expandable_segments_s] =
      snapshot.config_metadata.expandable_segments;
  allocator_settings[pinned_num_register_threads_s] =
      int64_t(snapshot.config_metadata.pinned_num_register_threads);
  allocator_settings[release_lock_on_malloc_s] =
      snapshot.config_metadata.release_lock_on_malloc;
  allocator_settings[pinned_use_host_register_s] =
      snapshot.config_metadata.pinned_use_host_register;
  allocator_settings[graph_capture_record_stream_reuse_s] =
      snapshot.config_metadata.graph_capture_record_stream_reuse;
  allocator_settings[max_round_threshold_s] =
      int64_t(snapshot.config_metadata.max_round_threshold);
  allocator_settings[max_cached_size_s] =
      int64_t(snapshot.config_metadata.max_cached_size);
  unsigned int roundup_key = 1;
  py::dict roundup_settings;
  for (const auto& v : snapshot.config_metadata.roundup_power2_divisions) {
    py::str roundup_key_s = std::to_string(roundup_key);
    roundup_settings[roundup_key_s] = int64_t(v);
    roundup_key *= 2;
  }
  allocator_settings[roundup_power2_divisions_s] = roundup_settings;

  py::dict result;
  result["segments"] = segments;
  result["device_traces"] = traces;
  result["allocator_settings"] = allocator_settings;
  result["external_annotations"] = external_annotations;

  auto frames = py_symbolize(to_gather_frames);
  for (auto i : c10::irange(frames.size())) {
    to_gather_dest.at(i)[frames_s] = frames.at(i);

    auto* tb = to_gather_frames.at(i);
    const auto& forward_tb = tb->forward_traceback();
    if (forward_tb.has_value() && !forward_tb->empty()) {
      py::list forward_list;
      for (const auto& frame_str : *forward_tb) {
        forward_list.append(py::str(frame_str));
      }
      to_gather_dest.at(i)[forward_frames_s] = forward_list;
    }
  }

  return result.release().ptr();
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaAttachOutOfMemoryObserver(
    PyObject* _unused,
    PyObject* observer) {
  HANDLE_TH_ERRORS
  Py_XINCREF(observer);
  auto obs = [observer](
                 int64_t device,
                 int64_t alloc,
                 int64_t device_allocated,
                 int64_t device_free) {
    py::gil_scoped_acquire g;
    PyObject* result = PyObject_CallFunction(
        observer, "LLLL", device, alloc, device_allocated, device_free);
    if (!result) {
      throw py::error_already_set();
    }
    Py_XDECREF(result);
  };
  at::globalContext().lazyInitDevice(at::musa::kMUSA);
  c10::musa::MUSACachingAllocator::attachOutOfMemoryObserver(std::move(obs));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaSetMemoryFraction(PyObject* _unused, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* fraction_o = nullptr;
  PyObject* device_o = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &fraction_o, &device_o)) {
    THPUtils_invalidArguments(
        args,
        nullptr,
        "set_memory_fraction",
        1,
        "(double fraction, int device);");
    return nullptr;
  }
  double fraction = PyFloat_AsDouble(fraction_o);
  int64_t device = PyLong_AsLongLong(device_o);

  c10::musa::MUSACachingAllocator::setMemoryFraction(fraction, device);
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaGetMemoryFraction(PyObject* _unused, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* device_o = nullptr;
  if (!PyArg_ParseTuple(args, "O", &device_o)) {
    THPUtils_invalidArguments(
        args, nullptr, "get_memory_fraction", 1, "(int device);");
    return nullptr;
  }
  auto device_index = THPUtils_unpackDeviceIndex(device_o);
  return PyFloat_FromDouble(
      c10::musa::MUSACachingAllocator::getMemoryFraction(device_index));
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaCachingAllocatorSetAllocatorSettings(
    PyObject* _unused,
    PyObject* env) {
  HANDLE_TH_ERRORS
  c10::musa::MUSACachingAllocator::setAllocatorSettings(
      THPUtils_unpackString(env));
  END_HANDLE_TH_ERRORS
  Py_RETURN_NONE;
}

PyObject* PyMusaGetAllocatorBackend(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS
  return THPUtils_packString(c10::musa::MUSACachingAllocator::name());
  END_HANDLE_TH_ERRORS
}

static void RegisterMusaDeviceProperties(PyObject* module) {
  // Add _musaDeviceProperties class to torch_musa._MUSAC.
  auto m = py::handle(module).cast<py::module>();

  // Set musa version
  m.attr("_musa_version") = py::str(std::to_string(MUSA_VERSION));

  py::class_<musaUUID_t>(m, "_MusaUUID")
      .def_property_readonly(
          "bytes",
          [](const musaUUID_t& uuid) {
            return std::vector<uint8_t>(uuid.bytes, uuid.bytes + 16);
          })
      .def("__str__", [](const musaUUID_t& uuid) {
        return uuid_to_string(uuid.bytes);
      });
  py::class_<musaDeviceProp>(m, "_MusaDeviceProperties")
      .def_readonly("name", &musaDeviceProp::name)
      .def_readonly("major", &musaDeviceProp::major)
      .def_readonly("minor", &musaDeviceProp::minor)
      .def_readonly("is_multi_gpu_board", &musaDeviceProp::isMultiGpuBoard)
      .def_readonly("is_integrated", &musaDeviceProp::integrated)
      .def_readonly(
          "multi_processor_count", &musaDeviceProp::multiProcessorCount)
      .def_readonly("total_memory", &musaDeviceProp::totalGlobalMem)
      .def_readonly(
          "max_threads_per_multi_processor",
          &musaDeviceProp::maxThreadsPerMultiProcessor)
      .def_readonly(
          "max_threads_per_block", &musaDeviceProp::maxThreadsPerBlock)
      .def_readonly("warp_size", &musaDeviceProp::warpSize)
      .def_readonly(
          "shared_memory_per_block", &musaDeviceProp::sharedMemPerBlock)
      .def_property_readonly(
          "clock_rate",
          [](const musaDeviceProp&) {
            int clk = 0;
            AT_MUSA_CHECK(musaDeviceGetAttribute(
                &clk, musaDevAttrClockRate, c10::musa::current_device()));
            return clk;
          })
      .def_property_readonly(
          "memory_clock_rate",
          [](const musaDeviceProp&) {
            int mem_clk = 0;
            AT_MUSA_CHECK(musaDeviceGetAttribute(
                &mem_clk,
                musaDevAttrMemoryClockRate,
                c10::musa::current_device()));
            return mem_clk;
          })
      .def_readonly("memory_bus_width", &musaDeviceProp::memoryBusWidth)
      .def_readonly(
          "shared_memory_per_multiprocessor",
          &musaDeviceProp::sharedMemPerMultiprocessor)
      .def_readonly(
          "shared_memory_per_block_optin",
          &musaDeviceProp::sharedMemPerBlockOptin)
      .def_readonly(
          "regs_per_multiprocessor", &musaDeviceProp::regsPerMultiprocessor)
      .def_readonly("gcnArchName", &musaDeviceProp::name)
      .def_readonly("uuid", &musaDeviceProp::uuid)
      .def_readonly("pci_bus_id", &musaDeviceProp::pciBusID)
      .def_readonly("pci_device_id", &musaDeviceProp::pciDeviceID)
      .def_readonly("pci_domain_id", &musaDeviceProp::pciDomainID)
      .def_readonly("L2_cache_size", &musaDeviceProp::l2CacheSize)
      .def("__repr__", [](const musaDeviceProp& prop) {
        std::ostringstream stream;
        stream << "_MusaDeviceProperties(name='" << prop.name
               << "', major=" << prop.major << ", minor=" << prop.minor
               << ", total_memory=" << prop.totalGlobalMem / (1024ull * 1024)
               << "MB, multi_processor_count=" << prop.multiProcessorCount
               << ", uuid=" << uuid_to_string(prop.uuid.bytes)
               << ", pci_bus_id=" << prop.pciBusID
               << ", pci_device_id=" << prop.pciDeviceID
               << ", pci_domain_id=" << prop.pciDomainID
               << ", L2_cache_size=" << prop.l2CacheSize / (1024ull * 1024)
               << "MB"
               << ")";
        return stream.str();
      });

  m.def(
      "_musa_record_memory_history_legacy",
      static_cast<void (*)(
          bool,
          bool,
          int64_t,
          bool,
          bool,
          bool,
          bool,
          bool,
          const std::vector<std::string>&)>(
          torch::musa::_record_memory_history));

  m.def(
      "_musa_record_memory_history",
      static_cast<void (*)(
          std::optional<std::string>,
          std::optional<std::string>,
          const std::string&,
          size_t,
          bool,
          bool,
          bool,
          const std::vector<std::string>&)>(
          torch::musa::_record_memory_history));
}

static void BindGetDeviceProperties(PyObject* module) {
  // Add method to torch_musa
  auto m = py::handle(module).cast<py::module>();
  m.def(
      "_get_device_properties",
      [](c10::DeviceIndex device) -> musaDeviceProp* {
        return at::musa::getDeviceProperties(device);
      },
      py::return_value_policy::reference);
}

static PyObject* PyMusaRegisterUnifiedCPUAllocator(
    PyObject* /*unused*/,
    PyObject* /*args*/) {
  HANDLE_TH_ERRORS
  c10::uma_cpu_alloc_context.set_allocator();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* PyMusaResetUnifiedCPUAllocator(
    PyObject* /*unused*/,
    PyObject* /*args*/) {
  HANDLE_TH_ERRORS
  c10::uma_cpu_alloc_context.reset_allocator();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* PyMusaRegisterUnifiedAllocator(
    PyObject* /*unused*/,
    PyObject* /*args*/) {
  HANDLE_TH_ERRORS
  c10::register_unified_allocator();
  c10::uma_cpu_alloc_context.set_allocator();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* PyMusaInitExtension(
    PyObject* /* unused */,
    PyObject* /* unused */) {
#if C10_ASAN_ENABLED
  TORCH_WARN(
      "torch.musa: your pytorch binary has address sanitizer (asan) built in, "
      "asan is currently not compatible with torch.musa module, "
      "you might get unexpected behavior (eg. out of memory, crash, etc.), "
      "please rebuild pytorch without asan if you need to use this module");
#endif
  HANDLE_TH_ERRORS
  TORCH_INTERNAL_ASSERT(!in_bad_fork); // Handled at python level
  poison_fork();
  at::globalContext().lazyInitDevice(at::musa::kMUSA);

  auto m = THPObjectPtr(PyImport_ImportModule("torch_musa"));
  if (!m)
    throw python_error();

  bool has_half = true;

  auto set_module_attr = [&](const char* name, PyObject* v) {
    // PyObject_SetAttrString doesn't steal reference. So no need to incref.
    if (PyObject_SetAttrString(m, name, v) < 0) {
      throw python_error();
    }
  };

  set_module_attr("has_half", has_half ? Py_True : Py_False);

  const int64_t num_gpus = c10::musa::device_count();
  auto default_musa_generators = PyTuple_New(static_cast<Py_ssize_t>(num_gpus));
  for (const auto i : c10::irange(num_gpus)) {
    auto cast_gen = (THPGenerator*)THPGenerator_initDefaultGenerator(
        at::musa::detail::getDefaultMUSAGenerator(i));
    // This reference is meant to be given away, so no need to incref here.
    PyTuple_SetItem(default_musa_generators, i, (PyObject*)cast_gen);
  }
  set_module_attr("default_generators", default_musa_generators);
  BindGetDeviceProperties(m);

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

#ifdef USE_MCCL
void AddMusaProcessGroupMethods(PyObject* module) {
  registerProcessGroupMCCL(module);
}
#endif

PyObject* PyMusaRegisterDeviceHook(
    PyObject* /* unused */,
    PyObject* /* unused */) {
  HANDLE_TH_ERRORS
  at::detail::getMUSAHooks();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaSetDevice(PyObject* /* unused */, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to setDevice");
  int64_t device = THPUtils_unpackLong(arg);
  torch::utils::device_lazy_init(at::musa::kMUSA);
  c10::musa::set_device(device);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetDevice(PyObject* /* unused */, PyObject* /* unused */) {
  HANDLE_TH_ERRORS
  torch::utils::device_lazy_init(at::musa::kMUSA);
  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  auto device = static_cast<int>(c10::musa::current_device());
  return THPUtils_packInt32(device);
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaCanDeviceAccessPeer(PyObject* /* unused */, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* arg1 = nullptr;
  PyObject* arg2 = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &arg1, &arg2)) {
    THPUtils_invalidArguments(
        args,
        nullptr,
        "can_device_peer_access",
        1,
        "(int device, int peer_device);");
    return nullptr;
  }
  TORCH_CHECK(
      THPUtils_checkLong(arg1), "invalid argument to canDeviceAccessPeer");
  TORCH_CHECK(
      THPUtils_checkLong(arg2), "invalid argument to canDeviceAccessPeer");
  int64_t device = THPUtils_unpackLong(arg1);
  int64_t peer_device = THPUtils_unpackLong(arg2);
  torch::utils::device_lazy_init(at::musa::kMUSA);
  auto can_access = at::musa::canDeviceAccessPeer(device, peer_device);
  return PyBool_FromLong(can_access);
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetDeviceCount(PyObject* /* unused */, PyObject* /* unused */) {
  HANDLE_TH_ERRORS
  poison_fork();
  return THPUtils_packUInt64(at::musa::device_count());
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaExchangeDevice(PyObject* /* unused */, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to exchangeDevice");
  int64_t device = THPUtils_unpackLong(arg);
  torch::utils::device_lazy_init(at::musa::kMUSA);
  auto exchanged_device = c10::musa::ExchangeDevice(device);
  return THPUtils_packInt32(exchanged_device);
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaMaybeExchangeDevice(PyObject* self, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(THPUtils_checkLong(arg), "invalid argument to exchangeDevice");
  auto device_index = THPUtils_unpackDeviceIndex(arg);
  if (device_index < 0) {
    return THPUtils_packInt32(-1);
  }

  torch::utils::device_lazy_init(at::musa::kMUSA);
  auto current_device = c10::musa::MaybeExchangeDevice(device_index);

  return THPUtils_packDeviceIndex(current_device);
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaSynchronize(PyObject* /* unused */, PyObject* /* unused */) {
  HANDLE_TH_ERRORS {
    pybind11::gil_scoped_release no_gil;
    c10::musa::Synchronize();
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaSetSyncDebugMode(PyObject* /* unused */, PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_WARN_ONCE(
      "Synchronization debug mode is a prototype feature and does not yet detect all "
      "synchronizing operations");
  TORCH_CHECK(
      THPUtils_checkLong(arg), "invalid argument to set_sync_debug_mode");
  int64_t debug_mode = THPUtils_unpackLong(arg);
  TORCH_CHECK(
      debug_mode >= 0 && debug_mode <= 2,
      "invalid value of debug_mode, expected one of 0,1,2");
  c10::musa::SyncDebugMode mode = c10::musa::SyncDebugMode::L_DISABLED;
  switch (debug_mode) {
    case 0:
      mode = c10::musa::SyncDebugMode::L_DISABLED;
      break;
    case 1:
      mode = c10::musa::SyncDebugMode::L_WARN;
      break;
    case 2:
      mode = c10::musa::SyncDebugMode::L_ERROR;
      break;
    default:
      break;
  }
  c10::musa::warning_state().set_sync_debug_mode(mode);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetSyncDebugMode(
    PyObject* /* unused */,
    PyObject* /* noargs */) {
  HANDLE_TH_ERRORS
  switch (c10::musa::warning_state().get_sync_debug_mode()) {
    case c10::musa::SyncDebugMode::L_DISABLED:
      return THPUtils_packInt32(0);
    case c10::musa::SyncDebugMode::L_WARN:
      return THPUtils_packInt32(1);
    case c10::musa::SyncDebugMode::L_ERROR:
      return THPUtils_packInt32(2);
    default:
      return THPUtils_packInt32(-1);
  }
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetDefaultStream(
    PyObject* /* unused */,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to getDefaultStream");
  int64_t device = THPUtils_unpackLong(device_index);
  auto stream = at::musa::getDefaultMUSAStream(device);
  PyObject* output_tuple = PyTuple_New(3);
  PyTuple_SetItem(
      output_tuple, 0, THPUtils_packInt64(static_cast<int64_t>(stream.id())));
  PyTuple_SetItem(
      output_tuple,
      1,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_index())));
  PyTuple_SetItem(
      output_tuple,
      2,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_type())));
  return output_tuple;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMUSAGetCurrentBlasHandle(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  mublasHandle_t handle = at::musa::getCurrentMUSABlasHandle();
  return PyLong_FromVoidPtr(handle);
  END_HANDLE_TH_ERRORS
}

PyObject* PyMUSAGetCurrentBlasLtHandle(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
#if USE_MUBLASLT
  mublasLtHandle_t handle = at::musa::getCurrentMUSABlasLtHandle();
  return PyLong_FromVoidPtr(handle);
#else
  return PyLong_FromVoidPtr(nullptr);
#endif
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetCurrentStream(
    PyObject* /* unused */,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to getCurrentStream");
  int64_t device = THPUtils_unpackLong(device_index);
  auto stream = at::musa::getCurrentMUSAStream(device);
  PyObject* output_tuple = PyTuple_New(3);
  PyTuple_SetItem(
      output_tuple, 0, THPUtils_packInt64(static_cast<int64_t>(stream.id())));
  PyTuple_SetItem(
      output_tuple,
      1,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_index())));
  PyTuple_SetItem(
      output_tuple,
      2,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_type())));
  return output_tuple;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetCurrentRawStream(
    PyObject* /* unused */,
    PyObject* device_index) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(device_index), "invalid argument to getCurrentStream");
  int64_t device = THPUtils_unpackLong(device_index);
  return PyLong_FromVoidPtr(at::musa::getCurrentMUSAStream(device).stream());
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetStreamFromExternal(PyObject* /* unused */, PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* data_ptr = nullptr;
  int64_t device_index = 0;
  if (!PyArg_ParseTuple(args, "OL", &data_ptr, &device_index)) {
    return nullptr;
  }

  musaStream_t ext_stream =
      reinterpret_cast<musaStream_t>(PyLong_AsVoidPtr(data_ptr));
  if (PyErr_Occurred()) {
    return nullptr;
  }

  auto stream = at::musa::getStreamFromExternal(ext_stream, device_index);
  PyObject* output_tuple = PyTuple_New(3);
  PyTuple_SetItem(
      output_tuple, 0, THPUtils_packInt64(static_cast<int64_t>(stream.id())));
  PyTuple_SetItem(
      output_tuple,
      1,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_index())));
  PyTuple_SetItem(
      output_tuple,
      2,
      THPUtils_packInt64(static_cast<int64_t>(stream.device_type())));
  return output_tuple;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaSetStream(
    PyObject* /* unused */,
    PyObject* args,
    PyObject* kwargs) {
  HANDLE_TH_ERRORS
  int64_t stream_id = 0;
  int64_t device_index = 0;
  int64_t device_type = 0;

  // NOLINTNEXTLINE(modernize-avoid-c-arrays,cppcoreguidelines-avoid-c-arrays)
  constexpr const char* kwlist[] = {
      "stream_id", "device_index", "device_type", nullptr};
  if (!PyArg_ParseTupleAndKeywords(
          args,
          kwargs,
          "|LLL",
          const_cast<char**>(kwlist),
          &stream_id,
          &device_index,
          &device_type)) {
  }

  auto stream = at::musa::MUSAStream::unpack3(
      stream_id, device_index, static_cast<c10::DeviceType>(device_type));

  // NOLINTNEXTLINE(bugprone-signed-char-misuse)
  auto device = static_cast<int>(c10::musa::current_device());
  if (device != stream.device_index()) {
    c10::musa::set_device(stream.device_index());
  }
  at::musa::setCurrentMUSAStream(stream);
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaIPCCollect(PyObject* _unused, PyObject* noargs) {
  HANDLE_TH_ERRORS
  bool freed_memory = torch::musa::MusaIPCCollect();
  return PyBool_FromLong(freed_memory);
  END_HANDLE_TH_ERRORS
}

static PyObject* PyMusaIsInBadFork(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  return PyBool_FromLong(in_bad_fork);
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaGetArchFlags(PyObject* self, PyObject* noargs) {
  HANDLE_TH_ERRORS
  poison_fork();
#ifdef MUSA_ARCH_FLAGS
  static const char* flags = C10_STRINGIZE(MUSA_ARCH_FLAGS);
  return THPUtils_packString(flags);
#else
  Py_RETURN_NONE;
#endif
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaSleep(PyObject* /* unused */, PyObject* cycles) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkLong(cycles), "torch.musa._sleep(): expected 'int'");
  at::musa::sleep(THPUtils_unpackLong(cycles));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_isCurrentStreamCapturing_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  // If there's no musa context, at::musa::currentStreamCaptureStatus returns
  // CaptureStatus::None without initializing a context.
  if (at::musa::currentStreamCaptureStatus() == at::musa::CaptureStatus::None) {
    Py_RETURN_FALSE;
  } else {
    Py_RETURN_TRUE;
  }
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_musaCachingAllocator_raw_delete(
    PyObject* _unused,
    PyObject* obj) {
  HANDLE_TH_ERRORS
  void* mem_ptr = PyLong_AsVoidPtr(obj);
  {
    pybind11::gil_scoped_release no_gil;
    c10::musa::MUSACachingAllocator::raw_delete(mem_ptr);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_musaCachingAllocator_raw_alloc(
    PyObject* _unused,
    PyObject* args) {
  HANDLE_TH_ERRORS
  PyObject* size_o = nullptr;
  PyObject* stream_o = nullptr;
  if (!PyArg_ParseTuple(args, "OO", &size_o, &stream_o)) {
    THPUtils_invalidArguments(
        args,
        nullptr,
        "caching_allocator_alloc",
        1,
        "(ssize_t size, intptr_t stream);");
    return nullptr;
  }
  auto size = PyLong_AsSsize_t(size_o);
  musaStream_t stream = static_cast<musaStream_t>(PyLong_AsVoidPtr(stream_o));
  void* mem = nullptr;
  {
    pybind11::gil_scoped_release no_gil;
    mem = c10::musa::MUSACachingAllocator::raw_alloc_with_stream(size, stream);
  }
  return PyLong_FromVoidPtr(mem);
  END_HANDLE_TH_ERRORS
}

PyObject* THCPModule_musaCachingAllocator_enable(
    PyObject* _unused,
    PyObject* arg) {
  HANDLE_TH_ERRORS
  TORCH_CHECK(
      THPUtils_checkBool(arg),
      "musaCachingAllocator_enable expects a bool, but got ",
      THPUtils_typename(arg));
  c10::musa::MUSACachingAllocator::enable(THPUtils_unpackBool(arg));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject* THCPModule_clearBlasWorkspaces_wrap(
    PyObject* self,
    PyObject* noargs) {
  HANDLE_TH_ERRORS
  at::musa::clearMublasWorkspaces();
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

PyObject* PyMusaMudnnVersion(PyObject* /* unused */, PyObject* /* unused */) {
  HANDLE_TH_ERRORS
  return THPUtils_packInt64(MUDNN_VERSION);
  END_HANDLE_TH_ERRORS
}

namespace {

template <typename T>
inline static void unwrap_size_tuple(PyObject* obj, T& output) {
  TORCH_CHECK(PyTuple_CheckExact(obj));
  size_t len = PyTuple_GET_SIZE(obj);
  output.reserve(len);
  for (size_t i = 0; i < len; ++i) {
    auto result = PyLong_AsSsize_t(PyTuple_GET_ITEM(obj, i));
    TORCH_CHECK(result >= 0);
    output.emplace_back(result);
  }
}

template <typename T>
inline static void _parse_empty_strided_args(
    PyObject* args,
    T& sizes,
    T& strides,
    at::ScalarType& dtype) {
  TORCH_CHECK(PyTuple_CheckExact(args));
  TORCH_CHECK(PyTuple_GET_SIZE(args) == 3);
  // note PyTuple_GET_ITEM returns a borrowed ref, so no need for refcounts
  unwrap_size_tuple(PyTuple_GET_ITEM(args, 0), sizes);
  unwrap_size_tuple(PyTuple_GET_ITEM(args, 1), strides);
  PyObject* py_dtype = PyTuple_GET_ITEM(args, 2);
  TORCH_CHECK(THPDtype_Check(py_dtype));
  dtype = reinterpret_cast<THPDtype*>(py_dtype)->scalar_type;
}
} // namespace

static PyObject* PyMusaEmptyStridedMusa(PyObject* dummy, PyObject* args) {
  // at::empty_strided is surprising slow.  This is lower-overhead.
  HANDLE_TH_ERRORS
  at::SmallVector<int64_t, 8> sizes;
  at::SmallVector<int64_t, 8> strides;
  at::ScalarType dtype{at::ScalarType::Undefined};
  _parse_empty_strided_args(args, sizes, strides, dtype);

  return THPVariable_Wrap(at::detail::empty_strided_musa(
      sizes, strides, dtype, c10::DeviceType::PrivateUse1));

  END_HANDLE_TH_ERRORS
}

at::MemoryFormat DetermineBackendMemoryFormat(
    const at::Tensor& input,
    const at::Tensor& weight,
    const at::native::ConvBackend backend) {
  at::MemoryFormat backend_memory_format = at::MemoryFormat::Contiguous;
  auto k = weight.ndimension();

  switch (backend) {
    // Cudnn and Miopen backend are removed
    case at::native::ConvBackend::Mkldnn:
    case at::native::ConvBackend::MkldnnTranspose:
      if (at::native::mkldnn_conv_use_channels_last(input, weight)) {
        backend_memory_format = (k == 5) ? at::MemoryFormat::ChannelsLast3d
                                         : at::MemoryFormat::ChannelsLast;
      }
      break;
    case at::native::ConvBackend::Slow2d:
    case at::native::ConvBackend::SlowDilated2d:
    case at::native::ConvBackend::SlowTranspose2d:
      if (at::native::thnn_conv_use_channels_last(input, weight)) {
        backend_memory_format = at::MemoryFormat::ChannelsLast;
      }
      break;
    case at::native::ConvBackend::Overrideable:
      if (at::musa::musa_conv_use_channels_last(input, weight)) {
        backend_memory_format = (k == 5) ? at::MemoryFormat::ChannelsLast3d
                                         : at::MemoryFormat::ChannelsLast;
      }
      break;
    default:
      backend_memory_format = at::MemoryFormat::Contiguous;
  }

  return backend_memory_format;
}

static PyMethodDef MusaMemoryMethods[] = {
    {"_musa_emptyCache", PyMusaEmptyCache, METH_NOARGS, nullptr},
    {"_host_emptyCache", PyMusaHostEmptyCache, METH_NOARGS, nullptr},
    {"_musa_hostMemoryStats", PyMusaHostMemoryStats, METH_NOARGS, nullptr},
    {"_musa_resetAccumulatedHostMemoryStats",
     PyMusaResetAccumulatedHostMemoryStats,
     METH_NOARGS,
     nullptr},
    {"_musa_resetPeakHostMemoryStats",
     PyMusaResetPeakHostMemoryStats,
     METH_NOARGS,
     nullptr},
    {"_musa_memoryStats", PyMusaMemoryStats, METH_O, nullptr},
    {"_musa_resetAccumulatedMemoryStats",
     PyMusaResetAccumulatedMemoryStats,
     METH_O,
     nullptr},
    {"_musa_resetPeakMemoryStats", PyMusaResetPeakMemoryStats, METH_O, nullptr},
    {"_musa_memorySnapshot", PyMusaMemorySnapshot, METH_O, nullptr},
    {"_musa_allocationTraceback", PyMusaAllocationTraceback, METH_O, nullptr},
    {"_musa_attach_out_of_memory_observer",
     PyMusaAttachOutOfMemoryObserver,
     METH_O,
     nullptr},
    {"_musa_setMemoryFraction", PyMusaSetMemoryFraction, METH_VARARGS, nullptr},
    {"_musa_getMemoryFraction", PyMusaGetMemoryFraction, METH_VARARGS, nullptr},
    {"_musa_musaCachingAllocator_set_allocator_settings",
     PyMusaCachingAllocatorSetAllocatorSettings,
     METH_O,
     nullptr},
    {"_musa_getAllocatorBackend",
     PyMusaGetAllocatorBackend,
     METH_NOARGS,
     nullptr},
    {"_musa_register_unified_allocator",
     PyMusaRegisterUnifiedAllocator,
     METH_NOARGS,
     nullptr},
    {"_musa_register_unified_cpu_allocator",
     PyMusaRegisterUnifiedCPUAllocator,
     METH_NOARGS,
     nullptr},
    {"_musa_reset_unified_cpu_allocator",
     PyMusaResetUnifiedCPUAllocator,
     METH_NOARGS,
     nullptr},
    {nullptr}};

static PyMethodDef MusaStreamMethods[] = {
    {"_musa_getDefaultStream", PyMusaGetDefaultStream, METH_O, nullptr},
    {"_musa_getCurrentStream", PyMusaGetCurrentStream, METH_O, nullptr},
    {"_musa_getCurrentRawStream", PyMusaGetCurrentRawStream, METH_O, nullptr},
    {"_musa_getStreamFromExternal",
     PyMusaGetStreamFromExternal,
     METH_VARARGS,
     nullptr},
    {"_musa_setStream",
     castPyCFunctionWithKeywords(PyMusaSetStream),
     METH_VARARGS | METH_KEYWORDS,
     nullptr},
    {"_musa_sleep", PyMusaSleep, METH_O, nullptr},
    {nullptr}};

static PyMethodDef MusaDeviceMethods[] = {
    {"_musa_init", PyMusaInitExtension, METH_NOARGS, nullptr},
    {"_musa_register_device_hook",
     PyMusaRegisterDeviceHook,
     METH_NOARGS,
     nullptr},
    {"_musa_getDevice", PyMusaGetDevice, METH_NOARGS, nullptr},
    {"_musa_getDeviceCount", PyMusaGetDeviceCount, METH_NOARGS, nullptr},
    {"_musa_setDevice", PyMusaSetDevice, METH_O, nullptr},
    {"_musa_exchangeDevice", PyMusaExchangeDevice, METH_O, nullptr},
    {"_musa_maybeExchangeDevice", PyMusaMaybeExchangeDevice, METH_O, nullptr},
    {"_musa_canDeviceAccessPeer",
     PyMusaCanDeviceAccessPeer,
     METH_VARARGS,
     nullptr},
    {"_musa_musaCachingAllocator_raw_delete",
     THCPModule_musaCachingAllocator_raw_delete,
     METH_O,
     nullptr},
    {"_musa_musaCachingAllocator_raw_alloc",
     THCPModule_musaCachingAllocator_raw_alloc,
     METH_VARARGS,
     nullptr},
    {"_musa_musaCachingAllocator_enable",
     THCPModule_musaCachingAllocator_enable,
     METH_O,
     nullptr},
    {"_musa_clearMublasWorkspaces",
     THCPModule_clearBlasWorkspaces_wrap,
     METH_NOARGS,
     nullptr},
    {"_musa_synchronize", PyMusaSynchronize, METH_NOARGS, nullptr},
    {"_musa_set_sync_debug_mode", PyMusaSetSyncDebugMode, METH_O, nullptr},
    {"_musa_get_sync_debug_mode", PyMusaGetSyncDebugMode, METH_NOARGS, nullptr},
    {"_mudnn_version", PyMusaMudnnVersion, METH_NOARGS, nullptr},
    {"_musa_ipc_collect", PyMusaIPCCollect, METH_NOARGS, nullptr},
    {"_musa_isInBadFork", PyMusaIsInBadFork, METH_NOARGS, nullptr},
    {"_musa_getArchFlags", PyMusaGetArchFlags, METH_NOARGS, nullptr},
    {"_musa_isCurrentStreamCapturing",
     THCPModule_isCurrentStreamCapturing_wrap,
     METH_NOARGS,
     nullptr},
    {nullptr}};

// TODO: If we need to re-implement too much methods defined in torch::dynamo,
// define a dynamo module for better readability.
static PyMethodDef DynamoMethods[] = {
    {"_empty_strided_musa", PyMusaEmptyStridedMusa, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

static PyMethodDef MCCLMethods[] = {
    {"_mccl_version", THMPModule_mccl_version, METH_NOARGS, nullptr},
    {"_mccl_version_suffix",
     THMPModule_mccl_version_suffix,
     METH_NOARGS,
     nullptr},
    {nullptr, nullptr, 0, nullptr}};

static PyMethodDef MUSAContextMethods[] = {
    {"_musa_getCurrentBlasHandle",
     PyMUSAGetCurrentBlasHandle,
     METH_NOARGS,
     nullptr},
    {"_musa_getCurrentBlasLtHandle",
     PyMUSAGetCurrentBlasLtHandle,
     METH_NOARGS,
     nullptr},
    {nullptr}};

// We choose to ignore certain blocks that are currently allocated
// when we set the pool to its checkpoint. For those blocks, we need
// to swap out the deleter function of their corresponding blocks
// so that a deallocation is not triggered when they die.
void removeStorageDeleterFns(
    const std::vector<c10::StorageImpl*>& stale_live_storages,
    std::unordered_set<void*> definitely_stale_pointers) {
  for (c10::StorageImpl* stale_storage : stale_live_storages) {
    auto ptr = stale_storage->data_ptr().get();
    auto allocated_pointer = definitely_stale_pointers.find(ptr);
    TORCH_CHECK(allocated_pointer != definitely_stale_pointers.end());
    auto t = c10::musa::MUSACachingAllocator::get();
    bool succeeded = stale_storage->mutable_data_ptr().compare_exchange_deleter(
        t->raw_deleter(), &c10::detail::deleteNothing);

    TORCH_CHECK(
        succeeded,
        "Unexpected deleter function on storage, could not swap function");
  }
}

void addStorageDeleterFns(
    std::vector<c10::StorageImpl*>& storages_to_add_deleters_to,
    c10::musa::MUSACachingAllocator::CheckpointDelta& delta) {
  std::unordered_map<void*, c10::StorageImpl*> storages;
  for (auto& storage : storages_to_add_deleters_to) {
    storages[storage->data_ptr().get()] = storage;
  }

  for (auto& data_ptr : delta.dataptrs_allocd) {
    auto storage_pair = storages.find(data_ptr.get());
    if (storage_pair != storages.end()) {
      auto ctx = storage_pair->second->data_ptr().get_context();
      TORCH_CHECK(ctx == nullptr, " Not expecting deleter function");
      storage_pair->second->set_data_ptr_noswap(std::move(data_ptr));
    } else {
      data_ptr.release_context();
    }
  }
}

static void RegisterMUSAPluggableAllocator(PyObject* module) {
  // Bind MUSAPluggableAllocator releated C++ interfaces to Python
  auto m = py::handle(module).cast<py::module>();

  py::class_<
      c10::musa::MUSACachingAllocator::MUSAAllocator,
      std::shared_ptr<c10::musa::MUSACachingAllocator::MUSAAllocator>>(
      m, "_musa_MUSAAllocator");
  m.def("_musa_getAllocator", []() {
    return py::cast(torch::musa::MUSAPluggableAllocator::getCurrentAllocator());
  });
  m.def(
      "_musa_changeCurrentAllocator",
      [](const std::shared_ptr<c10::musa::MUSACachingAllocator::MUSAAllocator>&
             allocator) {
        torch::musa::MUSAPluggableAllocator::changeCurrentAllocator(allocator);
      });

  py::class_<
      torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator,
      c10::musa::MUSACachingAllocator::MUSAAllocator,
      std::shared_ptr<
          torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator>>(
      m, "_MUSAPluggableAllocator")
      .def(
          "set_init_fn",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(int);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_init_fn(func);
          })
      .def(
          "set_reset_fn",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void();
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_reset_fn(func);
          })
      .def(
          "set_memory_fraction_fn",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(double, int);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_memory_fraction_fn(func);
          })
      .def(
          "set_base_alloc_fn",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void*(void*, size_t*);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_base_alloc_fn(func);
          })
      .def(
          "set_record_stream_fn",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(void*, musaStream_t);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_record_stream_fn(func);
          })
      .def(
          "set_begin_allocate_to_pool",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(
                int, c10::musa::MempoolId_t, std::function<bool(musaStream_t)>);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_begin_allocate_to_pool(func);
          })
      .def(
          "set_end_allocate_to_pool_fn",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(int, c10::musa::MempoolId_t);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_end_allocate_to_pool_fn(func);
          })
      .def(
          "set_release_pool",
          [](torch::musa::MUSAPluggableAllocator::MUSAPluggableAllocator& self,
             uint64_t func_ptr) {
            using FuncType = void(int, c10::musa::MempoolId_t);
            std::function<FuncType> func =
                reinterpret_cast<FuncType*>(func_ptr);
            self.set_release_pool(func);
          });

  // NOLINTNEXTLINE(bugprone-unused-raii)
  py::class_<
      c10::musa::MUSACachingAllocator::AllocatorState,
      std::shared_ptr<c10::musa::MUSACachingAllocator::AllocatorState>>(
      m, "_musa_MUSAAllocator_AllocatorState");

  m.def("_storage_Use_Count", [](size_t storage_impl_ptr) {
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    c10::StorageImpl* storage_impl = (c10::StorageImpl*)storage_impl_ptr;
    return c10::raw::weak_intrusive_ptr::use_count(storage_impl);
  });

  m.def(
      "_tensors_data_ptrs_at_indices_equal",
      [](py::list& tensors, py::list& data_ptrs, py::list& indices) {
        for (size_t i = 0, end = indices.size(); i < end; ++i) {
          auto index = indices[i].cast<int64_t>();
          auto t = tensors[index].cast<at::Tensor>();
          auto data_ptr = data_ptrs[index].cast<int64_t>();
          if (reinterpret_cast<int64_t>(t.data_ptr()) != data_ptr) {
            return false;
          }
        }
        return true;
      });

  m.def(
      "_construct_MUSA_Tensor_From_Storage_And_Metadata",
      [](py::dict& metadata, c10::Storage s) {
        auto dtype_arg = metadata["dtype"].ptr();
        auto meta = c10::scalarTypeToTypeMeta(torch::toScalarType(dtype_arg));

        constexpr c10::DispatchKeySet musa_dks(c10::DispatchKey::PrivateUse1);
        at::Tensor tensor = at::detail::make_tensor_base<c10::TensorImpl>(
            std::move(s), musa_dks, meta);

        tensor.unsafeGetTensorImpl()->set_sizes_and_strides(
            metadata["size"].cast<std::vector<int64_t>>(),
            metadata["stride"].cast<std::vector<int64_t>>());
        tensor.unsafeGetTensorImpl()->set_storage_offset(
            metadata["storage_offset"].cast<int64_t>());
        return tensor;
      });

  m.def("_musa_isHistoryEnabled", []() {
    return c10::musa::MUSACachingAllocator::isHistoryEnabled();
  });

  m.def("_musa_setMemoryMetadata", [](const std::string& metadata) {
    c10::musa::MUSACachingAllocator::setUserMetadata(metadata);
  });

  m.def("_musa_getMemoryMetadata", []() {
    return c10::musa::MUSACachingAllocator::getUserMetadata();
  });

  m.def("_musa_customAllocator", [](uint64_t malloc_ptr, uint64_t free_ptr) {
    using torch::musa::MUSAPluggableAllocator::MallocFuncType;
    using torch::musa::MUSAPluggableAllocator::FreeFuncType;
    std::function<MallocFuncType> malloc_fn =
        reinterpret_cast<MallocFuncType*>(malloc_ptr);
    std::function<FreeFuncType> free_fn =
        reinterpret_cast<FreeFuncType*>(free_ptr);

    return torch::musa::MUSAPluggableAllocator::createCustomAllocator(
        malloc_fn, free_fn);
  });

  m.def("_get_musa_unified_allocator", []() {
    return c10::get_pluggable_allocator();
  });

  m.def(
      "_musa_beginAllocateToPool",
      [](c10::DeviceIndex device, c10::musa::MempoolId_t mempool_id) {
        c10::musa::MUSACachingAllocator::beginAllocateToPool(
            device, mempool_id, [](musaStream_t) { return true; });
      });

  m.def(
      "_musa_beginAllocateCurrentStreamToPool",
      [](c10::DeviceIndex device, c10::musa::MempoolId_t mempool_id) {
        auto stream = at::musa::getCurrentMUSAStream(device);
        TORCH_CHECK(stream, "Expected stream capture to be under way");
        c10::musa::MUSACachingAllocator::beginAllocateToPool(
            device, mempool_id, [stream](musaStream_t target) {
              return target == stream;
            });
      });

  m.def(
      "_musa_beginAllocateCurrentThreadToPool",
      [](c10::DeviceIndex device, c10::musa::MempoolId_t mempool_id) {
        auto tid = std::this_thread::get_id();

        c10::musa::MUSACachingAllocator::beginAllocateToPool(
            device, mempool_id, [=](musaStream_t) {
              auto current_tid = std::this_thread::get_id();
              return current_tid == tid;
            });
      });

  m.def(
      "_musa_endAllocateToPool",
      [](c10::DeviceIndex device, c10::musa::MempoolId_t mempool_id) {
        c10::musa::MUSACachingAllocator::endAllocateToPool(device, mempool_id);
      });

  m.def(
      "_musa_endAllocateCurrentStreamToPool",
      [](c10::DeviceIndex device, c10::musa::MempoolId_t mempool_id) {
        c10::musa::MUSACachingAllocator::endAllocateToPool(device, mempool_id);
      });

  m.def(
      "_musa_releasePool",
      [](c10::DeviceIndex device, at::musa::MempoolId_t mempool_id) {
        c10::musa::MUSACachingAllocator::releasePool(device, mempool_id);
      });

  m.def(
      "_musa_checkPoolLiveAllocations",
      [](c10::DeviceIndex device,
         at::musa::MempoolId_t mempool_id,
         const py::set& expected_live_allocations) {
        std::unordered_set<void*> allocations;
        allocations.reserve(expected_live_allocations.size());
        for (auto& elem : expected_live_allocations) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          allocations.insert(reinterpret_cast<void*>(py::cast<size_t>(elem)));
        }
        return c10::musa::MUSACachingAllocator::checkPoolLiveAllocations(
            device, mempool_id, allocations);
      });

  m.def(
      "_musa_getCheckpointState",
      [](c10::DeviceIndex device, c10::musa::MempoolId_t id) {
        return c10::musa::MUSACachingAllocator::getCheckpointState(device, id);
      });

  m.def(
      "_musa_setCheckpointPoolState",
      [](c10::DeviceIndex device,
         std::shared_ptr<c10::musa::MUSACachingAllocator::AllocatorState> pps,
         const std::vector<size_t>& stale_storages_ptr,
         const std::vector<size_t>& storages_to_add_deleters_to_ptr = {}) {
        std::unordered_set<c10::StorageImpl*> ptr_set;
        std::vector<c10::StorageImpl*> ptrs;
        for (size_t ptr_int : stale_storages_ptr) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          c10::StorageImpl* ptr = (c10::StorageImpl*)ptr_int;
          if (!ptr_set.count(ptr)) {
            ptrs.push_back(ptr);
            ptr_set.insert(ptr);
          }
        }
        auto delta = c10::musa::MUSACachingAllocator::setCheckpointPoolState(
            device, std::move(pps));
        auto& freed_pointers = delta.ptrs_freed;

        std::unordered_set<void*> allocd_set;
        for (auto& data_ptr : delta.dataptrs_allocd) {
          allocd_set.insert(data_ptr.get());
        }
        std::unordered_set<void*> freed_pointer_set;
        size_t definite_freed_count = 0;
        for (void* ptr : freed_pointers) {
          if (!allocd_set.count(ptr)) {
            definite_freed_count += 1;
          }
          freed_pointer_set.insert((ptr));
        }

        // that block has already been freed,
        // so even those this will error, so too will the allocator
        // when the corresponding tensor dies because there is no
        // live tensor corresponding to it

        TORCH_CHECK(
            ptr_set.size() >= definite_freed_count,
            "Any stale tensors which are being manually freed"
            " must be passed to set checkpoint");

        removeStorageDeleterFns(ptrs, freed_pointer_set);
        std::vector<c10::StorageImpl*> storages_to_add_deleters_to;
        storages_to_add_deleters_to.reserve(
            storages_to_add_deleters_to_ptr.size());
        for (size_t ptr_int : storages_to_add_deleters_to_ptr) {
          // NOLINTNEXTLINE(performance-no-int-to-ptr)
          storages_to_add_deleters_to.push_back((c10::StorageImpl*)ptr_int);
        }

        addStorageDeleterFns(storages_to_add_deleters_to, delta);
      });

  m.def("_has_Standard_Deleter", [](size_t storage_impl_ptr) {
    c10::StorageImpl* storage_impl = (c10::StorageImpl*)storage_impl_ptr;
    auto alloc = c10::musa::MUSACachingAllocator::get();
    return (storage_impl->data_ptr().get_deleter() == alloc->raw_deleter());
  });

  m.def(
      "_set_storage_access_error_msg", [](const at::Tensor& t, std::string s) {
        t.unsafeGetTensorImpl()
            ->release_storage_and_set_meta_custom_data_ptr_error_msg_(s);
      });

  m.def("_free_And_Remove_DeleterFn", [](size_t storage_impl_ptr) {
    c10::StorageImpl* storage_impl = (c10::StorageImpl*)storage_impl_ptr;
    auto alloc = c10::musa::MUSACachingAllocator::get();
    auto data_ptr = storage_impl->data_ptr().get();
    bool succeeded = storage_impl->mutable_data_ptr().compare_exchange_deleter(
        alloc->raw_deleter(), c10::detail::deleteNothing);
    TORCH_CHECK(succeeded, "Expected standard deleter");
    c10::musa::MUSACachingAllocator::raw_delete(data_ptr);
  });

  m.def(
      "_set_storage_data_ptr_access_error_msg",
      [](size_t storage_impl_ptr, std::string s) {
        // NOLINTNEXTLINE(performance-no-int-to-ptr)
        c10::StorageImpl* storage_impl = (c10::StorageImpl*)storage_impl_ptr;
        storage_impl->release_data_and_set_meta_custom_data_ptr_error_msg_(s);
      });

  // The interfaces above is a minimum set that enables Pluggable Allocator.
  // There are some other "cuda_graph_tree" related interfaces in the
  // torch/csrc/cuda/Module.cpp file that we should adapt in the future.
}

static void RegisterMemPool(PyObject* module) {
  // Bind MemPool releated C++ interfaces to Python
  auto m = py::handle(module).cast<py::module>();
  py::class_<c10::musa::MemPool, std::shared_ptr<c10::musa::MemPool>>(
      m, "_MemPool")
      .def(py::init(
          [](std::shared_ptr<c10::musa::MUSACachingAllocator::MUSAAllocator>
                 allocator,
             bool is_user_created,
             bool use_on_oom,
             bool no_split) {
            torch::utils::device_lazy_init(at::kMUSA);
            return std::make_shared<::c10::musa::MemPool>(
                std::move(allocator), is_user_created, use_on_oom, no_split);
          }))
      .def_property_readonly("id", &::c10::musa::MemPool::id)
      .def("use_count", &::c10::musa::MemPool::use_count);
}

static PyObject* module;
static std::vector<PyMethodDef> methods;

namespace torch::musa {
void initMusartBindings(PyObject* module);
void initMttxBindings(PyObject* module);
} // namespace torch::musa

PyObject* InitMusaModule() {
  at::internal::lazy_init_num_threads();

  // Initialize some Python bindings.
  torch::musa::InitializePythonBindings();

#define ASSERT_TRUE(cmd) \
  if (!(cmd))            \
  return nullptr

  THPUtils_addPyMethodDefs(methods, torch::musa::GetTensorMethods());
  THPUtils_addPyMethodDefs(methods, GetStorageSharingMethods());
  THPUtils_addPyMethodDefs(methods, MusaDeviceMethods);
  THPUtils_addPyMethodDefs(methods, MusaStreamMethods);
  THPUtils_addPyMethodDefs(methods, MusaMemoryMethods);
  THPUtils_addPyMethodDefs(methods, at::musa::GetContextMethods());
  THPUtils_addPyMethodDefs(methods, DynamoMethods);
  THPUtils_addPyMethodDefs(methods, MCCLMethods);
  THPUtils_addPyMethodDefs(methods, MUSAContextMethods);

  static struct PyModuleDef musa_module = {
      PyModuleDef_HEAD_INIT, "torch_musa._MUSAC", nullptr, -1, methods.data()};
  module = PyModule_Create(&musa_module);
  ASSERT_TRUE(module);

  THMPStream_init(module);
  THMPEvent_init(module);
  THCPGraph_init(module);

#ifdef USE_MCCL
  torch::musa::python::InitCommMethods(module);
  AddMusaProcessGroupMethods(module);
#endif

  torch::musa::initMusartBindings(module);
  torch::musa::initMttxBindings(module);

  // Register MUSA aoti runner
  torch::inductor::initAOTIMUSARunnerBindings(module);

  // Register MUSA device properties
  RegisterMusaDeviceProperties(module);

  RegisterMUSAPluggableAllocator(module);
  RegisterMemPool(module);

  // for methods that may rely on backend's behavior,
  // we will replace PyTorch's original implementation
  auto py_module = py::reinterpret_borrow<py::module>(module);
  py_module.def(
      "_conv_determine_backend_memory_format", DetermineBackendMemoryFormat);

  py_module.def(
      "_musa_memcpy_async",
      &MusaMemcpyAsyncTensor,
      py::arg("dst"),
      py::arg("src"),
      py::arg("use_ce") = false);

  return module;
}
