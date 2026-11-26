"""CUDA-to-MUSA compatibility patches applied by :mod:`torch_musa.cuda_compat`."""

# Imports are local on purpose: optional backends must only be loaded when the
# relevant patch runs, and eager imports can create cycles while torch_musa is
# still initialising.
# pylint: disable=import-outside-toplevel

import functools
import importlib
import os
import types
import sys
from typing import Any, Callable, Optional, List
from contextlib import contextmanager
import torch
import torch_musa

# Registry for patch functions
_patch_registry: List[Callable[[], None]] = []


def patch_function(func: Callable[[], None]) -> Callable[[], None]:
    _patch_registry.append(func)
    return func


def _translate_device(device: Any) -> Any:
    if isinstance(device, str):
        if device == "cuda" or device.startswith("cuda:"):
            return "musa" + device[4:]
    elif isinstance(device, torch.device) and device.type == "cuda":
        return torch.device("musa", device.index)
    return device


def _translate_device_seq(value: Any):
    if isinstance(value, (list, tuple)):
        return type(value)([_translate_device(item) for item in value])
    return _translate_device(value)


def _device_wrapper(
    func: Callable,
    positional: Optional[int] = None,
    device_key: str = "device",
) -> Callable:

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        if positional is not None and len(args) > positional:
            args_list = list(args)
            args_list[positional] = _translate_device(args_list[positional])
            args = tuple(args_list)
        elif device_key in kwargs:
            kwargs[device_key] = _translate_device(kwargs[device_key])
        return func(*args, **kwargs)

    return wrapped


def _wrap_to_method(func: Callable) -> Callable:
    """Translate ``cuda`` in any positional device argument of ``.to()``.

    ``Tensor.to``/``Module.to`` accept ``to(device)``, ``to(dtype, device)`` and
    ``to(device, dtype)``, so a single positional index cannot cover them.
    """

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        if args:
            args = (args[0],) + tuple(_translate_device(arg) for arg in args[1:])
        if "device" in kwargs:
            kwargs["device"] = _translate_device(kwargs["device"])
        return func(*args, **kwargs)

    return wrapped


def _normalize_device_id(value: Any) -> Any:
    """Normalize distributed ``device_id`` arguments to a ``torch.device``."""
    if value is None:
        return None
    if isinstance(value, str):
        return torch.device(value)
    if isinstance(value, int):
        return torch.device("musa", value)
    return _translate_device(value)


def _translate_backend(backend: Any) -> Any:
    """Translate the ``'nccl'`` distributed backend to ``'mccl'``."""
    if isinstance(backend, str):
        if backend.lower() == "nccl":
            return "mccl"
    elif isinstance(backend, torch.distributed.Backend) and backend.name == "NCCL":
        return "mccl"
    return backend


@patch_function
def _patch_env() -> None:
    """Map CUDA process-level environment variables onto their MUSA names.

    ``MUSA_VISIBLE_DEVICES`` stays authoritative. When it is set, CUDA-probing
    libraries see the same list through ``CUDA_VISIBLE_DEVICES``; when it is
    absent, a CUDA-authored launcher that sets only ``CUDA_VISIBLE_DEVICES``
    still restricts the visible MUSA devices. With TORCH_MUSA_CUDA_COMPAT=1,
    ``torch_musa._full`` also applies this mapping before querying devices.
    """
    musa_visible = os.environ.get("MUSA_VISIBLE_DEVICES")
    cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if musa_visible is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = musa_visible
    elif cuda_visible is not None:
        os.environ["MUSA_VISIBLE_DEVICES"] = cuda_visible

    if "CUDA_LAUNCH_BLOCKING" in os.environ:
        os.environ.setdefault(
            "MUSA_LAUNCH_BLOCKING", os.environ["CUDA_LAUNCH_BLOCKING"]
        )


@patch_function
def _patch_torch_device() -> None:
    _original_torch_device = torch.device

    class _DeviceFactoryMeta(type):
        def __instancecheck__(cls, instance):
            if _original_torch_device is not None:
                return isinstance(instance, _original_torch_device)
            return False

        def __subclasscheck__(cls, subclass):
            if _original_torch_device is not None:
                return issubclass(subclass, _original_torch_device)
            return False

    class _DeviceFactory(metaclass=_DeviceFactoryMeta):
        """Stand-in for ``torch.device`` translating ``cuda`` to ``musa``.

        ``torch.device`` is not subclassable, so this is a factory class whose
        metaclass keeps ``isinstance(x, torch.device)`` working for real devices.
        All calling conventions are supported: ``torch.device('cuda:0')``,
        ``torch.device('cuda', 0)`` and ``torch.device(type='cuda', index=0)``.
        """

        # ``type`` mirrors the keyword accepted by torch.device.
        # pylint: disable-next=redefined-builtin
        def __new__(cls, device=None, index=None, *, type=None):
            if type is not None:
                device = type
            if isinstance(device, _original_torch_device):
                if device.type == "cuda":
                    index = device.index if index is None else index
                    device = "musa"
                else:
                    return device
            if isinstance(device, str):
                device = _translate_device(device)
            if index is not None:
                return _original_torch_device(device, index)
            if device is not None:
                return _original_torch_device(device)
            return _original_torch_device()

    # Device instances reduce to ``torch.device(str)``; give the factory a
    # public, importable identity so pickle can serialize that reference.
    _DeviceFactory.__module__ = "torch"
    _DeviceFactory.__qualname__ = "device"
    _DeviceFactory.__name__ = "device"

    def _register_device_schema_type(wrapper) -> None:
        """Teach ``torch.library.infer_schema`` about the patched torch.device."""
        import typing

        from torch._library import infer_schema as infer_schema_module

        supported_types = infer_schema_module.SUPPORTED_PARAM_TYPES
        for annotation, schema_type in list(supported_types.items()):
            if annotation is _original_torch_device:
                supported_types[wrapper] = schema_type
            elif any(
                arg is _original_torch_device for arg in typing.get_args(annotation)
            ):
                supported_types[typing.Optional[wrapper]] = schema_type
        torch.device = _DeviceFactory

    from torch.jit._builtins import _register_builtin

    _register_builtin(_DeviceFactory, "aten::device")

    from torch.fx.graph import _register_custom_builtin

    _register_custom_builtin("device", "from torch import device", _DeviceFactory)

    _register_device_schema_type(_DeviceFactory)


def _make_proxy_meta(base):
    class _TorchTypeProxyMeta(type(base)):
        # Metaclass protocol methods bind ``cls``, not ``self``.
        # pylint: disable=no-self-argument

        def __instancecheck__(cls, instance):
            return super().__instancecheck__(instance) or isinstance(instance, base)

        def __subclasscheck__(cls, subclass):
            return super().__subclasscheck__(subclass) or issubclass(subclass, base)

        def __eq__(cls, other):
            return other is base or type.__eq__(cls, other)

        __hash__ = type.__hash__

    return _TorchTypeProxyMeta


@patch_function
def _patch_generator_event() -> None:
    # pylint: disable-next=invalid-metaclass
    class _GeneratorProxy(torch.Generator, metaclass=_make_proxy_meta(torch.Generator)):
        def __new__(cls, device=None):
            if device is None:
                return super().__new__(cls)  # pylint: disable=no-value-for-parameter
            return super().__new__(cls.__mro__[1], _translate_device(device))

    _GeneratorProxy.__doc__ = getattr(torch.Generator, "__doc__", None)
    # Generator instances reduce to ``torch.Generator(device)``; keep the
    # proxy resolvable by that public name for pickle.
    _GeneratorProxy.__module__ = "torch"
    _GeneratorProxy.__qualname__ = "Generator"
    _GeneratorProxy.__name__ = "Generator"
    torch.Generator = _GeneratorProxy

    # pylint: disable-next=invalid-metaclass
    class _EventProxy(torch.Event, metaclass=_make_proxy_meta(torch.Event)):
        def __new__(cls, *args, **kwargs):
            if args:
                args = (_translate_device(args[0]),) + args[1:]
            if "device" in kwargs:
                kwargs["device"] = _translate_device(kwargs["device"])
            # torch >= 2.13 rejects subclass instances in
            # Stream.record_event, so build a base-class instance.
            return super().__new__(cls.__mro__[1], *args, **kwargs)

    _EventProxy.__doc__ = getattr(torch.Event, "__doc__", None)
    torch.Event = _EventProxy


@patch_function
def _patch_generic_stream() -> None:
    """Translate ``torch.Stream("cuda")`` to a MUSA stream.

    ``torch.Stream`` is an immutable pybind type, so the factory mirrors the
    ``torch.device`` pattern. ``__eq__`` lets identity checks such as
    ``torch.Stream in type(stream).mro()`` succeed against the original class.
    """
    original_stream = torch.Stream

    class _StreamFactoryMeta(type):
        # pylint: disable-next=keyword-arg-before-vararg
        def __call__(cls, device=None, *args, **kwargs):
            if device is None:
                device = "musa"
            if isinstance(device, (str, torch.device)):
                device = torch.device(device)
            return torch.musa.Stream(device=device, *args, **kwargs)

        def __instancecheck__(cls, instance):
            return isinstance(instance, original_stream)

        def __subclasscheck__(cls, subclass):
            return issubclass(subclass, original_stream)

        def __eq__(cls, other):
            return other is original_stream or type.__eq__(cls, other)

        __hash__ = type.__hash__

    class _StreamFactory(metaclass=_StreamFactoryMeta):
        pass

    torch.Stream = _StreamFactory


@patch_function
def _patch_autocast() -> None:
    torch.autocast.__init__ = _device_wrapper(torch.autocast.__init__, 1, "device_type")
    torch.amp.GradScaler.__init__ = _device_wrapper(torch.amp.GradScaler.__init__, 1)
    torch.amp.custom_fwd = _device_wrapper(
        torch.amp.custom_fwd, device_key="device_type"
    )
    torch.amp.custom_bwd = _device_wrapper(
        torch.amp.custom_bwd, device_key="device_type"
    )

    _device_type_0_wrapper = functools.partial(
        _device_wrapper, positional=0, device_key="device_type"
    )
    torch.is_autocast_enabled = _device_type_0_wrapper(torch.is_autocast_enabled)
    torch.set_autocast_enabled = _device_type_0_wrapper(torch.set_autocast_enabled)
    torch.get_autocast_dtype = _device_type_0_wrapper(torch.get_autocast_dtype)
    torch.set_autocast_dtype = _device_type_0_wrapper(torch.set_autocast_dtype)


_TENSOR_NEW_METHODS = (
    "new_empty",
    "new_empty_strided",
    "new_full",
    "new_ones",
    "new_tensor",
    "new_zeros",
)


@patch_function
def _patch_tensor_methods() -> None:
    torch.Tensor.to = _wrap_to_method(torch.Tensor.to)
    torch.Tensor.pin_memory = _device_wrapper(torch.Tensor.pin_memory, 1)
    torch.Tensor.cuda = _device_wrapper(torch.Tensor.musa, 1)
    torch.Tensor.is_cuda = torch.Tensor.is_musa

    for name in _TENSOR_NEW_METHODS:
        func = getattr(torch.Tensor, name, None)
        wrapped = _device_wrapper(func)
        setattr(torch.Tensor, name, wrapped)


@patch_function
def _patch_nn_module() -> None:
    torch.nn.Module.cuda = torch.nn.Module.musa
    torch.nn.Module.to = _wrap_to_method(torch.nn.Module.to)
    torch.nn.Module.to_empty = _device_wrapper(torch.nn.Module.to_empty)


def _register_jit_builtin_alias(original_fn, wrapped_fn) -> None:
    from torch.jit._builtins import _find_builtin, _register_builtin

    builtin = _find_builtin(original_fn)
    if builtin is not None:
        _register_builtin(wrapped_fn, builtin)


_EXTRA_FACTORIES = (
    "zeros_like",
    "randint_like",
    "randn_like",
    "ones_like",
    "full_like",
    "empty_like",
    "normal",
)
_AOT_CACHE_SALT = "torch_musa-cuda-compat-factories-v1"


@patch_function
def _patch_factories() -> None:
    from torch.utils._device import _device_constructors

    fn_names = []
    for factory in _device_constructors():
        name = getattr(factory, "__name__", None)
        if name:
            fn_names.append(name)

    fn_names.extend(_EXTRA_FACTORIES)

    wrapped_names = []
    for name in fn_names:
        original = getattr(torch, name, None)
        if original is None:
            continue
        wrapped = _device_wrapper(original)
        _register_jit_builtin_alias(original, wrapped)
        setattr(torch, name, wrapped)
        wrapped_names.append(name)

    # ``aten::from_file`` has no MUSA kernel; read the mapping on the host and
    # copy the result to the requested MUSA device.
    original_from_file = getattr(torch, "from_file", None)
    if original_from_file is not None:

        @functools.wraps(original_from_file)
        def from_file(*args, **kwargs):
            target = _translate_device(kwargs.get("device"))
            try:
                target_is_musa = (
                    target is not None and torch.device(target).type == "musa"
                )
            except (TypeError, RuntimeError):
                target_is_musa = False
            if not target_is_musa:
                return original_from_file(*args, **kwargs)
            kwargs["device"] = "cpu"
            return original_from_file(*args, **kwargs).to(target)

        _register_jit_builtin_alias(original_from_file, from_file)
        torch.from_file = from_file
        wrapped_names.append("from_file")

    import torch._inductor.config as inductor_config

    safelist = inductor_config.unsafe_marked_cacheable_functions
    for name in wrapped_names:
        safelist.setdefault(f"torch.{name}", _AOT_CACHE_SALT)


class _CudartWrapper:
    """
    Wrapper for CUDA runtime that translates calls to MUSA runtime.

    This allows code like `torch.cuda.cudart().cudaHostRegister(...)` to work
    on MUSA by translating to `torch_musa.musart().musaHostRegister(...)`.

    Several MUSA runtime bindings use a different calling convention than the
    CUDA runtime (``musaMemGetInfo`` returns a tuple and takes a device index,
    for example), so those are adapted to the CUDA contract. Resolved
    attributes are cached in ``__dict__`` to avoid repeated ``__getattr__``.
    """

    # Mapping from CUDA runtime function names to MUSA equivalents
    _CUDA_TO_MUSA = {
        "cudaHostRegister": "musaHostRegister",
        "cudaHostUnregister": "musaHostUnregister",
        "cudaMemGetInfo": "musaMemGetInfo",
        "cudaGetErrorString": "musaGetErrorString",
        "cudaProfilerStart": "musaProfilerStart",
        "cudaProfilerStop": "musaProfilerStop",
    }

    def __init__(self, musart_module):
        self._musart = musart_module

    @staticmethod
    def _write_pointer(pointer, value, ctype) -> None:
        import ctypes

        ctypes.cast(pointer, ctypes.POINTER(ctype)).contents.value = value

    def _cuda_mem_get_info(self, *args):
        """CUDA ``cudaMemGetInfo(free*, total*)`` over MUSA's tuple API."""
        import ctypes

        if len(args) >= 2:
            free, total = self._musart.musaMemGetInfo(torch.musa.current_device())
            self._write_pointer(args[0], free, ctypes.c_size_t)
            self._write_pointer(args[1], total, ctypes.c_size_t)
            return int(self._musart.musaError.success)
        if len(args) == 1:
            return self._musart.musaMemGetInfo(int(args[0]))
        return self._musart.musaMemGetInfo(torch.musa.current_device())

    def _cuda_get_error_string(self, error):
        """Accept the integer code CUDA callers pass; MUSA wants its enum."""
        try:
            return self._musart.musaGetErrorString(error)
        except TypeError:
            return self._musart.musaGetErrorString(self._musart.musaError(int(error)))

    def _cuda_get_device_count(self, pointer):
        import ctypes

        self._write_pointer(pointer, torch.musa.device_count(), ctypes.c_int)
        return int(self._musart.musaError.success)

    def _cuda_get_device(self, pointer):
        import ctypes

        self._write_pointer(pointer, torch.musa.current_device(), ctypes.c_int)
        return int(self._musart.musaError.success)

    def _cuda_set_device(self, device):
        torch.musa.set_device(int(device))
        return int(self._musart.musaError.success)

    def _cuda_device_synchronize(self):
        torch.musa.synchronize()
        return int(self._musart.musaError.success)

    def _cuda_stream_create(self, pointer):
        """Accept a CUDA ``cudaStream_t*`` and write the handle through it."""
        import ctypes

        address = (
            pointer
            if isinstance(pointer, int)
            else ctypes.cast(pointer, ctypes.c_void_p).value
        )
        return self._musart.musaStreamCreate(address)

    def _cuda_stream_destroy(self, handle):
        return self._musart.musaStreamDestroy(int(handle))

    def __getattr__(self, name):
        # Adapt MUSA runtime signatures to their CUDA counterparts.
        adapters = {
            "cudaMemGetInfo": self._cuda_mem_get_info,
            "cudaGetErrorString": self._cuda_get_error_string,
            "cudaGetDeviceCount": self._cuda_get_device_count,
            "cudaGetDevice": self._cuda_get_device,
            "cudaSetDevice": self._cuda_set_device,
            "cudaDeviceSynchronize": self._cuda_device_synchronize,
            "cudaStreamCreate": self._cuda_stream_create,
            "cudaStreamDestroy": self._cuda_stream_destroy,
        }
        if name in adapters:
            value = adapters[name]
            object.__setattr__(self, name, value)
            return value

        # Translate CUDA runtime function names to MUSA equivalents
        if name in self._CUDA_TO_MUSA:
            musa_name = self._CUDA_TO_MUSA[name]
            value = getattr(self._musart, musa_name)
            # Cache in __dict__ for faster subsequent access
            object.__setattr__(self, name, value)
            return value

        # Try direct access (for any functions with same name)
        if hasattr(self._musart, name):
            value = getattr(self._musart, name)
            # Cache in __dict__ for faster subsequent access
            object.__setattr__(self, name, value)
            return value

        raise AttributeError(f"CUDA runtime has no attribute '{name}'")


def _make_nvtx_stub() -> types.ModuleType:
    mod = types.ModuleType("torch.cuda.nvtx")
    mod.__doc__ = "No-op NVTX stub for the CUDA-to-MUSA compat layer."

    # Keep the CUDA NVTX signatures; the stub bodies ignore their inputs and
    # ``range``/``id`` deliberately shadow the builtins with the same names.
    # pylint: disable=unused-argument,redefined-builtin,invalid-name
    def mark(msg: str) -> None:
        pass

    @contextmanager
    def range(msg: str):
        yield

    def range_push(msg: str) -> int:
        return 0

    def range_pop() -> None:
        pass

    def range_start(msg: str) -> int:
        return 0

    def range_end(id: int) -> None:
        pass

    for func in (mark, range, range_push, range_pop, range_start, range_end):
        setattr(mod, func.__name__, func)
    mod.__all__ = [
        "mark",
        "range",
        "range_push",
        "range_pop",
        "range_start",
        "range_end",
    ]
    return mod


def _make_cudart_factory() -> Callable[[], "_CudartWrapper"]:
    instance: List["_CudartWrapper"] = []

    def cudart() -> "_CudartWrapper":
        if not instance:
            instance.append(_CudartWrapper(torch.musa.musart()))
        return instance[0]

    return cudart


def _make_nccl_is_available() -> Callable:
    """CUDA-compatible ``torch.cuda.nccl.is_available`` probe.

    The low-level ``torch.cuda.nccl`` module (``unique_id``/``all_reduce``/...)
    needs the CUDA NCCL C bindings, which a MUSA build does not export. Report
    that honestly so callers stay on their portable fallback paths instead of
    reaching missing functions; distributed MCCL itself is still available
    through ``torch.distributed.is_nccl_available()``.
    """

    def is_available(tensors=None) -> bool:  # pylint: disable=unused-argument
        return hasattr(torch._C, "_nccl_all_reduce") and hasattr(
            torch.cuda.nccl, "all_reduce"
        )

    return is_available


class _CudaModuleWrapper(types.ModuleType):
    """``torch.cuda`` facade that resolves attributes against ``torch.musa``.

    Attributes that MUSA does not provide fall back to the original
    ``torch.cuda`` module, so code probing build-time flags (``has_magma``,
    ``_HAS_PYNVML``, ``_memory_viz``) keeps working after the swap.
    """

    def __init__(self, name: str, musa_module, original_module) -> None:
        super().__init__(name)
        self.__dict__["_musa_module"] = musa_module
        self.__dict__["_original_module"] = original_module
        self.__dict__["__path__"] = list(getattr(original_module, "__path__", []) or [])

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(f"module {self.__name__!r} has no attribute {name!r}")

        if name == "_get_device_index":
            # torch's helper rejects a musa ``torch.device`` because the layer
            # translated it before it arrives; use the MUSA-aware equivalent.
            from torch_musa.core._utils import _get_musa_device_index

            return _get_musa_device_index
        if name == "_device_count_nvml":
            # NVML is NVIDIA-specific; the MUSA device count is the meaningful
            # answer for code probing this CUDA shortcut.
            return self.__dict__["_musa_module"].device_count

        try:
            return getattr(self.__dict__["_musa_module"], name)
        except AttributeError:
            pass

        original_module = self.__dict__["_original_module"]
        if original_module is not None:
            try:
                return getattr(original_module, name)
            except AttributeError:
                pass

        raise AttributeError(
            f"torch.musa provides no counterpart for torch.cuda.{name}"
        )


@patch_function
def _patch_cuda_module() -> None:
    import torch_musa.core._lazy_init as lazy_init_module

    original_cuda = sys.modules.get("torch.cuda") or getattr(torch, "cuda", None)

    # Keep `from torch.cuda._memory_viz import ...` working after the swap.
    importlib.import_module("torch.cuda._memory_viz")

    nvtx_stub_module = _make_nvtx_stub()
    wrapper = _CudaModuleWrapper("torch.cuda", torch.musa, original_cuda)

    submodules = [
        ("amp", torch.musa.amp),
        ("random", torch_musa.core.random),
        ("nvtx", nvtx_stub_module),
        ("memory", torch.musa.memory),
        ("graphs", torch.musa.graphs),
        ("nccl", torch.musa.mccl),
        ("profiler", torch.musa.profiler),
        ("streams", torch_musa.core.stream),
    ]
    for name, module in submodules:
        setattr(wrapper, name, module)
        sys.modules[f"torch.cuda.{name}"] = module

    for name in ("autocast_mode", "common", "grad_scaler"):
        module = getattr(torch.musa.amp, name, None)
        if module is not None:
            sys.modules[f"torch.cuda.amp.{name}"] = module

    # torch.cuda.profiler controls CUPTI markers; there is no MUSA equivalent.
    if not hasattr(torch.musa.profiler, "start"):
        torch.musa.profiler.start = lambda: None
    if not hasattr(torch.musa.profiler, "stop"):
        torch.musa.profiler.stop = lambda: None

    setattr(wrapper, "CUDAGraph", torch.musa.MUSAGraph)
    wrapper.cudart = _make_cudart_factory()
    wrapper.has_magma = False
    setattr(wrapper, "_HAS_PYNVML", False)
    wrapper._lazy_call = torch_musa._lazy_call
    wrapper._lazy_init = lazy_init_module._lazy_init

    if os.environ.get("TORCH_MUSA_CUDA_COMPAT_REPORT_CUDA_AVAILABLE", "1") == "0":
        # Opt out of the MUSA availability report while keeping every other
        # CUDA name redirected, for code that detects the platform through
        # torch.cuda.is_available().
        original_is_available = getattr(original_cuda, "is_available", None)
        if original_is_available is not None:
            wrapper.is_available = original_is_available

    if not hasattr(torch.musa, "CUDAGraph"):
        torch.musa.CUDAGraph = torch.musa.MUSAGraph
    if not hasattr(torch.musa.graphs, "CUDAGraph"):
        torch.musa.graphs.CUDAGraph = torch.musa.MUSAGraph

    musa_memory = torch.musa.memory
    if not hasattr(musa_memory, "CUDAPluggableAllocator"):
        setattr(
            musa_memory, "CUDAPluggableAllocator", musa_memory.MUSAPluggableAllocator
        )
    # Without this override the facade falls back to the CUDA-named class in
    # the original torch.cuda.memory, which cannot load a MUSA allocator.
    setattr(wrapper, "CUDAPluggableAllocator", musa_memory.MUSAPluggableAllocator)

    musa_mccl = torch.musa.mccl
    if not hasattr(musa_mccl, "is_available"):
        musa_mccl.is_available = _make_nccl_is_available()
    if not hasattr(musa_mccl, "get_version"):
        musa_mccl.get_version = musa_mccl.version

    origin_graph_init = torch.musa.graph.__init__

    def wrapper_graph_init(self, *args, **kwargs):
        if "cuda_graph" in kwargs:
            kwargs["musa_graph"] = kwargs["cuda_graph"]
            kwargs.pop("cuda_graph")
        return origin_graph_init(self, *args, **kwargs)

    torch.musa.graph.__init__ = wrapper_graph_init

    torch.cuda = wrapper
    sys.modules["torch.cuda"] = wrapper


@patch_function
def _patch_c_apis() -> None:
    """Expose MUSA C bindings under the CUDA names probed by PyTorch tests."""
    # C-extension members are only visible at runtime.
    # pylint: disable=c-extension-no-member
    musac = torch_musa._MUSAC
    c = torch._C

    c._cuda_setStream = musac._musa_setStream
    c._cuda_setDevice = musac._musa_setDevice
    c._cuda_getDevice = musac._musa_getDevice
    c._cuda_getCurrentRawStream = musac._musa_getCurrentRawStream

    c._cuda_clearCublasWorkspaces = musac._musa_clearMublasWorkspaces
    c._cuda_resetCublasWorkspaceSize = lambda: None
    c._cuda_resetCublasLtWorkspaceSize = lambda: None

    _original_cublas_allow_tf32["get"] = c._get_cublas_allow_tf32
    _original_cublas_allow_tf32["set"] = c._set_cublas_allow_tf32
    c._get_cublas_allow_tf32 = musac._get_mublas_allow_tf32
    c._set_cublas_allow_tf32 = musac._set_mublas_allow_tf32
    c._host_emptyCache = musac._host_emptyCache

    # Inductor CUDA graph trees import/use these allocator symbols.
    c._cuda_CUDAAllocator_AllocatorState = musac._musa_MUSAAllocator_AllocatorState
    c._cuda_isHistoryEnabled = musac._musa_isHistoryEnabled
    c._cuda_memorySnapshot = musac._musa_memorySnapshot
    c._cuda_getAllocatorBackend = musac._musa_getAllocatorBackend
    c._cuda_getCheckpointState = musac._musa_getCheckpointState
    c._cuda_setCheckpointPoolState = musac._musa_setCheckpointPoolState
    c._cuda_checkPoolLiveAllocations = musac._musa_checkPoolLiveAllocations
    c._cuda_cudaCachingAllocator_raw_alloc = musac._musa_musaCachingAllocator_raw_alloc
    c._cuda_cudaCachingAllocator_raw_delete = (
        musac._musa_musaCachingAllocator_raw_delete
    )

    # CUDA-named memory-pool entry points. torch._C only has dummy classes for
    # these on a MUSA build; expose the real MUSA bindings under both the
    # ``torch._C`` and ``torch.cuda.memory`` names.
    for cuda_name, musa_name in (
        (
            "_cuda_beginAllocateCurrentThreadToPool",
            "_musa_beginAllocateCurrentThreadToPool",
        ),
        ("_cuda_beginAllocateToPool", "_musa_beginAllocateToPool"),
        ("_cuda_endAllocateToPool", "_musa_endAllocateToPool"),
        ("_cuda_releasePool", "_musa_releasePool"),
    ):
        musa_fn = getattr(musac, musa_name, None)
        if musa_fn is None:
            continue
        setattr(c, cuda_name, musa_fn)
        if not hasattr(torch.musa.memory, cuda_name):
            setattr(torch.musa.memory, cuda_name, musa_fn)

    # cuDNN-specific knobs; no MUSA equivalent.
    c._cuda_get_conv_benchmark_empty_cache = lambda: False
    c._cudnn_set_conv_benchmark_empty_cache = lambda enabled: None

    # torch.musa exposes only the setter, so track the state for the getter.
    allocator_state = {"enabled": True}
    _orig_alloc_enable = torch.musa.caching_allocator_enable

    @functools.wraps(_orig_alloc_enable)
    def caching_allocator_enable(value=True):
        allocator_state["enabled"] = bool(value)
        return _orig_alloc_enable(value)

    torch.musa.caching_allocator_enable = caching_allocator_enable
    c._cuda_cudaCachingAllocator_is_enabled = lambda: allocator_state["enabled"]


@patch_function
def _patch_distributed() -> None:
    import torch.distributed as dist

    original_init_process_group = dist.init_process_group

    @functools.wraps(original_init_process_group)
    def patched_init_process_group(*args, **kwargs):
        if args:
            args = (_translate_backend(args[0]),) + args[1:]
        elif "backend" in kwargs:
            kwargs["backend"] = _translate_backend(kwargs["backend"])

        if len(args) > 8:
            args = args[:8] + (_normalize_device_id(args[8]),) + args[9:]
        elif "device_id" in kwargs:
            kwargs["device_id"] = _normalize_device_id(kwargs["device_id"])
        return original_init_process_group(*args, **kwargs)

    original_new_group = dist.new_group

    @functools.wraps(original_new_group)
    def patched_new_group(*args, **kwargs):
        if len(args) > 2:
            args = args[:2] + (_translate_backend(args[2]),) + args[3:]
        elif "backend" in kwargs:
            kwargs["backend"] = _translate_backend(kwargs["backend"])

        if len(args) > 6:
            args = args[:6] + (_normalize_device_id(args[6]),) + args[7:]
        elif "device_id" in kwargs:
            kwargs["device_id"] = _normalize_device_id(kwargs["device_id"])
        return original_new_group(*args, **kwargs)

    dist.init_process_group = patched_init_process_group
    dist.new_group = patched_new_group
    dist.is_nccl_available = dist.is_mccl_available
    # dist.ProcessGroup._get_backend = _device_wrapper(dist.ProcessGroup._get_backend)

    dist.device_mesh.init_device_mesh = _device_wrapper(
        dist.device_mesh.init_device_mesh, 0, "device_type"
    )
    dist.device_mesh.DeviceMesh.__init__ = _device_wrapper(
        dist.device_mesh.DeviceMesh.__init__, 1, "device_type"
    )

    original_fsdp_init = dist.fsdp.FullyShardedDataParallel.__init__

    @functools.wraps(original_fsdp_init)
    def patched_fsdp_init(self, *args, **kwargs):
        if len(args) > 10:
            args = args[:10] + (_normalize_device_id(args[10]),) + args[11:]
        elif "device_id" in kwargs:
            kwargs["device_id"] = _normalize_device_id(kwargs["device_id"])
        return original_fsdp_init(self, *args, **kwargs)

    dist.fsdp.FullyShardedDataParallel.__init__ = patched_fsdp_init

    ddp_cls = torch.nn.parallel.DistributedDataParallel
    original_ddp_init = ddp_cls.__init__

    @functools.wraps(original_ddp_init)
    def patched_ddp_init(self, *args, **kwargs):
        if len(args) > 2:
            args = args[:2] + (_translate_device_seq(args[2]),) + args[3:]
        elif "device_ids" in kwargs:
            kwargs["device_ids"] = _translate_device_seq(kwargs["device_ids"])

        if len(args) > 3:
            args = args[:3] + (_translate_device_seq(args[3]),) + args[4:]
        elif "output_device" in kwargs:
            kwargs["output_device"] = _translate_device_seq(kwargs["output_device"])
        return original_ddp_init(self, *args, **kwargs)

    ddp_cls.__init__ = patched_ddp_init

    if not hasattr(dist, "ProcessGroupNCCL") and hasattr(dist, "ProcessGroupMCCL"):
        dist.ProcessGroupNCCL = dist.ProcessGroupMCCL
    distributed_c10d = getattr(dist, "distributed_c10d", None)
    if (
        distributed_c10d is not None
        and not hasattr(distributed_c10d, "ProcessGroupNCCL")
        and hasattr(distributed_c10d, "ProcessGroupMCCL")
    ):
        distributed_c10d.ProcessGroupNCCL = distributed_c10d.ProcessGroupMCCL


@patch_function
def _patch_profiler() -> None:
    from torch.profiler import ProfilerActivity, profile

    def _translate_activities(activities):
        if activities is None:
            return None
        return [
            (
                ProfilerActivity.PrivateUse1
                if activity == ProfilerActivity.CUDA
                else activity
            )
            for activity in activities
        ]

    original_init = profile.__init__

    @functools.wraps(original_init)
    def patched_init(self, *args, **kwargs):
        if args:
            args = list(args)
            args[0] = _translate_activities(args[0])
            args = tuple(args)
        if "activities" in kwargs:
            kwargs["activities"] = _translate_activities(kwargs["activities"])
        return original_init(self, *args, **kwargs)

    profile.__init__ = patched_init


_original_cublas_allow_tf32 = {}


class _CudaMatmulProxy:
    """Route ``allow_tf32`` to MUSA and keep the rest of cuBLASModule intact.

    Inductor reads ``fp32_precision`` and the reduced-precision reduction flags
    from this object, so replacing it wholesale breaks compilation. The
    original getters/setters are still invoked to preserve the legacy-vs-new
    API mixing checks.
    """

    def __init__(self, original, musa_module) -> None:
        object.__setattr__(self, "_original", original)
        object.__setattr__(self, "_musa_module", musa_module)

    def __getattr__(self, name: str) -> Any:
        if name == "allow_tf32":
            _original_cublas_allow_tf32["get"]()
            return self._musa_module.allow_tf32
        return getattr(self._original, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "allow_tf32":
            _original_cublas_allow_tf32["set"](value)
            self._musa_module.allow_tf32 = value
        elif name == "fp32_precision":
            setattr(self._original, name, value)
            self._musa_module.allow_tf32 = str(value).lower() == "tf32"
        else:
            setattr(self._original, name, value)


@patch_function
def _patch_backends() -> None:
    torch.backends.cuda.is_built = lambda: True
    torch.backends.cuda.matmul = _CudaMatmulProxy(
        torch.backends.cuda.matmul, torch.backends.musa.matmul
    )
    torch.backends.cudnn.is_available = lambda: True

    _orig_set_precision = torch.set_float32_matmul_precision

    @functools.wraps(_orig_set_precision)
    def set_float32_matmul_precision(precision):
        _orig_set_precision(precision)
        torch.backends.musa.matmul.allow_tf32 = precision != "highest"

    torch.set_float32_matmul_precision = set_float32_matmul_precision


@patch_function
def _patch_cpp_extension() -> None:
    from torch.utils import cpp_extension

    from torch_musa.utils import musa_extension

    cpp_extension.CUDAExtension = musa_extension.MUSAExtension
    cpp_extension.BuildExtension = musa_extension.BuildExtension
    cpp_extension.CUDA_HOME = musa_extension.MUSA_HOME

    original_include_paths = cpp_extension.include_paths
    original_library_paths = cpp_extension.library_paths

    # pylint: disable-next=keyword-arg-before-vararg
    def include_paths(device_type="cpu", *args, **kwargs):
        if kwargs.pop("cuda", False):
            device_type = "cuda"
        if device_type == "cuda":
            return musa_extension.include_paths(musa=True)
        return original_include_paths(device_type, *args, **kwargs)

    # pylint: disable-next=keyword-arg-before-vararg
    def library_paths(device_type="cpu", *args, **kwargs):
        if kwargs.pop("cuda", False):
            device_type = "cuda"
        if device_type == "cuda":
            return musa_extension.library_paths(musa=True)
        return original_library_paths(device_type, *args, **kwargs)

    cpp_extension.include_paths = include_paths
    cpp_extension.library_paths = library_paths


@patch_function
def _patch_stream_aliases() -> None:
    from torch_musa.core.stream import Event, Stream

    # CUDA code passes c10::DeviceType::CUDA (1) for stream creation.
    musa_device_type = []

    original_stream_new = Stream.__new__

    @functools.wraps(original_stream_new)
    def stream_new(cls, *args, **kwargs):
        if kwargs.get("device_type") == 1:
            if not musa_device_type:
                musa_device_type.append(torch.musa.Stream().device_type)
            kwargs["device_type"] = musa_device_type[0]
        return original_stream_new(cls, *args, **kwargs)

    if not hasattr(Stream, "_cuda_compat_stream_new"):
        Stream._cuda_compat_stream_new = True
        Stream.__new__ = staticmethod(stream_new)

    def _cuda_stream(self):
        index = self.device_index
        if index < 0 or index >= torch.musa.device_count():
            raise RuntimeError(
                f"Device index value {index} is out of range; "
                f"device count is {torch.musa.device_count()}"
            )
        return self.musa_stream

    if not hasattr(Stream, "cuda_stream"):
        Stream.cuda_stream = property(_cuda_stream)
    if not hasattr(Stream, "__cuda_stream__"):
        Stream.__cuda_stream__ = lambda self: (0, self.cuda_stream)
    if not hasattr(Event, "cuda_event"):
        Event.cuda_event = property(lambda self: self.musa_event)
    Event.event_id = property(lambda self: self.musa_event)

    original_stream_repr = Stream.__repr__
    original_event_repr = Event.__repr__

    Stream.__repr__ = lambda self: original_stream_repr(self).replace(
        "torch_musa.", "torch.cuda."
    )
    Event.__repr__ = lambda self: original_event_repr(self).replace(
        "torch_musa.", "torch.cuda."
    )


_CTYPES_SYMBOL_PREFIXES = (
    ("cuda", "musa"),
    ("nccl", "mccl"),
    ("cublas", "mublas"),
    ("curand", "murand"),
)


def _translate_c_symbol(name: str) -> str:
    for cuda_prefix, musa_prefix in _CTYPES_SYMBOL_PREFIXES:
        if name.startswith(cuda_prefix):
            return musa_prefix + name[len(cuda_prefix) :]
    return name


class _CDLLProxy:
    def __init__(self, library) -> None:
        self._library = library

    def __getattr__(self, name: str) -> Any:
        try:
            return getattr(self._library, name)
        except AttributeError:
            translated = _translate_c_symbol(name)
            if translated != name:
                return getattr(self._library, translated)
            raise

    def __getitem__(self, name: str) -> Any:
        try:
            return self._library[name]
        except KeyError:
            translated = _translate_c_symbol(name)
            if translated != name:
                return self._library[translated]
            raise

    def __enter__(self) -> "_CDLLProxy":
        return self

    def __exit__(self, *exc_info) -> bool:
        exit_method = getattr(self._library, "__exit__", None)
        if exit_method is not None:
            exit_method(*exc_info)
        return False


@patch_function
def _patch_ctypes() -> None:
    import ctypes

    original_cdll = ctypes.CDLL

    def CDLL(name, *args, **kwargs):  # pylint: disable=invalid-name
        library = original_cdll(name, *args, **kwargs)
        if any(token in str(name) for token in ("musart", "mccl", "mublas", "murand")):
            return _CDLLProxy(library)
        return library

    ctypes.CDLL = CDLL


_CUDA_DISPATCH_KEYS = {
    "CUDA": "PrivateUse1",
    "AutogradCUDA": "AutogradPrivateUse1",
    "AutocastCUDA": "AutocastPrivateUse1",
    "SparseCUDA": "SparsePrivateUse1",
    "SparseCsrCUDA": "SparseCsrPrivateUse1",
    "QuantizedCUDA": "QuantizedPrivateUse1",
    "NestedTensorCUDA": "NestedTensorPrivateUse1",
}


def _translate_dispatch_key(dispatch_key):
    if dispatch_key in _CUDA_DISPATCH_KEYS:
        return _CUDA_DISPATCH_KEYS[dispatch_key]
    return dispatch_key


def _dispatch_key_wrapper(
    func: Callable,
    positional: Optional[int] = None,
    dispatch_key: str = "dispatch_key",
) -> Callable:

    @functools.wraps(func)
    def wrapped(*args, **kwargs):
        if positional is not None and len(args) > positional:
            args_list = list(args)
            args_list[positional] = _translate_dispatch_key(args_list[positional])
            args = tuple(args_list)
        elif dispatch_key in kwargs:
            kwargs[dispatch_key] = _translate_dispatch_key(kwargs[dispatch_key])
        return func(*args, **kwargs)

    return wrapped


@patch_function
def _patch_library_dispatch() -> None:
    torch.library.Library.__init__ = _dispatch_key_wrapper(
        torch.library.Library.__init__, 3
    )
    torch.library.Library.impl = _dispatch_key_wrapper(torch.library.Library.impl, 3)
    torch.library.Library.fallback = _dispatch_key_wrapper(
        torch.library.Library.fallback, 2
    )


def _translate_map_location(map_location: Any) -> Any:
    if isinstance(map_location, dict):
        # Keys are source locations stored in the checkpoint ("cuda:0" for
        # CUDA-authored files, "musa:0" for MUSA-native ones), so keep both.
        translated = {}
        for key, value in map_location.items():
            target = _translate_map_location(value)
            if isinstance(target, torch.device):
                # torch.load only normalizes a top-level device; dict values
                # reach the deserializers unchanged and must be strings.
                target = str(target)
            translated[key] = target
            translated_key = _translate_device(key)
            if translated_key != key:
                translated.setdefault(translated_key, target)
        return translated
    if isinstance(map_location, str) and map_location.startswith("cuda"):
        # Validate through torch.device so malformed names ("cuda0") raise the
        # CUDA-style "Invalid device string" error before torch_musa's
        # deserializer hook reports a misleading message. Keep the string form
        # because torch_musa's deserializers require string locations.
        return str(torch.device(map_location))
    return _translate_device(map_location)


@patch_function
def _patch_misc():
    torch.set_default_device = _device_wrapper(torch.set_default_device, 0)
    torch.UntypedStorage.__new__ = _device_wrapper(torch.UntypedStorage.__new__)

    original_load = torch.load

    @functools.wraps(original_load)
    def patched_load(*args, **kwargs):
        if "map_location" in kwargs:
            kwargs["map_location"] = _translate_map_location(kwargs["map_location"])
        elif len(args) > 1:
            args = (args[0], _translate_map_location(args[1])) + args[2:]
        return original_load(*args, **kwargs)

    torch.load = patched_load


def _rewrite_jit_device_constants(block) -> None:
    """Translate CUDA device constants in a TorchScript graph block."""
    for node in block.nodes():
        is_device_constant = False
        if node.kind() == "prim::Constant" and node.hasAttribute("value"):
            try:
                is_device_constant = str(node.output().type()) == "Device"
            except Exception:  # pylint: disable=broad-exception-caught
                # Unsupported JIT node shapes are left untouched.
                is_device_constant = False
        if is_device_constant and node.kindOf("value") == "s":
            device = node.s("value")
            translated = _translate_device(device)
            if translated != device:
                node.s_("value", translated)

        for nested_block in node.blocks():
            _rewrite_jit_device_constants(nested_block)


def _rewrite_scripted_device_constants(scripted):
    """Apply :func:`_rewrite_jit_device_constants` to a scripted object."""
    graph = getattr(scripted, "graph", None)
    if graph is not None:
        _rewrite_jit_device_constants(graph)

    modules = getattr(scripted, "modules", None)
    if modules is not None:
        for module in modules():
            script_module = getattr(module, "_c", None)
            if script_module is None:
                continue
            for method_name in script_module._method_names():
                method = script_module._get_method(method_name)
                _rewrite_jit_device_constants(method.graph)
    return scripted


@patch_function
def _patch_jit_script() -> None:
    """Rewrite CUDA device constants right after ``torch.jit.script``."""
    original_script = torch.jit.script
    if getattr(original_script, "_torch_musa_cuda_compat", False):
        return

    @functools.wraps(original_script)
    def script(*args, **kwargs):
        return _rewrite_scripted_device_constants(original_script(*args, **kwargs))

    script._torch_musa_cuda_compat = True
    torch.jit.script = script


@patch_function
def _patch_flex_attention() -> None:
    """Let FlexAttention validate MUSA tensors produced by CUDA-authored code."""
    try:
        from torch.nn.attention import flex_attention
    except ImportError:
        return

    original_validate_device = getattr(flex_attention, "_validate_device", None)
    if original_validate_device is None or getattr(
        original_validate_device, "_torch_musa_cuda_compat", False
    ):
        return

    @functools.wraps(original_validate_device)
    def _validate_device(query, key, value):
        if query.device.type == "musa":
            return None
        return original_validate_device(query, key, value)

    _validate_device._torch_musa_cuda_compat = True
    flex_attention._validate_device = _validate_device


@patch_function
def _patch_triton_extra() -> None:
    """Expose the MUSA Triton extensions under the CUDA name."""
    try:
        import triton.language as tl
    except ImportError:
        return

    extra = getattr(tl, "extra", None)
    musa_extra = getattr(extra, "musa", None)
    if extra is None or musa_extra is None:
        return

    if not hasattr(extra, "cuda"):
        extra.cuda = musa_extra
    cuda_extra = extra.cuda

    def gdc_wait():
        raise NotImplementedError("tl.extra.cuda.gdc_wait is not supported on MUSA")

    def gdc_launch_dependents():
        raise NotImplementedError(
            "tl.extra.cuda.gdc_launch_dependents is not supported on MUSA"
        )

    for name, stub in (
        ("gdc_wait", gdc_wait),
        ("gdc_launch_dependents", gdc_launch_dependents),
    ):
        if not hasattr(cuda_extra, name):
            setattr(cuda_extra, name, stub)


@patch_function
def _patch_inductor_autotune_env() -> None:
    """Point Inductor's autotune subprocess at the MUSA visibility variable."""
    try:
        from torch._inductor import autotune_process
    except ImportError:
        return

    if hasattr(autotune_process, "CUDA_VISIBLE_DEVICES"):
        autotune_process.CUDA_VISIBLE_DEVICES = "MUSA_VISIBLE_DEVICES"


_APPLIED = False


def patch_all():
    global _APPLIED

    if not _APPLIED:
        for patch_fn in _patch_registry:
            patch_fn()
        _APPLIED = True
