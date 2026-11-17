"""Imports the torch musa adaption facilities."""

# pylint: disable=wrong-import-position, W0404, C0103, C2801, W0602

import json
import os
import sys
import types
from typing import Set, Type

try:
    from .version import __version__
except ImportError:
    pass


def _autoload():
    pass


import torch
from torch._functorch._aot_autograd.utils import register_graphsafe_rng_device_type

# torch_musa._MUSAC's PyInit imports this package and looks up
# `_tensor_classes` (see PyBindTensorTypes in csrc/core/PythonTensor.cpp), so it
# must exist before the extension is imported. The extension populates the set
# with the legacy tensor types; `_full` must not rebind it.
_tensor_classes: Set[Type] = set()

torch.utils.rename_privateuse1_backend("musa")
register_graphsafe_rng_device_type(torch._C._get_privateuse1_backend_name())

setattr(
    torch._C._profiler.ProfilerActivity,
    "MUSA",
    torch._C._profiler.ProfilerActivity.PrivateUse1,
)

# CUDA keeps `import torch` working on machines without an NVIDIA driver:
# `torch.cuda` still exists, `is_available()` returns False, and using CUDA
# raises a clear error. Mirror that for MUSA when the driver library cannot be
# loaded. torch_musa._MUSAC has a load-time DT_NEEDED chain that ends at
# libmusa.so.1 (libmublas depends on it), so no Python-level shim can make the
# extension importable in that case.
_MUSA_EXT_AVAILABLE = False
try:
    import torch_musa._MUSAC  # noqa: F401

    _MUSA_EXT_AVAILABLE = True
except ImportError as err:
    if "libmusa.so" not in str(err):
        raise ImportError(
            "Please try running Python from a different directory!"
        ) from err


def __getattr__(name):
    """Forward lookups to the regular initialization module.

    ``_full`` registers ``torch.musa`` as this package while it is still being
    imported, so submodules such as ``torch_musa._dynamo`` can reach names
    like ``torch.musa.device_count`` through this hook before the final
    ``globals().update`` below.
    """
    impl = sys.modules.get(f"{__name__}._full")
    if impl is not None:
        try:
            return getattr(impl, name)
        except AttributeError:
            pass
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if _MUSA_EXT_AVAILABLE:
    from . import _full as _impl

    globals().update(
        {
            name: value
            for name, value in vars(_impl).items()
            if not name.startswith("__")
        }
    )
else:
    _initialized = False
    _NO_DRIVER_MSG = (
        "Found no driver on your system. Please check that you have a "
        "Mthreads GPU and installed a driver"
    )

    def is_available() -> bool:
        return False

    def device_count() -> int:
        return 0

    def is_initialized() -> bool:
        return False

    def is_bf16_supported(*_args, **_kwargs) -> bool:
        return False

    def is_tf32_supported(*_args, **_kwargs) -> bool:
        return False

    def _lazy_init(*args, **kwargs):
        raise RuntimeError(_NO_DRIVER_MSG)

    # Anything that must touch a device raises, mirroring torch.cuda on a
    # driverless machine (`AttributeError` would be misleading here).
    current_device = set_device = synchronize = _lazy_init
    get_device_name = get_device_capability = get_device_properties = _lazy_init
    can_device_access_peer = current_stream = default_stream = set_stream = _lazy_init

    # torch.version.cuda still reports the build-time CUDA version on a
    # driverless machine; keep the same behaviour for MUSA. Build helpers read
    # this (see torch_musa/utils/musa_extension.py).
    try:
        with open(
            os.path.join(os.path.dirname(__file__), "share", "musa_versions.json"),
            encoding="utf-8",
        ) as version_file:
            _real_version = int(json.load(version_file)["REAL_MUSA_VERSION"])
        _major, _minor, _patch = (
            _real_version // 1000,
            (_real_version % 1000) // 10,
            _real_version % 10,
        )
        torch.version.musa = str(_major * 10000 + _minor * 100 + _patch)
    except (OSError, KeyError, TypeError, ValueError):
        pass

    torch._register_device_module("musa", sys.modules[__name__])

    # Parts of torch_musa.core (e.g. core/storage.py) import torch_musa._MUSAC
    # at module level, and core/device.py reads a few attributes from it. A
    # module proxy keeps those imports working without the driver; anything that
    # really needs the extension is treated as missing.
    _MUSAC = types.ModuleType("torch_musa._MUSAC")

    def _musac_missing(name):
        raise AttributeError(name)

    _MUSAC.__getattr__ = _musac_missing

    class _MusaDeviceProperties:
        """Placeholder for core/device.py's module-level annotation."""

    def _musa_unavailable(*args, **kwargs):
        raise RuntimeError(_NO_DRIVER_MSG)

    _MUSAC._MusaDeviceProperties = _MusaDeviceProperties
    _MUSAC._musa_exchangeDevice = _musa_unavailable
    _MUSAC._musa_maybeExchangeDevice = _musa_unavailable
    sys.modules["torch_musa._MUSAC"] = _MUSAC

    # The MUSA-patched torch tree references torch_musa's fused intrinsic
    # modules (ConvSiLU2d, ConvAddSiLU2d, ...) from
    # torch/ao/quantization/fx/_lower_to_native_backend.py. Registering them is
    # pure Python and must happen even without a driver, otherwise importing
    # torch.ao.quantization.fx (and therefore torchada / inductor) fails.
    from .core.ao.register_helper import _register_ao_intrinsic_modules

    _register_ao_intrinsic_modules()

# Green-context bindings load the driver only when used, so expose the API in
# both the regular and driverless initialization paths.
from .core import green_contexts
from .core.green_contexts import GreenContext

sys.modules[f"{__name__}.green_contexts"] = green_contexts
sys.modules["torch.musa.green_contexts"] = green_contexts

# MTTX calls degrade to no-ops when torch_musa was built against an older MUSA
# runtime, and the module falls back to a stub when no driver is present, so
# expose it in both initialization paths. This mirrors `torch.cuda.nvtx` and
# lets torch.musa-facing code (Dynamo trace rules, Inductor wrappers) reference
# `torch.musa.mttx` unconditionally.
from . import mttx

sys.modules[f"{__name__}.mttx"] = mttx
sys.modules["torch.musa.mttx"] = mttx
setattr(torch.musa, "mttx", mttx)
