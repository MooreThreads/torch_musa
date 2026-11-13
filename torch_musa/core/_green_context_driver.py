"""Minimal, lazily loaded MUSA driver bindings for green contexts."""

# TODO: Replace _green_context_driver with cuda-python-musa when it is release:
# https://github.com/MooreThreads/cuda-python-musa

import ctypes as ct
import functools


class _SMResource(ct.Structure):
    _fields_ = [
        ("smCount", ct.c_uint),
        ("minSmPartitionSize", ct.c_uint),
        ("smCoscheduledAlignment", ct.c_uint),
        ("flags", ct.c_uint),
    ]


class _WorkqueueConfig(ct.Structure):
    _fields_ = [
        ("device", ct.c_int),
        ("wqConcurrencyLimit", ct.c_uint),
        ("sharingScope", ct.c_int),
    ]


class _ResourceData(ct.Union):
    _fields_ = [
        ("sm", _SMResource),
        ("wqConfig", _WorkqueueConfig),
        ("_oversize", ct.c_ubyte * 40),
    ]


class _DevResource(ct.Structure):
    # MUdevResource ABI v1 from musa.h; preserve the opaque driver metadata.
    _anonymous_ = ("_data",)
    _fields_ = [
        ("type", ct.c_int),
        ("_internal_padding", ct.c_ubyte * 92),
        ("_data", _ResourceData),
        ("nextResource", ct.c_void_p),
    ]


class _SMGroupParams(ct.Structure):
    _fields_ = [
        ("smCount", ct.c_uint),
        ("coscheduledSmCount", ct.c_uint),
        ("preferredCoscheduledSmCount", ct.c_uint),
        ("flags", ct.c_uint),
        ("reserved", ct.c_uint * 12),
    ]


_SM_RESOURCE = 1
_WORKQUEUE_RESOURCE = 1000
_DEFAULT_STREAM = 1
_NON_BLOCKING = 1
_BACKFILL = 1

_P = ct.c_void_p
_R = ct.POINTER(_DevResource)
_U = ct.c_uint
_I = ct.c_int
_SIGNATURES = {
    "muInit": [_U],
    "muDriverGetVersion": [ct.POINTER(_I)],
    "muDeviceGet": [ct.POINTER(_I), _I],
    "muDeviceGetDevResource": [_I, _R, _I],
    "muDevSmResourceSplitByCount": [_R, ct.POINTER(_U), _R, _R, _U, _U],
    # TODO: use the public declaration once musa.h exposes this runtime API.
    "muDevSmResourceSplit": [_R, _U, _R, _R, _U, ct.POINTER(_SMGroupParams)],
    "muDevResourceGenerateDesc": [ct.POINTER(_P), _R, _U],
    "muGreenCtxCreate": [ct.POINTER(_P), _P, _I, _U],
    "muGreenCtxDestroy": [_P],
    "muCtxFromGreenCtx": [ct.POINTER(_P), _P],
    "muGreenCtxGetDevResource": [_P, _R, _I],
    "muGreenCtxStreamCreate": [ct.POINTER(_P), _P, _U, _I],
    "muStreamDestroy_v2": [_P],
    "muCtxGetCurrent": [ct.POINTER(_P)],
    "muCtxSetCurrent": [_P],
    "muCtxPushCurrent_v2": [_P],
    "muCtxPopCurrent_v2": [ct.POINTER(_P)],
    "muGetErrorString": [_I, ct.POINTER(ct.c_char_p)],
}


@functools.cache
def _get_musa_library():
    driver = ct.CDLL("libmusa.so.1")
    for name, args in _SIGNATURES.items():
        function = getattr(driver, name, None)
        if function is not None:
            function.argtypes = args
            function.restype = ct.c_int
    return driver


def _check_musa(name, *args):
    driver = _get_musa_library()
    function = getattr(driver, name, None)
    if function is None:
        raise RuntimeError(f"MUSA driver does not provide {name}")
    error = function(*args)
    if error:
        message = ct.c_char_p()
        driver.muGetErrorString(error, ct.byref(message))
        detail = (message.value or b"unknown error").decode()
        raise RuntimeError(f"{name} failed: {detail} (MUSA error {error})")


@functools.cache
def _get_driver_version():
    version = ct.c_int()
    _check_musa("muDriverGetVersion", ct.byref(version))
    return version.value
