"""This file is about random number generator."""

# pylint: disable=C0103, W0621, C0301, W9015, W9016, W9017, W9018
import contextlib
import os
import warnings
from typing import Iterable, Generator
import torch
from torch import Tensor
from torch.random import _fork_rng_warned_already
import torch_musa
from .device import current_device, device_count
from ._lazy_init import _lazy_init, _lazy_call, is_initialized

__all__ = [
    "get_rng_state",
    "get_rng_state_all",
    "set_rng_state",
    "set_rng_state_all",
    "_get_generator",
    "manual_seed",
    "manual_seed_all",
    "seed",
    "seed_all",
    "initial_seed",
    "fork_rng",
    "NV_GPU_REGISTRY",
    "align_rng_to_nv_gpu",
]


# ---------------------------------------------------------------------------
# RNG grid sizing alignment with NVIDIA GPUs
# ---------------------------------------------------------------------------

# NV GPU spec table: {name: (multiProcessorCount, maxThreadsPerMultiProcessor)}
NV_GPU_REGISTRY = {
    "V100": (80, 2048),
    "A100": (108, 2048),
    "A800": (108, 2048),
    "H100_PCIE": (114, 2048),
    "H100": (132, 2048),
    "H200": (132, 2048),
    "H800": (132, 2048),
    "B200": (192, 2048),
}


def align_rng_to_nv_gpu(gpu_name=None):
    """Align RNG grid sizing to a target NVIDIA GPU.

    Sets TORCH_ARCH_MP_COUNT and TORCH_ARCH_MAXTHREADS_PER_MP environment variables
    so the C++ RNG grid config reads the correct values.

    Priority:
        TORCH_ARCH_MP_COUNT/TORCH_ARCH_MAXTHREADS_PER_MP (explicit) >
        gpu_name argument >
        TORCH_RNG_ALIGN env var >
        device real values (no action)

    Args:
        gpu_name: NVIDIA GPU name (e.g. "H200", "A100"). If None,
                  reads from TORCH_RNG_ALIGN env var.

    Raises:
        ValueError: If gpu_name is not found in NV_GPU_REGISTRY.
    """
    if os.environ.get("TORCH_ARCH_MP_COUNT") and os.environ.get(
        "TORCH_ARCH_MAXTHREADS_PER_MP"
    ):
        return

    if gpu_name is None:
        gpu_name = os.environ.get("TORCH_RNG_ALIGN")

    if gpu_name is None:
        return

    name = gpu_name.upper().replace("-", "_")
    if name not in NV_GPU_REGISTRY:
        raise ValueError(
            f"Unknown NV GPU '{gpu_name}'. "
            f"Available: {', '.join(sorted(NV_GPU_REGISTRY.keys()))}"
        )

    mp_count, max_threads = NV_GPU_REGISTRY[name]
    os.environ["TORCH_ARCH_MP_COUNT"] = str(mp_count)
    os.environ["TORCH_ARCH_MAXTHREADS_PER_MP"] = str(max_threads)


def _get_generator(device: torch.device) -> torch._C.Generator:
    """Return the default MUSA generator for the selected device."""
    idx = device.index
    if idx is None:
        idx = current_device()
    return torch_musa.default_generators[idx]


def get_rng_state(device: int | str | torch.device = "musa") -> Tensor:
    r"""Return the random number generator state of the specified GPU as a ByteTensor.

    Args:
        device (torch.device or int, optional): The device to return the RNG state of.
            Default: ``'musa'`` (i.e., ``torch.device('musa')``, the current MUSA device).

    .. warning::
        This function eagerly initializes MUSA.
    """
    _lazy_init()
    if isinstance(device, str):
        device = torch.device(device)
    elif isinstance(device, int):
        device = torch.device("musa", device)
    idx = device.index
    if idx is None:
        idx = current_device()
    default_generator = torch_musa.default_generators[idx]
    return default_generator.get_state()


def get_rng_state_all() -> list[Tensor]:
    r"""Return a list of ByteTensor representing the random number states of all devices."""
    results = [get_rng_state(i) for i in range(device_count())]
    return results


def set_rng_state(new_state: Tensor, device: int | str | torch.device = "musa") -> None:
    r"""Set the random number generator state of the specified GPU.

    Args:
        new_state (torch.ByteTensor): The desired state
        device (torch.device or int, optional): The device to set the RNG state.
            Default: ``'musa'`` (i.e., ``torch.device('musa')``, the current MUSA device).
    """
    if not is_initialized():
        with torch._C._DisableFuncTorch():
            # Clone the state because the callback will be triggered
            # later when MUSA is lazy initialized.
            new_state = new_state.clone(memory_format=torch.contiguous_format)
    if isinstance(device, str):
        device = torch.device(device)
    elif isinstance(device, int):
        device = torch.device("musa", device)

    def cb():
        idx = device.index
        if idx is None:
            idx = current_device()
        default_generator = torch_musa.default_generators[idx]
        default_generator.set_state(new_state)

    _lazy_call(cb)


def set_rng_state_all(new_states: Iterable[Tensor]) -> None:
    r"""Set the random number generator state of all devices.

    Args:
        new_states (Iterable of torch.ByteTensor): The desired state for each device.
    """
    for i, state in enumerate(new_states):
        set_rng_state(state, i)


def manual_seed(seed: int) -> None:
    r"""Set the seed for generating random numbers for the current GPU.

    It's safe to call this function if MUSA is not available; in that
    case, it is silently ignored.

    Args:
        seed (int): The desired seed.

    .. warning::
        If you are working with a multi-GPU model, this function is insufficient
        to get determinism.  To seed all GPUs, use :func:`manual_seed_all`.
    """
    seed = int(seed)

    def cb():
        idx = current_device()
        default_generator = torch_musa.default_generators[idx]
        default_generator.manual_seed(seed)

    _lazy_call(cb, seed=True)


def manual_seed_all(seed: int) -> None:
    r"""Set the seed for generating random numbers on all GPUs.

    It's safe to call this function if MUSA is not available; in that
    case, it is silently ignored.

    Args:
        seed (int): The desired seed.
    """
    seed = int(seed)

    def cb():
        for i in range(device_count()):
            default_generator = torch_musa.default_generators[i]
            default_generator.manual_seed(seed)

    _lazy_call(cb, seed_all=True)


def seed() -> None:
    r"""Set the seed for generating random numbers to a random number for the current GPU.

    It's safe to call this function if MUSA is not available; in that
    case, it is silently ignored.

    .. warning::
        If you are working with a multi-GPU model, this function will only initialize
        the seed on one GPU.  To initialize all GPUs, use :func:`seed_all`.
    """

    def cb():
        idx = current_device()
        default_generator = torch_musa.default_generators[idx]
        default_generator.seed()

    _lazy_call(cb)


def seed_all() -> None:
    r"""Set the seed for generating random numbers to a random number on all GPUs.

    It's safe to call this function if MUSA is not available; in that
    case, it is silently ignored.
    """

    def cb():
        random_seed = 0
        seeded = False
        for i in range(device_count()):
            default_generator = torch_musa.default_generators[i]
            if not seeded:
                default_generator.seed()
                random_seed = default_generator.initial_seed()
                seeded = True
            else:
                default_generator.manual_seed(random_seed)

    _lazy_call(cb)


def initial_seed() -> int:
    r"""Return the current random seed of the current GPU.

    .. warning::
        This function eagerly initializes MUSA.
    """
    _lazy_init()
    idx = current_device()
    default_generator = torch_musa.default_generators[idx]
    return default_generator.initial_seed()


@contextlib.contextmanager
def fork_rng(
    devices=None,
    enabled=True,
    _caller="fork_rng",
    _devices_kw="devices",
    device_type="musa",
) -> Generator:
    """
    Forks the RNG, so that when you return, the RNG is reset
    to the state that it was previously in.

    Args:
        devices (iterable of Device IDs): devices for which to fork
            the RNG. CPU RNG state is always forked. By default, :meth:`fork_rng` operates
            on all devices, but will emit a warning if your machine has a lot
            of devices, since this function will run very slowly in that case.
            If you explicitly specify devices, this warning will be suppressed
        enabled (bool): if ``False``, the RNG is not forked.  This is a convenience
            argument for easily disabling the context manager without having
            to delete it and unindent your Python code under it.
        device_type (str): device type str, default is `musa`. As for custom device,
            see details in [Note: support the custom device with privateuse1]
    """

    if device_type == "meta":
        yield
        return

    device_type = torch.device(device_type).type
    device_mod = getattr(torch, device_type, None)
    if device_mod is None:
        raise RuntimeError(
            f"torch has no module of `{device_type}`, you should register "
            + "a module by `torch._register_device_module`."
        )
    global _fork_rng_warned_already

    # Internal arguments:
    #   _caller: the function which called fork_rng, which the user used
    #   _devices_kw: the devices keyword of _caller

    if not enabled:
        yield
        return

    if devices is None:
        num_devices = device_mod.device_count()
        if num_devices > 1 and not _fork_rng_warned_already:
            message = (
                f"{device_type.upper()} reports that you have {num_devices} available devices, and "
                f"you have used {_caller} without explicitly specifying which devices are being used. "
                f"For safety, we initialize *every* {device_type.upper()} device by default, which can "
                f"be quite slow if you have a lot of {device_type.upper()}s. If you know that you are only"
                f" making use of a few {device_type.upper()} devices, set the environment variable "
                f"{device_type.upper()}_VISIBLE_DEVICES or the '{_devices_kw}' keyword argument of {_caller} "
                "with the set of devices you are actually using. For example, if you are using CPU only, "
                "set device.upper()_VISIBLE_DEVICES= or devices=[]; if you are using device 0 only, "
                f"set {device_type.upper()}_VISIBLE_DEVICES=0 or devices=[0].  To initialize all devices "
                f"and suppress this warning, set the '{_devices_kw}' keyword argument to "
                f"`range(torch.{device_type}.device_count())`."
            )
            warnings.warn(message, stacklevel=2)
            _fork_rng_warned_already = True
        devices = list(range(num_devices))
    else:
        # Protect against user passing us a generator; we need to traverse this
        # multiple times but a generator will be exhausted upon first traversal
        devices = list(devices)

    cpu_rng_state = torch.get_rng_state()
    device_rng_states = [device_mod.get_rng_state(device) for device in devices]

    try:
        yield
    finally:
        torch.set_rng_state(cpu_rng_state)
        for device, device_rng_state in zip(devices, device_rng_states):
            device_mod.set_rng_state(device_rng_state, device)
