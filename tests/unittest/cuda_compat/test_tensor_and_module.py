"""Tensor factories, movement, storages and nn.Module on MUSA."""

# pylint: disable=invalid-name

import functools
import os

import pytest
import torch

from conftest import requires_musa

pytestmark = requires_musa


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------
def test_tensor_constructors_place_values_on_musa():
    """tensor/as_tensor/asarray place their values on MUSA."""
    tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device="cuda")
    assert tensor.device.type == "musa"
    assert tensor.tolist() == [[1.0, 2.0], [3.0, 4.0]]

    converted = torch.as_tensor([1, 2, 3], device="cuda")
    assert converted.device.type == "musa"
    assert converted.tolist() == [1, 2, 3]

    array = torch.asarray([4, 5], device="cuda")
    assert array.device.type == "musa"
    assert array.tolist() == [4, 5]


def test_vector_factories_translate_device():
    """Vector factories translate device='cuda' to MUSA."""
    cases = {
        "empty": lambda: torch.empty(4, device="cuda"),
        "zeros": lambda: torch.zeros(4, device="cuda"),
        "ones": lambda: torch.ones(4, device="cuda"),
        "full": lambda: torch.full((4,), 3.0, device="cuda"),
        "rand": lambda: torch.rand(4, device="cuda"),
        "randn": lambda: torch.randn(4, device="cuda"),
        "randint": lambda: torch.randint(0, 10, (4,), device="cuda"),
        "arange": lambda: torch.arange(4, device="cuda"),
        "linspace": lambda: torch.linspace(0.0, 1.0, 4, device="cuda"),
        "eye": lambda: torch.eye(3, device="cuda"),
        "empty_strided": lambda: torch.empty_strided((2, 2), (2, 1), device="cuda"),
    }
    for name, factory in cases.items():
        tensor = factory()
        assert tensor.device.type == "musa", name


def test_factory_values_are_computed_on_device():
    """Factory results are computed correctly on MUSA."""
    assert torch.arange(4, device="cuda").tolist() == [0, 1, 2, 3]
    assert torch.full((3,), 2.5, device="cuda").tolist() == [2.5, 2.5, 2.5]
    assert torch.eye(2, device="cuda").tolist() == [[1.0, 0.0], [0.0, 1.0]]


def test_normal_and_sparse_factories_accept_cuda():
    """normal and sparse constructors accept cuda and stay on MUSA."""
    normal = torch.normal(
        mean=torch.zeros(4, device="cuda"),
        std=torch.ones(4, device="cuda"),
    )
    assert normal.device.type == "musa"

    sparse = torch.sparse_coo_tensor(
        torch.tensor([[0], [1]]),
        torch.tensor([1.0]),
        (2, 2),
        device="cuda",
    )
    assert sparse.device.type == "musa"
    assert sparse.to_dense().sum().item() == 1.0


def test_from_file_accepts_cuda(tmp_path):
    """from_file reads on the host and returns a MUSA tensor."""
    path = os.path.join(tmp_path, "values.bin")
    with open(path, "wb") as handle:
        handle.write(torch.arange(4, dtype=torch.float32).numpy().tobytes())

    tensor = torch.from_file(
        path, shared=False, size=4, dtype=torch.float32, device="cuda"
    )
    assert tensor.device.type == "musa"
    assert tensor.tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    "factory",
    [
        torch.zeros_like,
        torch.ones_like,
        torch.empty_like,
        functools.partial(torch.full_like, fill_value=2.0),
        torch.rand_like,
        torch.randn_like,
        functools.partial(torch.randint_like, high=5),
    ],
)
def test_like_factories_follow_source_or_explicit_device(factory):
    """*_like factories follow the source device unless overridden."""
    musa_source = torch.zeros(3, device="cuda")
    assert factory(musa_source).device.type == "musa"

    cpu_source = torch.zeros(3)
    assert factory(cpu_source).device.type == "cpu"
    assert torch.zeros_like(cpu_source, device="cuda").device.type == "musa"


def test_tensor_new_methods_create_musa_tensors():
    """new_* methods inherit the MUSA device."""
    source = torch.zeros(2, device="cuda")
    cases = {
        "new_empty": ((2,),),
        "new_empty_strided": ((2, 2), (2, 1)),
        "new_full": ((2,), 1.0),
        "new_ones": ((2,),),
        "new_tensor": (torch.tensor([1.0]),),
        "new_zeros": ((2,),),
    }
    for name, args in cases.items():
        value = getattr(source, name)(*args)
        assert value.device.type == "musa", name

    assert source.new_zeros(2, device="cuda").device.type == "musa"


# ---------------------------------------------------------------------------
# Movement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "move",
    [
        lambda tensor: tensor.cuda(),
        lambda tensor: tensor.cuda(non_blocking=True),
        lambda tensor: tensor.to("cuda"),
        lambda tensor: tensor.to(device="cuda"),
    ],
)
def test_tensor_moves_to_current_musa_device(move):
    """cuda()/to('cuda') move tensors to the current MUSA device."""
    moved = move(torch.zeros(2))
    assert moved.device.type == "musa"
    assert moved.device.index == torch.musa.current_device()


@pytest.mark.parametrize(
    "move",
    [
        lambda tensor: tensor.cuda(1),
        lambda tensor: tensor.cuda(torch.device("cuda:1")),
        lambda tensor: tensor.to("cuda:1"),
        lambda tensor: tensor.to(torch.device("cuda", 1)),
        lambda tensor: tensor.to(device="cuda:1"),
        lambda tensor: tensor.to("cuda:1", torch.float32),
        lambda tensor: tensor.to(device="cuda:1", dtype=torch.float32),
    ],
)
def test_tensor_moves_to_explicit_musa_index(move):
    """cuda()/to() honor an explicit MUSA index."""
    moved = move(torch.zeros(2))
    assert moved.device == torch.device("musa", 1)


def test_tensor_to_dtype_only_keeps_device():
    """A dtype-only to() keeps the MUSA device."""
    tensor = torch.zeros(2, device="musa")
    converted = tensor.to(torch.float64)
    assert converted.device.type == "musa"
    assert converted.dtype == torch.float64


def test_pin_memory_and_non_blocking_copy():
    """pin_memory and non_blocking copies land on MUSA."""
    pinned = torch.randn(8).pin_memory(device="cuda")
    assert pinned.is_pinned()
    assert pinned.device.type == "cpu"

    with torch.cuda.stream(torch.cuda.Stream()):
        moved = pinned.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    assert moved.device.type == "musa"
    assert torch.equal(moved.cpu(), pinned)


def test_tensor_is_cuda_reports_true_for_musa():
    """is_cuda reports True for MUSA tensors."""
    assert torch.zeros(2, device="cuda").is_cuda is True
    assert torch.zeros(2, device="musa").is_cuda is True
    assert torch.zeros(2).is_cuda is False


def test_storage_constructor_translates_device():
    """UntypedStorage accepts device='cuda'."""
    storage = torch.UntypedStorage(8, device="cuda")
    assert storage.device.type == "musa"


# ---------------------------------------------------------------------------
# nn.Module
# ---------------------------------------------------------------------------
def test_module_cuda_moves_parameters_and_buffers():
    """Module.cuda moves parameters, buffers and their outputs."""
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 8),
        torch.nn.BatchNorm1d(8),
    )
    module.register_buffer("scale", torch.ones(8))
    module.cuda()

    assert next(module.parameters()).device.type == "musa"
    assert module[1].running_mean.device.type == "musa"
    assert module.scale.device.type == "musa"

    output = module(torch.randn(2, 4, device="cuda"))
    assert output.device.type == "musa"
    assert output.shape == (2, 8)


def test_module_to_device_and_dtype():
    """Module.to handles device and dtype combinations."""
    module = torch.nn.Linear(4, 2).to("cuda:1")
    assert next(module.parameters()).device == torch.device("musa", 1)

    module = module.to(device="cuda:1", dtype=torch.float64)
    assert next(module.parameters()).dtype == torch.float64
    assert next(module.parameters()).device == torch.device("musa", 1)

    module = torch.nn.Linear(4, 2).cuda(1)
    assert next(module.parameters()).device == torch.device("musa", 1)


def test_module_to_empty_places_structure_on_musa_without_copying():
    """Module.to_empty moves structure to MUSA without copying."""
    module = torch.nn.Linear(4, 2)
    module.to_empty(device="cuda")
    assert next(module.parameters()).device.type == "musa"


def test_tensor_cuda_works_inside_torch_function_mode():
    """cuda() works under a TorchFunctionMode."""

    class NoopMode(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            return func(*args, **(kwargs or {}))

    tensor = torch.zeros(2)
    module = torch.nn.Linear(2, 2)
    with NoopMode():
        assert tensor.cuda().device.type == "musa"
        assert next(module.cuda().parameters()).device.type == "musa"


# ---------------------------------------------------------------------------
# Default device / device context
# ---------------------------------------------------------------------------
def test_device_context_manager_places_factories_on_musa():
    """torch.device('cuda') context places factories on MUSA."""
    with torch.device("cuda"):
        tensor = torch.zeros(3)
    assert tensor.device.type == "musa"
    assert torch.zeros(3).device.type == "cpu"


def test_set_default_device_accepts_cuda():
    """set_default_device accepts cuda and can be restored."""
    try:
        torch.set_default_device("cuda")
        assert torch.zeros(2).device.type == "musa"
    finally:
        torch.set_default_device("cpu")
    assert torch.zeros(2).device.type == "cpu"
