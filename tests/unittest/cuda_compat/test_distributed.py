"""torch.distributed adaptation: nccl -> mccl and CUDA device arguments."""

# pylint: disable=invalid-name

import contextlib
import os
import socket
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

from conftest import requires_musa

import torch_musa

pytestmark = requires_musa


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextlib.contextmanager
def _process_group(backend="nccl", device_id="cuda:0"):
    if dist.is_initialized():
        dist.destroy_process_group()

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group(
        backend=backend,
        init_method="env://",
        world_size=1,
        rank=0,
        device_id=device_id,
    )
    try:
        yield dist
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.fixture(name="process_group")
def _process_group_fixture():
    with _process_group() as group:
        yield group


def test_is_nccl_available_aliases_mccl():
    """is_nccl_available mirrors MUSA MCCL availability."""
    assert dist.is_nccl_available() == dist.is_mccl_available()
    assert dist.is_nccl_available() is True


def test_process_group_nccl_class_alias():
    """ProcessGroupNCCL aliases ProcessGroupMCCL."""
    assert dist.ProcessGroupNCCL is dist.ProcessGroupMCCL


@pytest.mark.parametrize("backend", ["nccl", None])
def test_init_process_group_accepts_cuda_device_id_forms(backend):
    """init_process_group accepts cuda device_id forms."""
    for device_id in ("cuda:0", 0, torch.device("cuda", 0)):
        with _process_group(backend=backend or "nccl", device_id=device_id):
            tensor = torch.ones(4, device="cuda")
            dist.all_reduce(tensor)
            assert tensor.tolist() == [1.0] * 4


def test_init_process_group_translates_positional_backend_and_device_id():
    """Positional nccl/device_id arguments are accepted by init_process_group."""
    if dist.is_initialized():
        dist.destroy_process_group()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group(
        "nccl",
        "env://",
        timedelta(minutes=5),
        1,
        0,
        None,
        "",
        None,
        "cuda:0",
    )
    try:
        tensor = torch.ones(2, device="cuda")
        dist.all_reduce(tensor)
        assert tensor.tolist() == [1.0, 1.0]
    finally:
        dist.destroy_process_group()


def test_new_group_accepts_nccl_and_cuda_device(process_group):
    """new_group accepts nccl and a CUDA device_id."""
    group = process_group.new_group(
        ranks=[0],
        backend="nccl",
        device_id=torch.device("cuda", 0),
    )
    tensor = torch.ones(2, device="cuda")
    process_group.all_reduce(tensor, group=group)
    assert tensor.tolist() == [1.0, 1.0]


@pytest.mark.usefixtures("process_group")
def test_ddp_with_cuda_device_ids_and_output_device():
    """DDP accepts cuda device_ids/output_device and completes a step."""
    model = torch.nn.Linear(4, 4).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(
        model,
        device_ids=["cuda:0"],
        output_device=torch.device("cuda", 0),
    )
    output = ddp(torch.randn(2, 4, device="cuda"))
    output.sum().backward()
    assert output.device.type == "musa"
    assert model.weight.grad.device.type == "musa"


@pytest.mark.usefixtures("process_group")
def test_device_mesh_accepts_cuda():
    """init_device_mesh accepts 'cuda'."""
    mesh = dist.init_device_mesh("cuda", (1,))
    assert mesh.device_type == "musa"
    tensor = torch.ones(2, device=mesh.device_type)
    dist.all_reduce(tensor, group=mesh.get_group())
    assert tensor.tolist() == [1.0, 1.0]


@pytest.mark.usefixtures("process_group")
def test_fsdp_accepts_cuda_device_id():
    """FSDP accepts a CUDA device_id."""
    model = FSDP(torch.nn.Linear(4, 4).to("cuda"), device_id="cuda:0")
    output = model(torch.randn(2, 4, device="cuda"))
    output.sum().backward()
    assert output.device.type == "musa"


def test_all_reduce_torch_cuda_stream_api(process_group):
    """all_reduce works and torch.cuda.synchronize sees it."""
    tensor = torch.ones(3, device="cuda")
    process_group.all_reduce(tensor)
    torch.cuda.synchronize()
    assert tensor.tolist() == [1.0, 1.0, 1.0]
    assert torch_musa.is_available()
