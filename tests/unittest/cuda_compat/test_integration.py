"""End-to-end CUDA-style training / inference scripts run unmodified.

These tests intentionally read like typical CUDA user code: nothing below
mentions MUSA.
"""

# pylint: disable=not-callable

import os
import tempfile

import pytest
import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader, TensorDataset

import torch_musa

pytestmark = pytest.mark.skipif(
    not torch_musa.is_available(), reason="requires a MUSA device"
)


def test_cuda_training_script_runs_unmodified():
    """A CUDA-style training loop trains and reloads a checkpoint."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "musa"

    model = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scaler = torch.amp.GradScaler("cuda")

    inputs = torch.randn(64, 8, device=device)
    targets = (inputs.sum(dim=1, keepdim=True) > 0).float()

    losses = []
    model.train()
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                model(inputs), targets
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss))
        assert torch.cuda.memory_allocated(device) > 0

    assert losses[-1] < losses[0]

    # Checkpoint roundtrip using CUDA device strings.
    path = os.path.join(tempfile.mkdtemp(), "checkpoint.pt")
    torch.save({"model": model.state_dict()}, path)
    checkpoint = torch.load(path, map_location="cuda")

    restored = torch.nn.Sequential(
        torch.nn.Linear(8, 16),
        torch.nn.ReLU(),
        torch.nn.Linear(16, 1),
    ).to(device)
    restored.load_state_dict(checkpoint["model"])

    model.eval()
    with torch.no_grad():
        expected = model(inputs)
        actual = restored(inputs)
    assert torch.allclose(expected, actual, atol=1e-5)


def test_cuda_inference_script_runs_unmodified():
    """A CUDA-style inference loop runs in inference mode."""
    device = "cuda"
    model = torch.nn.Linear(4, 2).to(device)
    model.eval()

    with torch.inference_mode():
        for _ in range(3):
            batch = torch.randn(16, 4, device=device)
            output = model(batch)
            assert output.device.type == "musa"

    torch.cuda.synchronize()
    assert output.is_cuda


def test_cuda_data_pipeline_pattern():
    """Pinned host memory + non_blocking copies, as used by loaders."""
    host = torch.randn(32, 4).pin_memory(device="cuda")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        device_tensor = host.to("cuda", non_blocking=True)
    stream.synchronize()
    assert device_tensor.device.type == "musa"

    event = torch.cuda.Event(enable_timing=True)
    event.record()
    event.synchronize()
    assert event.elapsed_time(event) >= 0.0


def test_dataloader_pin_memory_pattern():
    """A pinned DataLoader batch copies asynchronously to MUSA."""
    dataset = TensorDataset(torch.randn(8, 3))
    loader = DataLoader(dataset, batch_size=2, pin_memory=True)
    batch = next(iter(loader))[0]
    assert batch.is_pinned()
    assert batch.to("cuda", non_blocking=True).device.type == "musa"


def test_cuda_rng_reproducibility():
    """cuda RNG APIs reproduce sequences across reset."""
    torch.cuda.manual_seed(1234)
    first = torch.randn(4, device="cuda")
    torch.cuda.manual_seed(1234)
    second = torch.randn(4, device="cuda")
    assert torch.equal(first, second)

    state = torch.cuda.get_rng_state()
    third = torch.randn(4, device="cuda")
    torch.cuda.set_rng_state(state)
    assert torch.equal(torch.randn(4, device="cuda"), third)


def test_cuda_profiler_and_graph_workflow():
    """Profiler and CUDA graph capture/replay work together."""
    model = torch.nn.Linear(8, 8).to("cuda")
    static_input = torch.randn(4, 8, device="cuda")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_output = model(static_input)

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]):
        graph.replay()
        graph.replay()

    assert static_output.device.type == "musa"
