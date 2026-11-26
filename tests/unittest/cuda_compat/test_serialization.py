"""Checkpoint round-trips written with CUDA device names."""

# pylint: disable=invalid-name

import pickle

import pytest
import torch

from conftest import requires_musa

pytestmark = requires_musa


def test_state_dict_roundtrip_with_cuda_map_location(tmp_path):
    """state_dict reloads with map_location='cuda'."""
    path = tmp_path / "checkpoint.pt"
    model = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)
    ).cuda()
    with torch.no_grad():
        model[0].weight.fill_(0.25)
        model[2].weight.fill_(-0.5)

    sample = torch.randn(3, 4, device="cuda")
    expected = model(sample)
    torch.save({"model": model.state_dict()}, path)

    checkpoint = torch.load(path, map_location="cuda")
    restored = torch.nn.Sequential(
        torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 2)
    ).cuda()
    restored.load_state_dict(checkpoint["model"])

    assert torch.allclose(restored(sample), expected, atol=1e-6)


@pytest.mark.parametrize(
    "map_location, expected_device",
    [
        ("cuda", torch.device("musa")),
        ("cuda:1", torch.device("musa:1")),
        (torch.device("cuda", 1), torch.device("musa:1")),
        ({"cpu": "cuda:1"}, torch.device("musa:1")),
        ({"cpu": torch.device("cuda", 0)}, torch.device("musa:0")),
    ],
)
def test_map_location_forms_place_tensors_on_musa(
    tmp_path, map_location, expected_device
):
    """All supported map_location forms place tensors on MUSA."""
    path = tmp_path / "cpu_tensor.pt"
    torch.save(torch.arange(6), path)

    loaded = torch.load(path, map_location=map_location)
    assert loaded.device.type == "musa"
    if expected_device.index is not None:
        assert loaded.device == expected_device
    assert loaded.tolist() == [0, 1, 2, 3, 4, 5]


def test_musa_checkpoint_reloads_with_cuda_locations(tmp_path):
    """MUSA checkpoints reload and remap through cuda locations."""
    path = tmp_path / "musa_tensor.pt"
    original = torch.arange(4.0, device="cuda:0")
    torch.save(original, path)

    assert torch.load(path).device == original.device
    moved = torch.load(path, map_location="cuda:1")
    assert moved.device == torch.device("musa", 1)
    assert moved.tolist() == original.tolist()

    moved_by_source = torch.load(path, map_location={"musa:0": "cuda:1"})
    assert moved_by_source.device == torch.device("musa", 1)


def test_pickled_device_and_generator_keep_cuda_semantics():
    """Pickled devices and generators keep CUDA semantics."""
    device = pickle.loads(pickle.dumps(torch.device("cuda:2")))
    assert device == torch.device("musa:2")

    generator = torch.Generator(device="cuda")
    generator.manual_seed(11)
    restored = pickle.loads(pickle.dumps(generator))
    assert restored.device.type == "musa"
    restored.manual_seed(11)
    assert torch.equal(
        torch.rand(4, device="cuda", generator=generator),
        torch.rand(4, device="cuda", generator=restored),
    )


def test_pickled_musa_tensor_roundtrip():
    """A MUSA tensor survives pickle round-trip."""
    tensor = torch.arange(5.0, device="cuda")
    restored = pickle.loads(pickle.dumps(tensor))
    assert restored.device == tensor.device
    assert torch.equal(restored, tensor)


def test_optimizer_state_roundtrip_with_cuda_map_location(tmp_path):
    """Optimizer state reloads on MUSA via a cuda map_location."""
    model = torch.nn.Linear(4, 2).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    loss = model(torch.randn(8, 4, device="cuda")).pow(2).mean()
    loss.backward()
    optimizer.step()

    path = tmp_path / "training.pt"
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, path)

    restored_model = torch.nn.Linear(4, 2).cuda()
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-2)
    checkpoint = torch.load(path, map_location="cuda")
    restored_model.load_state_dict(checkpoint["model"])
    restored_optimizer.load_state_dict(checkpoint["optimizer"])

    assert torch.allclose(restored_model.weight, model.weight)
    assert restored_optimizer.state_dict()["state"][0]["exp_avg"].device.type == "musa"

    restored_optimizer.zero_grad()
    restored_model(torch.randn(2, 4, device="cuda")).sum().backward()
    restored_optimizer.step()
