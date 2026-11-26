"""torch.device / Generator / unified Stream and Event on MUSA."""

# pylint: disable=invalid-name

import pickle

import pytest
import torch

from conftest import requires_musa

pytestmark = requires_musa


# ---------------------------------------------------------------------------
# torch.device
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "factory, index",
    [
        (lambda: torch.device("cuda"), None),
        (lambda: torch.device("cuda:1"), 1),
        (lambda: torch.device("cuda", 2), 2),
        (lambda: torch.device(device="cuda:3"), 3),
        (lambda: torch.device(type="cuda", index=1), 1),
        (lambda: torch.device(torch.device("cuda:2")), 2),
        (lambda: torch.device("cuda", index=2), 2),
    ],
)
def test_device_constructor_translates_cuda(factory, index):
    """Every torch.device calling convention maps cuda to musa."""
    device = factory()
    assert device.type == "musa"
    assert device.index == index


def test_device_keeps_non_cuda_and_musa_devices():
    """CPU and native MUSA devices pass through unchanged."""
    assert torch.device("cpu") == torch.device("cpu")
    assert torch.device("musa:2").type == "musa"
    source = torch.device("musa", 1)
    assert torch.device(source) is source


def test_device_instances_still_satisfy_torch_device():
    """Patched devices still satisfy isinstance checks."""
    assert isinstance(torch.device("cuda:0"), torch.device)
    assert isinstance(torch.device("musa:0"), torch.device)
    assert not isinstance("cuda:0", torch.device)


def test_device_pickle_roundtrip_stays_on_musa():
    """Pickled devices deserialize to the MUSA device."""
    restored = pickle.loads(pickle.dumps(torch.device("cuda", 3)))
    assert restored == torch.device("musa", 3)


# ---------------------------------------------------------------------------
# torch.Generator
# ---------------------------------------------------------------------------
def test_generator_on_cuda_produces_repeatable_musa_values():
    """A CUDA generator produces seeded, repeatable MUSA samples."""
    generator = torch.Generator(device="cuda")
    generator.manual_seed(1234)
    first = torch.rand(16, device="cuda", generator=generator)
    generator.manual_seed(1234)
    second = torch.rand(16, device="cuda", generator=generator)
    assert torch.equal(first, second)
    assert first.device.type == "musa"

    third = torch.rand(16, device="cuda", generator=generator)
    assert not torch.equal(first, third)


@pytest.mark.parametrize("device", ["cuda:1", torch.device("cuda", 1)])
def test_generator_accepts_all_cuda_device_forms(device):
    """Generator accepts cuda:1 and torch.device forms."""
    generator = torch.Generator(device=device)
    assert generator.device == torch.device("musa", 1)


def test_default_generator_is_still_a_generator():
    """The default generator is a patched torch.Generator."""
    assert isinstance(torch.default_generator, torch.Generator)
    assert isinstance(torch.Generator(), torch.Generator)


def test_generator_pickle_preserves_device_and_seed_meaning():
    """Pickled generators keep their device and seed sequence."""
    generator = torch.Generator(device="cuda")
    generator.manual_seed(7)
    restored = pickle.loads(pickle.dumps(generator))
    assert restored.device.type == "musa"

    restored.manual_seed(7)
    generator.manual_seed(7)
    assert torch.equal(
        torch.rand(8, device="cuda", generator=generator),
        torch.rand(8, device="cuda", generator=restored),
    )


# ---------------------------------------------------------------------------
# Unified torch.Stream / torch.Event
# ---------------------------------------------------------------------------
def test_unified_stream_runs_work_on_musa():
    """torch.Stream('cuda') schedules work on MUSA."""
    stream = torch.Stream("cuda")
    assert stream.device.type == "musa"
    with torch.cuda.stream(stream):
        value = torch.ones(8, device="cuda") * 2
    stream.synchronize()
    assert value.sum().item() == 16


def test_unified_stream_defaults_to_musa():
    """torch.Stream() defaults to the MUSA device."""
    stream = torch.Stream()
    assert stream.device.type == "musa"


def test_unified_event_records_and_measures_elapsed_time():
    """torch.Event records on MUSA and reports elapsed time."""
    stream = torch.cuda.Stream()
    start = torch.Event(device="cuda", enable_timing=True)
    end = torch.Event(device="cuda", enable_timing=True)

    with torch.cuda.stream(stream):
        start.record()
        torch.randn(256, 256, device="cuda").square().sum()
        end.record()
    end.synchronize()

    assert start.query() is True
    assert end.query() is True
    assert start.elapsed_time(end) >= 0.0


def test_stream_device_type_enum_from_cuda_code():
    """CUDA C++ passes ``c10::DeviceType::CUDA`` (1) when creating streams."""
    stream = torch.musa.Stream(device_type=1)
    assert stream.device_type == torch.musa.Stream().device_type

    with torch.cuda.stream(stream):
        value = torch.ones(4, device="cuda")
    stream.synchronize()
    assert value.sum().item() == 4


def test_stream_cuda_stream_can_back_an_external_stream():
    """Stream.cuda_stream can wrap an external stream."""
    stream = torch.cuda.Stream()
    assert isinstance(stream.cuda_stream, int)

    external = torch.cuda.ExternalStream(stream.cuda_stream)
    with torch.cuda.stream(external):
        value = torch.ones(4, device="cuda")
    external.synchronize()
    assert value.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_cuda_stream_protocol_returns_stream_pointer():
    """__cuda_stream__ exposes the device type and handle."""
    stream = torch.cuda.Stream()
    device_type, handle = stream.__cuda_stream__()
    assert device_type == 0
    assert handle == stream.cuda_stream


def test_event_event_id_aliases_the_musa_event_handle():
    """Event.event_id aliases the MUSA event handle."""
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    event.synchronize()
    assert event.event_id == event.musa_event
    assert event.elapsed_time(event) == 0.0
