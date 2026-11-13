"""Focused tests for MUSA green-context SM partitioning."""

import ctypes as ct
import importlib

import pytest
import torch
import torch_musa

from torch_musa.core import green_contexts as green


@pytest.fixture(name="source")
def sm_source():
    """Return the full device SM resource when the driver supports green contexts."""
    if not torch.musa.is_available():
        pytest.skip("MUSA device required")
    if torch.musa.get_device_capability(0) < (3, 1):
        pytest.skip("Green context tests require MTT S5000 or newer (MUSA arch 3.1+)")
    try:
        return green.SMPartition.from_device(0)
    except RuntimeError as error:
        if any(
            message in str(error)
            for message in (
                "require driver API",
                "require MUSA driver 5.3.0",
                "MUSA error 801",
            )
        ):
            pytest.skip(str(error))
        raise


def test_sm_partition_query(source):
    """Query the device resource and expose the public module path."""
    assert torch.musa.green_contexts is green
    assert torch_musa.green_contexts is green
    assert importlib.import_module("torch.musa.green_contexts") is green
    assert importlib.import_module("torch_musa.green_contexts") is green
    assert torch.musa.GreenContext is green.GreenContext
    assert source.device_id == 0
    assert source.sm_count == torch.musa.get_device_properties(0).multi_processor_count
    assert source.coscheduled_sm_count > 0


def test_sm_partition_split_with_remainder(source):
    """Split one aligned group and retain the unassigned SMs."""
    (group,), remainder = source.split(num_sms=4, coscheduled_sm_count=2)

    assert group.sm_count == 4
    assert remainder is not None
    assert group.sm_count + remainder.sm_count == source.sm_count


def test_sm_partition_split_multiple_groups(source):
    """Split multiple groups in one call and verify their disjoint counts."""
    groups, remainder = source.split(num_sms=(4, 8), coscheduled_sm_count=2)

    assert [group.sm_count for group in groups] == [4, 8]
    assert remainder is not None
    assert (
        sum(group.sm_count for group in groups) + remainder.sm_count == source.sm_count
    )


def test_sm_partition_nested_split(source):
    """Subdivide a context-backed partition while retaining the parent context."""
    _, remainder = source.split(num_sms=4, coscheduled_sm_count=2)
    context = green.GreenContext(sm_partition=remainder)
    (child,), child_remainder = context.sm_partition.split(
        num_sms=4, coscheduled_sm_count=2
    )

    assert child.sm_count == 4
    assert child_remainder is not None
    assert child.sm_count + child_remainder.sm_count == context.sm_count


def test_green_context_split_disjoint(source):
    """Create contexts from disjoint partitions and execute work on both streams."""
    contexts = green.GreenContext.split(
        num_sms=(4, 8), coscheduled_sm_count=2, device_id=source.device_id
    )

    assert [context.sm_count for context in contexts] == [4, 8]
    for context in contexts:
        stream = context.Stream()
        with torch.musa.stream(stream):
            output = torch.full((16,), context.sm_count, device="musa") + 1
        stream.synchronize()
        torch.testing.assert_close(
            output.cpu(), torch.full((16,), context.sm_count + 1)
        )


class TestGreenContextSMIsolation:
    """Check driver resource isolation without sampling kernel execution SM IDs."""

    @staticmethod
    def _merged_sm_count(contexts):
        # Descriptors can combine only original outputs from the same split;
        # resources queried from contexts do not retain that provenance.
        resources = (green._DevResource * len(contexts))(
            *(context._partition_owner._resource for context in contexts)
        )
        desc = ct.c_void_p()
        green._check_musa(
            "muDevResourceGenerateDesc", ct.byref(desc), resources, len(resources)
        )
        handle = ct.c_void_p()
        green._check_musa(
            "muGreenCtxCreate",
            ct.byref(handle),
            desc,
            green._get_device(contexts[0].device_id),
            green._DEFAULT_STREAM,
        )
        try:
            resource = green._DevResource()
            green._check_musa(
                "muGreenCtxGetDevResource",
                handle,
                ct.byref(resource),
                green._SM_RESOURCE,
            )
            return resource.sm.smCount
        finally:
            green._check_musa("muGreenCtxDestroy", handle)

    def test_context_sm_resources(self, source):
        """Verify that split resources merge without losing SMs."""
        contexts = green.GreenContext.split(
            num_sms=(4, 8),
            coscheduled_sm_count=2,
            device_id=source.device_id,
        )
        assert self._merged_sm_count(contexts) == sum(
            context.sm_count for context in contexts
        )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
