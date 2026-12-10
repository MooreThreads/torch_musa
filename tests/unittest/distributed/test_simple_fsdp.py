"""Core distributed parameter, gradient and mixed-precision behavior."""

import torch
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from torch_musa.distributed.simple_fsdp import (
    MixedPrecisionPolicy,
    SimpleFSDPConfig,
    apply_simple_fsdp,
)
from torch_musa.distributed.simple_fsdp.step_trace import (
    SimpleFSDPForwardBackwardTracer,
)
from torch_musa.testing.common_dist import MultiProcessingTest


class TestSimpleFSDP(MultiProcessingTest):
    """Compare replicated and sharded updates with an exact reference."""

    @property
    def world_size(self) -> int:
        return 2

    def _check_mode(self, mode: str) -> None:
        device_type = "musa" if torch.musa.is_available() else "cpu"
        if device_type == "musa":
            torch.musa.set_device(self.rank)
        device = torch.device(device_type)
        mesh = init_device_mesh(device_type, (self.world_size,))
        model = nn.Linear(8, 8, bias=False).to(device)
        initial = torch.arange(64, device=device, dtype=torch.float32).view(8, 8) / 64
        with torch.no_grad():
            model.weight.copy_(initial)
        keys = set(model.state_dict())
        model = apply_simple_fsdp(
            model,
            config=SimpleFSDPConfig(
                dp_mesh=mesh,
                dp_mode=mode,
                mp_policy=MixedPrecisionPolicy(
                    param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
                ),
            ),
        )
        storage = model._parameters["weight"]
        assert isinstance(storage, DTensor)
        assert storage.dtype == torch.float32
        if mode == "fully_shard":
            assert storage.placements[0].is_shard(0)
        else:
            assert storage.placements[0].is_replicate()
        assert set(model.state_dict()) == keys
        inputs = torch.full((4, 8), self.rank + 1, device=device, dtype=torch.bfloat16)
        output = model(inputs)
        assert output.dtype == torch.bfloat16
        torch.testing.assert_close(
            output,
            nn.functional.linear(inputs, initial.bfloat16()),
            rtol=0,
            atol=0,
        )
        output.sum().backward()
        expected_grad = 4 * sum(range(1, self.world_size + 1))
        torch.testing.assert_close(
            storage.grad.full_tensor(),
            torch.full((8, 8), expected_grad, device=device, dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        optimizer = torch.optim.SGD(model.parameters(), lr=1 / 64)
        optimizer.step()
        torch.testing.assert_close(
            storage.full_tensor(),
            initial - expected_grad / 64,
            rtol=0,
            atol=0,
        )

    def test_replicated_update(self):
        """All-reduce preserves the expected replicated parameter update."""
        self._check_mode("replicate")

    def test_sharded_update(self):
        """AG/RS preserves the expected sharded parameter update."""
        self._check_mode("fully_shard")

    def test_accumulate_sharded_grads(self):
        """Reuse compatible gradient shards but not redistributed ones."""
        device = "musa" if torch.musa.is_available() else "cpu"
        mesh = init_device_mesh(device, (1, self.world_size))
        placements = (Replicate(), Shard(0))
        gradient = DTensor.from_local(torch.ones(4, device=device), mesh, placements)
        module = nn.Module()
        module.weight = nn.Parameter(gradient.clone())
        tracer = SimpleFSDPForwardBackwardTracer(module, module)
        tracer.accumulate_parameter_gradients([gradient])
        first = module.weight.grad
        tracer.accumulate_parameter_gradients([gradient.clone()])
        assert module.weight.grad is first
        expected = torch.full((4,), 2.0, device=device)
        torch.testing.assert_close(first.to_local(), expected)
        tracer.accumulate_parameter_gradients(
            [first.redistribute(placements=(Replicate(), Replicate()))]
        )
        assert module.weight.grad is not first
        torch.testing.assert_close(first.to_local(), expected)
        torch.testing.assert_close(
            module.weight.grad.full_tensor(), 2 * expected.repeat(self.world_size)
        )
