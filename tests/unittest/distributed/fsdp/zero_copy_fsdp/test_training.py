"""Test zero-copy FSDP training against standard FSDP2."""

# pylint: disable=invalid-name,missing-function-docstring,protected-access

import contextlib
import gc
import math
import os
import sys
from unittest import mock

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fully_shard import FSDPModule
from torch.testing._internal.common_distributed import TIMEOUT_OVERRIDE
from torch.testing._internal.common_fsdp import MLP

from torch_musa.testing import get_musa_arch

from torch_musa.testing.common_fsdp import FSDPTest, skip_if_lt_x_gpu
from torch_musa.testing.common_utils import get_cycles_per_ms
from torch_musa.distributed._composable.fsdp.zero_copy._integration import (
    ZeroCopyFSDPGroupRuntime,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from llama3_model import (  # pylint: disable=import-error,wrong-import-position,wrong-import-order
    LLAMA3_TEST_BATCH_SIZE,
    LLAMA3_TEST_LAYERS,
    LLAMA3_TEST_SEQ_LEN,
    LLAMA3_VOCAB_SIZE,
    init_llama3_model,
)

ZERO_COPY_TEST_TIMEOUT_SECONDS = 600


@pytest.mark.parametrize("state", ["sharded", "pending", "unsharded"])
def test_zero_copy_rejects_async_unshard(state):
    """Reject async unshard before accessing streams or allocating a bucket."""
    runtime = object.__new__(ZeroCopyFSDPGroupRuntime)
    runtime._all_gather_event = mock.Mock() if state == "pending" else None
    runtime.group = mock.Mock(is_sharded=state != "unsharded")
    runtime.bucket_manager = mock.Mock()
    original_state = vars(runtime).copy()

    with pytest.raises(RuntimeError, match="zero-copy FSDP does not support"):
        runtime.unshard(async_op=True)

    assert vars(runtime) == original_state
    assert not runtime.group.mock_calls
    runtime.bucket_manager.acquire.assert_not_called()


def test_zero_copy_pending_event_finalization():
    """An unconsumed event prevents relaunch and is finalized exactly once."""
    runtime = object.__new__(ZeroCopyFSDPGroupRuntime)
    event = mock.Mock()
    runtime._all_gather_event = event
    runtime._all_gather_work = None
    runtime.group = mock.Mock()
    runtime.fsdp_params = [mock.Mock()]
    runtime.wire_layout = None

    runtime.unshard()
    assert not runtime.group.mock_calls
    assert runtime._all_gather_event is event

    runtime.wait_for_unshard()
    runtime.wait_for_unshard()
    stream = runtime.group.device_handle.current_stream.return_value
    stream.wait_event.assert_called_once_with(event)
    runtime.fsdp_params[0].to_unsharded.assert_called_once_with()
    assert runtime._all_gather_event is None
    event.query.assert_not_called()


@skip_if_lt_x_gpu(4)
@pytest.mark.skipif(get_musa_arch() < 31, reason="requires MUSA arch >= mp_31")
class TestZeroCopyFSDPTraining(FSDPTest):
    """Check Llama training parity for native/custom communication on FSDP/HSDP."""

    @property
    def world_size(self):
        return 4

    def test_training_against_standard_fsdp(self):
        """Compare zero copy FSDP training with standard FSDP2."""
        for hybrid_shard in (False, True):
            mesh = self._device_mesh_plan(hybrid_shard=hybrid_shard)
            baseline_losses, baseline_parameters = self._run_training(
                mesh, comm_type=0, enable_zero_copy=False
            )
            for comm_type in (0, 1):
                losses, parameters = self._run_training(
                    mesh, comm_type=comm_type, enable_zero_copy=True
                )
                configuration = f"hybrid_shard={hybrid_shard}, comm_type={comm_type}"
                self.assertEqual(
                    losses,
                    baseline_losses,
                    rtol=1e-3,
                    atol=1e-4,
                    equal_nan=False,
                    msg=configuration,
                )
                self.assertEqual(
                    parameters,
                    baseline_parameters,
                    rtol=1e-4,
                    atol=1e-6,
                    equal_nan=False,
                    msg=configuration,
                )

    def test_lazy_hsdp_training_against_standard_fsdp(self):
        """Compare lazy-HSDP training with standard FSDP2."""
        mesh = self._device_mesh_plan(hybrid_shard=True)
        baseline_losses, baseline_parameters = self._run_training(
            mesh, comm_type=1, enable_zero_copy=False, lazy_hsdp=True
        )
        # Standard FSDP and zero-copy share the symmetric-memory allocator;
        # flush cached blocks before switching implementations in this test.
        torch.musa.empty_cache()
        losses, parameters = self._run_training(
            mesh, comm_type=1, enable_zero_copy=True, lazy_hsdp=True
        )
        self.assertEqual(losses, baseline_losses, rtol=1e-3, atol=1e-4)
        self.assertEqual(parameters, baseline_parameters, rtol=1e-4, atol=1e-6)

    def test_gradient_accumulation(self):
        """HSDP reduce-scatter-only accumulation must not alias partial grads."""
        mesh = self._device_mesh_plan(hybrid_shard=True)
        for num_microbatches in (2, 3):
            torch.manual_seed(1234 + self.rank + num_microbatches)
            inputs = [
                [torch.randn((4, 32), device="musa") for _ in range(num_microbatches)]
                for _ in range(2)
            ]
            for comm_type in (0, 1):
                baseline = self._run_gradient_accumulation(
                    mesh, comm_type=comm_type, enable_zero_copy=False, inputs=inputs
                )
                zero_copy = self._run_gradient_accumulation(
                    mesh, comm_type=comm_type, enable_zero_copy=True, inputs=inputs
                )

                for iteration, (
                    baseline_parameters,
                    zero_copy_parameters,
                ) in enumerate(zip(baseline["parameters"], zero_copy["parameters"])):
                    self.assertEqual(
                        set(zero_copy_parameters),
                        set(baseline_parameters),
                        msg=(
                            f"microbatches={num_microbatches}, "
                            f"comm_type={comm_type}, iteration={iteration}"
                        ),
                    )
                    for name, expected in baseline_parameters.items():
                        self.assertEqual(
                            zero_copy_parameters[name],
                            expected,
                            rtol=1e-4,
                            atol=1e-6,
                            msg=(
                                f"microbatches={num_microbatches}, "
                                f"comm_type={comm_type}, iteration={iteration}, "
                                f"parameter={name}"
                            ),
                        )

    def test_ar_buffer_lifetime_mixed_dtype(self):
        """Keep each layer's reduce-dtype AR buffer alive across layers."""
        with mock.patch.dict(
            os.environ,
            {"TORCH_MUSA_FSDP2_COMM_TYPE": "1"},
        ):
            self.run_subtests(
                {"reduce_dtype": [torch.bfloat16, torch.float16]},
                self._test_ar_buffer_lifetime_mixed_dtype,
            )

    def _test_ar_buffer_lifetime_mixed_dtype(self, reduce_dtype):
        """Slow all-reduce must not read a buffer reused by the next layer's RS."""
        torch.manual_seed(0)
        mesh = self._device_mesh_plan(hybrid_shard=True)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=reduce_dtype, reduce_dtype=reduce_dtype
        )

        dim = 512
        model = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
            nn.ReLU(),
            nn.Linear(dim, dim, bias=False),
        ).musa()
        sharded_layers = [layer for layer in model if isinstance(layer, nn.Linear)]
        for layer in sharded_layers:
            fully_shard(
                layer,
                mesh=mesh,
                mp_policy=mp_policy,
                enable_zero_copy=True,
            )
        fully_shard(
            model,
            mesh=mesh,
            mp_policy=mp_policy,
            enable_zero_copy=True,
        )
        torch.manual_seed(42)
        inp = torch.randn(4, dim, device="musa", dtype=torch.float32)

        def run_one(slow_all_reduce):
            for param in model.parameters():
                param.grad = None

            orig_all_reduce = dist.all_reduce

            def slow_dist_all_reduce(*args, **kwargs):
                torch.musa._sleep(int(500 * get_cycles_per_ms()))
                return orig_all_reduce(*args, **kwargs)

            patch_ctx = (
                mock.patch.object(dist, "all_reduce", slow_dist_all_reduce)
                if slow_all_reduce
                else contextlib.nullcontext()
            )
            with patch_ctx:
                model(inp).sum().backward()

            return {
                name: param.grad.to_local().float().sum().item()
                for name, param in model.named_parameters()
                if param.grad is not None
            }

        reference = run_one(slow_all_reduce=False)
        for layer in sharded_layers:
            group = layer._get_fsdp_state()._fsdp_param_group
            self.assertIsNotNone(
                getattr(group, "_zero_copy_runtime", None),
                "AR lifetime test requires the zero-copy runtime",
            )
        for _ in range(3):
            slow = run_one(slow_all_reduce=True)
            for name, expected in reference.items():
                actual = slow[name]
                self.assertFalse(
                    math.isnan(actual),
                    f"NaN in slow-AR grad for {name}",
                )
                self.assertAlmostEqual(
                    actual,
                    expected,
                    delta=max(abs(expected) * 1e-3, 1e-3),
                    msg=(
                        f"zero-copy AR buffer lifetime regression "
                        f"(reduce_dtype={reduce_dtype}): grad sum for {name} "
                        f"differs under slow AR; "
                        f"reference={expected:.4f}, slow={actual:.4f}"
                    ),
                )

    def _run_gradient_accumulation(self, mesh, *, comm_type, enable_zero_copy, inputs):
        """Run HSDP with reduce-scatter-only microbatches and a final all-reduce."""
        gc.collect()
        with mock.patch.dict(
            os.environ,
            {
                "TORCH_MUSA_FSDP2_COMM_TYPE": str(comm_type),
            },
        ):
            torch.manual_seed(42)
            model = nn.Sequential(
                nn.Linear(32, 32),
                MLP(32, dim_multiplier=3),
                MLP(32, dim_multiplier=3),
            ).musa()
            for module in (*model[1:], model):
                fully_shard(module, mesh=mesh, enable_zero_copy=enable_zero_copy)
            optim = torch.optim.Adam(model.parameters(), lr=1e-2)

            parameters = []
            for iteration_inputs in inputs:
                optim.zero_grad()
                for microbatch_idx, inp in enumerate(iteration_inputs):
                    is_last_microbatch = microbatch_idx == len(iteration_inputs) - 1
                    model.set_requires_all_reduce(is_last_microbatch, recurse=True)
                    model(inp).sum().backward()
                optim.step()
                state_dict = get_model_state_dict(
                    model, options=StateDictOptions(full_state_dict=True)
                )
                parameters.append(
                    {name: value.cpu() for name, value in state_dict.items()}
                )

            for module in model.modules():
                if isinstance(module, FSDPModule):
                    group = module._get_fsdp_state()._fsdp_param_group
                    self.assertEqual(
                        getattr(group, "_zero_copy_runtime", None) is not None,
                        enable_zero_copy,
                    )

            return {"parameters": parameters}

    def _run_training(self, mesh, *, comm_type, enable_zero_copy, lazy_hsdp=False):
        gc.collect()
        with mock.patch.dict(
            os.environ,
            {
                "TORCH_MUSA_FSDP2_COMM_TYPE": str(comm_type),
            },
        ):
            torch.manual_seed(42)
            model = init_llama3_model(LLAMA3_TEST_LAYERS, LLAMA3_TEST_SEQ_LEN)
            model.to_empty(device=torch.device("musa", torch.musa.current_device()))
            with torch.no_grad():
                model.init_weights()
            mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.float32
            )
            for module in (*model.layers, model):
                fully_shard(
                    module,
                    mesh=mesh,
                    mp_policy=mp_policy,
                    enable_zero_copy=enable_zero_copy,
                )
            if lazy_hsdp:
                model.set_lazy_hsdp_allreduce(True, recurse=True)
            optim = torch.optim.SGD(model.parameters(), lr=1e-2)

            torch.manual_seed(43 + self.rank)
            losses = []
            for _ in range(10):
                optim.zero_grad()
                tokens = torch.randint(
                    LLAMA3_VOCAB_SIZE,
                    (LLAMA3_TEST_BATCH_SIZE, LLAMA3_TEST_SEQ_LEN + 1),
                    device="musa",
                )
                logits = model(tokens[:, :-1]).float()
                loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].reshape(-1))
                loss.backward()
                optim.step()
                losses.append(loss.detach())

            for module in model.modules():
                if isinstance(module, FSDPModule):
                    group = module._get_fsdp_state()._fsdp_param_group
                    self.assertEqual(
                        getattr(group, "_zero_copy_runtime", None) is not None,
                        enable_zero_copy,
                    )

            parameters = get_model_state_dict(
                model, options=StateDictOptions(full_state_dict=True)
            )
            return torch.stack(losses).cpu(), {
                name: value.cpu() for name, value in parameters.items()
            }


def _register_zero_copy_test_timeouts(test_class):
    """Register the shared timeout for every test defined by ``test_class``."""
    TIMEOUT_OVERRIDE.update(
        {
            name: ZERO_COPY_TEST_TIMEOUT_SECONDS
            for name, value in vars(test_class).items()
            if name.startswith("test_") and callable(value)
        }
    )


_register_zero_copy_test_timeouts(TestZeroCopyFSDPTraining)
