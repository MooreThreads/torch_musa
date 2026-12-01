"""Zero-copy FSDP state dict and distributed checkpoint tests."""

# pylint: disable=invalid-name,missing-function-docstring,protected-access

import os
from pathlib import Path
from unittest import mock

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.planner_helpers import (
    _create_chunk_list,
    _create_write_items,
)
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
    get_state_dict,
    set_model_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.staging import BlockingAsyncStager
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.common_fsdp import MLP
from torch.testing._internal.distributed.checkpoint_utils import with_temp_dir


from torch_musa.testing.common_fsdp import FSDPTest, skip_if_lt_x_gpu


@skip_if_lt_x_gpu(4)
class TestZeroCopyFSDPStateDictAndDCP(FSDPTest):
    """Test zero-copy FSDP2 state dicts and distributed checkpoint save/load.

    Cover state-dict lifecycle, uneven shard metadata, standard FSDP2
    interoperability, and model/optimizer restore with continued training
    across FSDP, HSDP, and TP layouts.
    """

    @property
    def world_size(self):
        return 8 if self._testMethodName == "test_state_dict_cross_layout" else 4

    def setUp(self):
        env = mock.patch.dict(
            os.environ,
            {
                "TORCH_MUSA_FSDP2_COMM_TYPE": "0",
                "TORCH_MUSA_FSDP2_OVERLAP_LEVEL": "0",
            },
        )
        env.start()
        self.addCleanup(env.stop)
        super().setUp()

    def _meshes(self, tp=True, hsdp=False):
        if not tp:
            return self._device_mesh_plan(hybrid_shard=hsdp), None
        shape = (2, self.world_size // 4, 2) if hsdp else (self.world_size // 2, 2)
        names = ("replica", "dp", "tp") if hsdp else ("dp", "tp")
        mesh = init_device_mesh("musa", shape, mesh_dim_names=names)
        return (mesh["replica", "dp"] if hsdp else mesh["dp"]), mesh["tp"]

    def _make_model(
        self,
        meshes,
        *,
        enable_zero_copy=True,
        seed=42,
        dim=5,
        meta=False,
        nested=False,
        reshard=None,
        param_dtype=None,
        tied=False,
        with_reference=False,
    ):
        torch.manual_seed(seed)
        device = "meta" if meta else "musa"
        model = (
            torch.nn.Sequential(
                MLP(dim, device=device, dim_multiplier=3, with_buffer=True),
                MLP(dim, device=device, dim_multiplier=3),
            )
            if nested
            else MLP(dim, device=device, dim_multiplier=3, with_buffer=True)
        )
        if tied:
            model.alias = torch.nn.Module()
            model.alias.register_parameter("bias", model.out_proj.bias)
        reference = (
            None
            if meta or not with_reference
            else {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        )
        dp_mesh, tp_mesh = meshes
        if tp_mesh is not None:
            prefixes = ("0.", "1.") if nested else ("",)
            plan = {}
            for prefix in prefixes:
                plan[prefix + "in_proj"] = ColwiseParallel(use_local_output=False)
                plan[prefix + "out_proj"] = RowwiseParallel()
            parallelize_module(model, tp_mesh, plan)
        mp_policy = MixedPrecisionPolicy(
            param_dtype=param_dtype, reduce_dtype=torch.float32
        )
        if nested:
            for module in model:
                fully_shard(
                    module,
                    mesh=dp_mesh,
                    enable_zero_copy=enable_zero_copy,
                    reshard_after_forward=reshard,
                    mp_policy=mp_policy,
                )
        fully_shard(
            model,
            mesh=dp_mesh,
            enable_zero_copy=enable_zero_copy,
            reshard_after_forward=reshard,
            mp_policy=mp_policy,
        )
        return model, reference

    def _assert_runtime(self, model, zero_copy):
        for module in model.modules():
            if hasattr(module, "_get_fsdp_state"):
                group = module._get_fsdp_state()._fsdp_param_group
                if group is not None:
                    self.assertEqual(
                        getattr(group, "_zero_copy_runtime", None) is not None,
                        zero_copy,
                    )

    def _assert_shards(self, model, reference):
        state = model.state_dict()
        self.assertEqual(set(state), set(reference))
        for name, value in state.items():
            if not isinstance(value, DTensor):
                self.assertEqual(value.cpu(), reference[name])
                continue
            chunks = _create_chunk_list(value)
            writes = _create_write_items(name, value)
            self.assertEqual(value.shape, reference[name].shape)
            self.assertEqual(value.dtype, reference[name].dtype)
            self.assertEqual(value.stride(), reference[name].stride())
            local = value.to_local()
            if not local.numel():
                if hasattr(value, "_uneven_bucket_layout"):
                    self.assertEqual(chunks, [])
                    self.assertEqual(writes, [])
                continue
            self.assertEqual(len(chunks), 1)
            self.assertEqual(len(writes), 1)
            chunk = chunks[0]
            self.assertEqual(chunk.sizes, local.shape)
            slices = tuple(
                slice(offset, offset + size)
                for offset, size in zip(chunk.offsets, chunk.sizes)
            )
            self.assertEqual(local.cpu(), reference[name][slices])
            self.assertEqual(
                local.data_ptr(), model.get_parameter(name).to_local().data_ptr()
            )
            self.assertEqual(writes[0].index.fqn, name)
            self.assertEqual(writes[0].index.offset, chunk.offsets)
            self.assertEqual(writes[0].tensor_data.chunk, chunk)
            self.assertEqual(writes[0].tensor_data.size, reference[name].shape)
            self.assertEqual(
                writes[0].tensor_data.properties.dtype, reference[name].dtype
            )
        for module in model.modules():
            if not hasattr(module, "_get_fsdp_state"):
                continue
            group = module._get_fsdp_state()._fsdp_param_group
            runtime = getattr(group, "_zero_copy_runtime", None)
            if runtime is None:
                continue
            self.assertTrue(group.is_sharded)
            for param, layout in zip(runtime.fsdp_params, runtime.layout.param_layouts):
                self.assertEqual(param.sharded_state, ShardedState.SHARDED)
                info = param._module_info
                self.assertIs(
                    getattr(info.module, info.param_name), param.sharded_param
                )
                for shared_module, name in zip(
                    info.shared_modules, info.shared_param_names
                ):
                    self.assertIs(getattr(shared_module, name), param.sharded_param)
                local = param.sharded_param.to_local()
                self.assertEqual(local.stride(), layout.local_stride)
                if local.numel():
                    bucket_view = runtime.local_master_bucket.narrow(
                        0, layout.local_bucket_offset, layout.local_numel
                    )
                    self.assertEqual(local.data_ptr(), bucket_view.data_ptr())
        return state

    def _assert_full(self, model, reference):
        full = get_model_state_dict(
            model, options=StateDictOptions(full_state_dict=True)
        )
        self.assertEqual({name: value.cpu() for name, value in full.items()}, reference)

    def _step(self, model, optimizer, step=0):
        optimizer.zero_grad(set_to_none=True)
        inputs = (
            torch.arange(10, device="musa", dtype=torch.float32).view(2, 5) / 10
            + step / 10
        )
        loss = model(inputs).float().square().mean()
        loss.backward()
        optimizer.step()
        return loss.detach()

    def test_tp_placements_and_cached_state_dict(self):
        """Check TP placements, shard metadata, and live cached state dict views."""
        meshes = self._meshes()
        tp_size = meshes[1].size()
        for dim in (4, 5, 9):
            model, reference = self._make_model(meshes, dim=dim, with_reference=True)
            cached = self._assert_shards(model, reference)
            for name, value in cached.items():
                if not isinstance(value, DTensor):
                    continue
                if name.startswith("in_proj"):
                    expected = (_StridedShard(0, split_factor=tp_size), Shard(0))
                elif name.endswith("weight"):
                    expected = (Shard(0), Shard(1))
                else:
                    expected = (Shard(0), Replicate())
                self.assertEqual(value.placements, expected)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                model(torch.ones(2, dim, device="musa")).sum().backward()
                optimizer.step()
                current = model.state_dict()
                for name, value in cached.items():
                    if not isinstance(value, DTensor):
                        continue
                    local = value.to_local()
                    if local.numel():
                        current_local = current[name].to_local()
                        self.assertEqual(local.data_ptr(), current_local.data_ptr())
                        self.assertEqual(local, current_local)
            self._assert_runtime(model, True)

    @skip_if_lt_x_gpu(8)
    @with_temp_dir
    def test_state_dict_cross_layout(self):
        """Verify full/sharded standard/zero-copy loads and DCP training resumes."""
        for tp, hsdp in ((False, False), (False, True), (True, False), (True, True)):
            meshes = self._meshes(tp=tp, hsdp=hsdp)
            checkpoint_dir = Path(self.temp_dir) / f"tp_{tp}_hsdp_{hsdp}"
            for source_zero in (False, True):
                source, reference = self._make_model(
                    meshes, enable_zero_copy=source_zero, with_reference=True
                )
                self.run_subtests(
                    {"cpu": [False, True], "full_state_dict": [False, True]},
                    self._test_load_state_dict_cross_layout,
                    meshes,
                    source,
                    reference,
                    source_zero,
                )
                for full_state_dict, broadcast in (
                    (False, False),
                    (True, False),
                    (True, True),
                ):
                    source, _ = self._make_model(meshes, enable_zero_copy=source_zero)
                    target, _ = self._make_model(
                        meshes, enable_zero_copy=not source_zero, seed=123
                    )
                    if broadcast:
                        # Exercise containers whose FSDP roots are children.
                        source = torch.nn.Sequential(source)
                        target = torch.nn.Sequential(target)
                    self._checkpoint_round_trip(
                        source,
                        target,
                        checkpoint_dir
                        / f"{source_zero}_full_{full_state_dict}_broadcast_{broadcast}",
                        full_state_dict=full_state_dict,
                        broadcast=broadcast,
                    )
                    self._assert_runtime(source, source_zero)
                    self._assert_runtime(target, not source_zero)

    def test_state_dict_lifecycle(self):
        """Check exports during training preserve results and keep_vars identity."""
        meshes = self._meshes(tp=False, hsdp=True)
        options = StateDictOptions(full_state_dict=True)
        for reshard_forward in (False, True):
            for reshard_backward in (False, True):
                model, reference = self._make_model(
                    meshes, reshard=reshard_forward, with_reference=True
                )
                native, _ = self._make_model(
                    meshes, enable_zero_copy=False, reshard=reshard_forward
                )
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                native_optimizer = torch.optim.SGD(native.parameters(), lr=0.01)
                group = model._get_fsdp_state()._fsdp_param_group
                self.assertIsNone(getattr(group, "_zero_copy_runtime", None))
                self._assert_shards(model, reference)
                self.assertIsNotNone(group._zero_copy_runtime)
                inputs = torch.ones(2, 5, device="musa")
                with torch.no_grad():
                    self.assertEqual(model(inputs), native(inputs))
                self.assertEqual(group.is_sharded, reshard_forward)
                self._assert_shards(model, reference)

                model.set_reshard_after_backward(reshard_backward)
                native.set_reshard_after_backward(reshard_backward)
                loss = model(inputs).sum()
                native_loss = native(inputs).sum()
                self.assertEqual(loss, native_loss)
                self._assert_full(model, reference)
                self._assert_shards(model, reference)
                loss.backward()
                native_loss.backward()
                self.assertEqual(group.is_sharded, reshard_backward)
                self._assert_full(model, reference)
                self._assert_shards(model, reference)
                # Repeated exports must keep the bucket bindings valid.
                self._assert_shards(model, reference)
                self._assert_full(native, reference)
                optimizer.step()
                native_optimizer.step()
                self.assertEqual(
                    get_model_state_dict(model, options=options),
                    get_model_state_dict(native, options=options),
                )
                state = model.state_dict(keep_vars=True)
                for name, parameter in model.named_parameters():
                    self.assertIs(state[name], parameter)

    def test_state_dict_repairs_released_full_views(self):
        """Restore bucket shards when user save hooks unshard and then reshard."""
        model = torch.nn.Linear(7, 11, bias=False, device="musa")
        reference = model.weight.detach().cpu().clone()
        fully_shard(
            model,
            mesh=self._meshes(tp=False)[0],
            enable_zero_copy=True,
            reshard_after_forward=True,
        )
        full_values = []

        def inspect_full_weight(module, _prefix, _keep_vars):
            module.unshard()
            self.assertEqual(module.weight.cpu(), reference)

        def restore_shards(module, state_dict, prefix, _metadata):
            full_values.append(state_dict[prefix + "weight"])
            module.reshard()

        model.register_state_dict_pre_hook(inspect_full_weight)
        model.register_state_dict_post_hook(restore_shards)
        state = model.state_dict()
        value = state["weight"]
        self.assertIsInstance(value, DTensor)
        self.assertIsNot(value, full_values[0])
        self.assertEqual(full_values[0].untyped_storage().nbytes(), 0)
        local = value.to_local()
        chunk = _create_chunk_list(value)[0]
        begin = chunk.offsets[0]
        self.assertEqual(local.cpu(), reference[begin : begin + local.shape[0]])
        self.assertEqual(local.data_ptr(), model.weight.to_local().data_ptr())
        self.assertEqual(
            _create_write_items("weight", value)[0].tensor_data.chunk, chunk
        )
        self.assertTrue(model._get_fsdp_state()._fsdp_param_group.is_sharded)

    def test_state_dict_metadata_for_aliases_and_prefixes(self):
        """Preserve uneven metadata for shared aliases and noncanonical prefixes."""
        model, reference = self._make_model(
            self._meshes(tp=False, hsdp=True), tied=True, with_reference=True
        )
        expected = self._assert_shards(model, reference)
        for module, prefix, original_prefix in (
            (model, "checkpoint.", ""),
            (model.alias, "", "alias."),
        ):
            state = module.state_dict(prefix=prefix)
            for key, value in state.items():
                if not isinstance(value, DTensor):
                    continue
                original = expected[original_prefix + key[len(prefix) :]]
                self.assertEqual(
                    value._uneven_global_offsets, original._uneven_global_offsets
                )
                self.assertEqual(
                    _create_chunk_list(value), _create_chunk_list(original)
                )
                self.assertEqual(value.to_local(), original.to_local())
                if value.to_local().numel():
                    self.assertEqual(
                        value.to_local().data_ptr(), original.to_local().data_ptr()
                    )

    def test_uneven_checkpoint_metadata(self):
        """Check uneven/empty shard metadata covers each parameter exactly once."""
        meshes = self._meshes(tp=False, hsdp=True)
        model, reference = self._make_model(meshes, with_reference=True)
        state = self._assert_shards(model, reference)
        runtime = model._get_fsdp_state()._fsdp_param_group._zero_copy_runtime
        observations = []
        for param, layout in zip(runtime.fsdp_params, runtime.layout.param_layouts):
            name = param._param_fqn
            if layout.local_numel:
                chunk = _create_chunk_list(state[name])[0]
                self.assertEqual(
                    chunk.offsets,
                    (layout.global_dim0_offset,) + (0,) * (state[name].ndim - 1),
                )
                self.assertEqual(chunk.sizes, layout.local_size)
            observations.append((name, layout.global_dim0_offset, layout.local_size[0]))
        shards = [None] * runtime.layout.world_size
        dist.all_gather_object(
            shards, observations, group=runtime.group._all_gather_process_group
        )
        self.assertTrue(any(rows == 0 for shard in shards for _, _, rows in shard))
        for name, _ in model.named_parameters():
            intervals = sorted(
                (offset, offset + rows)
                for shard in shards
                for key, offset, rows in shard
                if key == name and rows
            )
            cursor = 0
            for begin, end in intervals:
                self.assertEqual(begin, cursor)
                cursor = end
            self.assertEqual(cursor, reference[name].shape[0])

    def _test_load_state_dict_cross_layout(
        self, meshes, source, reference, source_zero, cpu, full_state_dict
    ):
        state = get_model_state_dict(
            source,
            options=StateDictOptions(
                full_state_dict=full_state_dict,
                cpu_offload=cpu and not full_state_dict,
            ),
        )
        if full_state_dict:
            self.assertTrue(
                all(not isinstance(value, DTensor) for value in state.values())
            )
            self.assertEqual(
                {name: value.cpu() for name, value in state.items()}, reference
            )
            if cpu:
                # Keep full CPU tensors on every rank for direct loading.
                state = {name: value.cpu() for name, value in state.items()}
        original = {
            name: (
                value.to_local().clone()
                if isinstance(value, DTensor)
                else value.clone()
            )
            for name, value in state.items()
        }
        for initialized in (False, True):
            target, _ = self._make_model(
                meshes, enable_zero_copy=not source_zero, seed=123
            )
            identities = [id(param) for param in target.parameters()]
            if initialized:
                target.state_dict()
            result = target.load_state_dict(state)
            self.assertEqual(result.missing_keys, [])
            self.assertEqual(result.unexpected_keys, [])
            self.assertEqual([id(param) for param in target.parameters()], identities)
            self._assert_full(target, reference)
            self._assert_runtime(target, not source_zero)
            for name, value in state.items():
                local = value.to_local() if isinstance(value, DTensor) else value
                self.assertEqual(local, original[name])

    def test_nested_full_model_state_dict(self):
        """Check full state dict export and broadcast restore for nested FSDP modules."""
        meshes = self._meshes()
        source, reference = self._make_model(meshes, nested=True, with_reference=True)
        full = get_model_state_dict(
            source,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        target, _ = self._make_model(meshes, seed=123, nested=True)
        set_model_state_dict(
            target,
            full,
            options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
        )
        self._assert_full(target, reference)

    def test_partial_state_dict_load(self):
        """Check partial loads with strict=False and unexpected keys with strict=True."""
        meshes = self._meshes()
        for zero in (False, True):
            source, reference = self._make_model(
                meshes, enable_zero_copy=not zero, with_reference=True
            )
            target, _ = self._make_model(meshes, enable_zero_copy=zero, seed=321)
            state = source.state_dict()
            for key, value in state.items():
                result = target.load_state_dict({key: value}, strict=False)
                self.assertEqual(set(result.missing_keys), set(state) - {key})
            self._assert_full(target, reference)
            with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
                target.load_state_dict({**state, "unexpected": torch.ones(1)})

    def test_shared_parameter_load(self):
        """Check loading preserves shared parameter values and object identity."""
        meshes = self._meshes(tp=False, hsdp=True)
        source, reference = self._make_model(meshes, tied=True, with_reference=True)
        state = self._assert_shards(source, reference)
        for initialized in (False, True):
            target, _ = self._make_model(meshes, seed=123, tied=True)
            if initialized:
                target.state_dict()
            else:
                self.assertIsNone(target._get_fsdp_state()._is_root)
            target.load_state_dict(state)
            self.assertIs(target.alias.bias, target.out_proj.bias)
            self._assert_full(target, reference)
            self._assert_shards(target, reference)

    def test_meta_assign_load(self):
        """Check assign=True materializes meta parameters before lazy initialization."""
        for tp in (False, True):
            meshes = self._meshes(tp)
            for source_zero in (False, True):
                source, reference = self._make_model(
                    meshes, enable_zero_copy=source_zero, with_reference=True
                )
                target, _ = self._make_model(
                    meshes, enable_zero_copy=not source_zero, meta=True
                )
                target.load_state_dict(source.state_dict(), assign=True)
                self.assertIsNone(target._get_fsdp_state()._is_root)
                self.assertTrue(
                    all(not parameter.is_meta for parameter in target.parameters())
                )
                self._assert_full(target, reference)
                self._assert_shards(target, reference)
                self._assert_runtime(target, not source_zero)

    def test_load_state_dict_error_propagation(self):
        """Propagate rank-local load errors to every rank."""
        meshes = self._meshes()
        for source_zero in (False, True):
            source, _ = self._make_model(meshes, enable_zero_copy=source_zero)
            target, _ = self._make_model(meshes, enable_zero_copy=not source_zero)
            for bad_shape in (False, True):
                state = dict(source.state_dict())
                if self.rank == 0:
                    if bad_shape:
                        state["in_proj.weight"] = torch.empty(1, 1, device="musa")
                    else:
                        del state["in_proj.weight"]
                        del state["in_proj.bias"]
                with self.assertRaisesRegex(RuntimeError, "FSDP state-dict layout"):
                    target.load_state_dict(state)

    def _checkpoint_round_trip(
        self, source, target, checkpoint, *, full_state_dict=False, broadcast=False
    ):
        source_optimizer = torch.optim.AdamW(
            source.parameters(), lr=0.01, foreach=False
        )
        target_optimizer = torch.optim.AdamW(
            target.parameters(), lr=0.01, foreach=False
        )
        self._step(source, source_optimizer)
        save_options = StateDictOptions(
            full_state_dict=full_state_dict, cpu_offload=broadcast
        )
        state, optim = get_state_dict(source, source_optimizer, options=save_options)
        if broadcast and self.rank != 0:
            self.assertEqual(state, {})
            self.assertEqual(optim, {})
        elif full_state_dict:
            self.assertTrue(
                all(not isinstance(value, DTensor) for value in state.values())
            )
        dcp.save({"model": state, "optimizer": optim}, checkpoint_id=checkpoint)
        loaded_state, loaded_optim = get_state_dict(
            target, target_optimizer, options=save_options
        )
        dcp.load(
            {"model": loaded_state, "optimizer": loaded_optim}, checkpoint_id=checkpoint
        )
        set_state_dict(
            target,
            target_optimizer,
            model_state_dict=loaded_state,
            optim_state_dict=loaded_optim,
            options=StateDictOptions(
                full_state_dict=full_state_dict, broadcast_from_rank0=broadcast
            ),
        )
        options = StateDictOptions(full_state_dict=True)
        expected, expected_optim = get_state_dict(
            source, source_optimizer, options=options
        )
        actual, actual_optim = get_state_dict(target, target_optimizer, options=options)
        self.assertEqual(actual, expected, rtol=0, atol=0)
        self.assertEqual(actual_optim, expected_optim, rtol=0, atol=0)
        self.assertEqual(
            self._step(source, source_optimizer, 1),
            self._step(target, target_optimizer, 1),
        )
        self.assertEqual(
            get_state_dict(source, source_optimizer, options=options),
            get_state_dict(target, target_optimizer, options=options),
        )
        return target_optimizer

    @with_temp_dir
    def test_dcp_mixed_precision_round_trip(self):
        """Check BF16 training, FP32 checkpoints, and dense reads after re-saving."""
        meshes = self._meshes(tp=False, hsdp=True)
        source, reference = self._make_model(
            meshes, param_dtype=torch.bfloat16, with_reference=True
        )
        target, _ = self._make_model(meshes, seed=123, param_dtype=torch.bfloat16)
        self._assert_shards(source, reference)
        optimizer = self._checkpoint_round_trip(
            source, target, Path(self.temp_dir) / "mixed_precision"
        )
        full, full_optim = get_state_dict(
            target, optimizer, options=StateDictOptions(full_state_dict=True)
        )
        expected = {name: value.cpu() for name, value in full.items()}
        for name, value in expected.items():
            self.assertEqual(value.dtype, reference[name].dtype)
        self._assert_shards(target, expected)
        expected_optim = {
            name: {key: value.cpu() for key, value in values.items()}
            for name, values in full_optim["state"].items()
        }
        state, optim = get_state_dict(target, optimizer)
        checkpoint = Path(self.temp_dir) / "restored"
        dcp.save({"model": state, "optimizer": optim}, checkpoint_id=checkpoint)
        plain = {
            name: torch.full_like(value, float("nan"))
            for name, value in expected.items()
        }
        plain_optim = {
            name: {
                key: torch.full_like(value, float("nan"))
                for key, value in values.items()
            }
            for name, values in expected_optim.items()
        }
        dcp.load(
            {"model": plain, "optimizer": {"state": plain_optim}},
            checkpoint_id=checkpoint,
        )
        self.assertEqual(plain, expected)
        self.assertEqual(plain_optim, expected_optim)

    @with_temp_dir
    def test_dcp_async_cpu_staging(self):
        """Check async staging restores standard/zero-copy FSDP with and without TP."""
        cpu_group = dist.new_group(backend="gloo")
        self.addCleanup(dist.destroy_process_group, cpu_group)
        stager = BlockingAsyncStager()
        for tp in (False, True):
            meshes = self._meshes(tp=tp)
            source, reference = self._make_model(meshes, with_reference=True)
            checkpoint = Path(self.temp_dir) / f"async_tp_{tp}"
            dcp.async_save(
                {"model": source.state_dict()},
                checkpoint_id=checkpoint,
                process_group=cpu_group,
                async_stager=stager,
            ).result(timeout=60)
            for enable_zero_copy in (False, True):
                target, _ = self._make_model(
                    meshes, enable_zero_copy=enable_zero_copy, seed=123
                )
                state = target.state_dict()
                dcp.load({"model": state}, checkpoint_id=checkpoint)
                target.load_state_dict(state)
                self._assert_full(target, reference)

    @with_temp_dir
    def test_dcp_reshard_between_fsdp_and_fsdp_tp(self):
        """Check DCP model/optimizer restore and training after adding or removing TP."""
        fsdp_meshes = self._meshes(tp=False)
        tp_meshes = self._meshes()
        for source_tp in (False, True):
            source_meshes = tp_meshes if source_tp else fsdp_meshes
            target_meshes = fsdp_meshes if source_tp else tp_meshes
            source, _ = self._make_model(source_meshes, enable_zero_copy=True)
            target, _ = self._make_model(target_meshes, enable_zero_copy=True, seed=123)
            self._checkpoint_round_trip(
                source, target, Path(self.temp_dir) / f"source_tp_{source_tp}"
            )

    @with_temp_dir
    def test_dcp_reshard_from_fsdp_to_hsdp(self):
        """Check DCP restore and training from FSDP to HSDP with fewer shards."""
        source, _ = self._make_model(self._meshes(tp=False))
        target, _ = self._make_model(self._meshes(tp=False, hsdp=True), seed=123)
        self._checkpoint_round_trip(source, target, Path(self.temp_dir) / "hsdp")
