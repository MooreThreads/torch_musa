"""Add deferred HSDP reduction to the FSDP2 root callback."""

from collections import defaultdict

import torch
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    TrainingState,
)


def _root_post_backward_final_callback(self) -> None:
    with torch.profiler.record_function("FSDP::root_post_backward_callback"):
        self._state_ctx.iter_forward_root = None
        lazy_groups_by_pg = defaultdict(list)
        zero_copy_fsdp_enabled = False
        for state in self._state_ctx.all_states:
            state._modules_to_run_forward.clear()
            for fsdp_param_group in reversed(state._fsdp_param_groups):
                if fsdp_param_group._training_state != TrainingState.POST_BACKWARD:
                    fsdp_param_group.post_backward()

                if getattr(fsdp_param_group, "_zero_copy_runtime", None):
                    zero_copy_fsdp_enabled = True
                _partial_grad = fsdp_param_group._partial_reduce_output
                if (
                    getattr(fsdp_param_group, "lazy_hsdp_allreduce", False)
                    and fsdp_param_group.fsdp_params
                    and fsdp_param_group.all_reduce_grads
                    and fsdp_param_group._is_hsdp
                    and _partial_grad is not None
                ):

                    process_group = fsdp_param_group._all_reduce_process_group
                    if process_group is None:
                        raise AssertionError(
                            "Lazy HSDP all-reduce requires an all-reduce process group"
                        )
                    lazy_groups_by_pg[process_group].append(fsdp_param_group)
                fsdp_param_group._training_state = TrainingState.IDLE
            state._training_state = TrainingState.IDLE

        for process_group, groups in lazy_groups_by_pg.items():
            # Coalesced collectives are submitted when the context exits.
            with (
                self._device_handle.stream(self._comm_ctx.all_reduce_stream),
                torch.distributed._coalescing_manager(process_group),
            ):
                for fsdp_param_group in groups:
                    fsdp_param_group.post_backward_final_lazy_hsdp_all_reduce()
            for fsdp_param_group in groups:
                fsdp_param_group.post_backward_final_lazy_hsdp_update_grads()

        if zero_copy_fsdp_enabled:
            current_stream = self._device_handle.current_stream()
            for groups in lazy_groups_by_pg.values():
                for group in groups:
                    event = group._post_reduce_event
                    assert (
                        event is not None
                    ), "zero-copy lazy HSDP update did not record post-reduce event"
                    current_stream.wait_event(event)
                    group._post_reduce_event = None
                    runtime = group._zero_copy_runtime
                    runtime._lazy_postdivide_factor = None

        if self._state_ctx.is_last_backward:
            for state in self._state_ctx.all_states:
                for fsdp_param_group in state._fsdp_param_groups:
                    fsdp_param_group.finalize_backward()
                    runtime = getattr(fsdp_param_group, "_zero_copy_runtime", None)
                    if runtime is not None and runtime._all_gather_event is not None:
                        # Backward prefetch may cross microbatch boundaries, leaving an
                        # unconsumed zero-copy all-gather that finalize_backward() cannot see.
                        # Drain it and release the full parameters before the optimizer step
                        # so the next forward gathers updated weights.
                        runtime.wait_for_unshard()
                        runtime.reshard(release=True)
            self._comm_ctx.post_forward_order.clear()
        # `reduce_scatter_state` owns the most recent reduce-scatter input and keeps its
        # storage alive until the next ParamGroup's `post_backward()`. For non-pipeline
        # gradient accumulation that runs reduce-scatter for every microbatch, retaining
        # this state can pin the memory block throughout the next microbatch's forward and
        # part of its backward. Wait for the reduce-scatter event and release the reference
        # at every final callback so that the next microbatch can reuse the block earlier.
        for rs_state in self._comm_ctx.reduce_scatter_states:
            if rs_state.event is not None:
                self._device_handle.current_stream().wait_event(rs_state.event)
        self._comm_ctx.reduce_scatter_states.clear()
        self._state_ctx.post_backward_final_callback_queued = False

        if manager := getattr(self._comm_ctx, "bucket_manager", None):
            manager.release_retired()


def _apply_fsdp_state_patch():
    (
        torch.distributed.fsdp._fully_shard._fsdp_state.FSDPState._root_post_backward_final_callback
    ) = _root_post_backward_final_callback
