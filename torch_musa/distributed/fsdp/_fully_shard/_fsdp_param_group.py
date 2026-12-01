# pylint: disable=all
"""Deferred HSDP all-reduce integration for FSDP2 parameter groups."""
import logging
import os
from typing import Any

import torch
from torch.profiler import record_function
from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
    foreach_reduce,
)
from torch.distributed.fsdp._fully_shard._fsdp_common import (
    DDPMeshInfo,
    FSDPMeshInfo,
    TrainingState,
    _get_dim0_padded_size,
)
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam
from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
    AllReduceState,
    ReduceScatterState,
)

from ._fsdp_collectives import (
    lazy_hsdp_all_reduce,
    lazy_hsdp_update_grads,
)

logger = logging.getLogger("torch.distributed.fsdp.fully_shard")


def post_backward(self, *unused: Any):
    """Dispatch post-backward reduction to zero-copy or native FSDP2."""
    if (runtime := getattr(self, "_zero_copy_runtime", None)) is not None:
        runtime.post_backward()
        return
    # This follows the PyTorch 2.13 post-backward lifecycle for every FSDP
    # parameter group. Lazy HSDP only changes whether the HSDP all-reduce is
    # issued here or deferred to the root callback.
    is_partial_group_backward = (
        len(self.modules) > 1
        and self._training_state == TrainingState.FORWARD
    )
    self._training_state = TrainingState.POST_BACKWARD
    with record_function(self._with_fqn("FSDP::post_backward_accumulate")):
        for fsdp_param in self.fsdp_params:
            fsdp_param.accumulate_unsharded_grad_if_needed()
    with record_function(self._with_fqn("FSDP::post_backward_reshard")):
        if not self.reduce_grads:
            if self.reshard_after_backward:
                self.reshard()
            for fsdp_param in self.fsdp_params:
                fsdp_param.to_accumulated_grad_if_needed()
            return
        # Save the autograd-computed gradients before resharding to only
        # access the unsharded parameters when their data is present
        fsdp_params_with_grad: list[FSDPParam] = []
        unsharded_grads: list[torch.Tensor] = []
        for fsdp_param in self.fsdp_params:
            if not hasattr(fsdp_param, "_unsharded_param"):
                continue
            # May have an accumulated gradient of the reduce dtype if the
            # previous backward did not reduce-scatter
            if fsdp_param.unsharded_accumulated_grad is not None:
                fsdp_params_with_grad.append(fsdp_param)
                unsharded_grads.append(fsdp_param.unsharded_accumulated_grad_data)
                fsdp_param.unsharded_accumulated_grad = None
            elif fsdp_param.unsharded_param.grad is not None:
                fsdp_params_with_grad.append(fsdp_param)
                unsharded_grads.append(fsdp_param.unsharded_grad_data)
                fsdp_param.unsharded_param.grad = None
            elif (
                self.reduce_scatter_unused_params
                and fsdp_param.unsharded_param.requires_grad
            ):
                fsdp_params_with_grad.append(fsdp_param)
                unsharded_grads.append(fsdp_param.unsharded_zero_grad_data)
        if (
            fsdp_params_with_grad
            and len(self.modules) > 1
            and self._is_hsdp
            and getattr(self, "lazy_hsdp_allreduce", False)
        ):
            # Partial backwards must accumulate into the same flat HSDP layout.
            grads_by_param = dict(zip(fsdp_params_with_grad, unsharded_grads))
            fsdp_params_with_grad = [
                param for param in self.fsdp_params if param.sharded_param.requires_grad
            ]
            unsharded_grads = [
                grads_by_param[param]
                if param in grads_by_param
                else param.unsharded_zero_grad_data.to(unsharded_grads[0].dtype)
                for param in fsdp_params_with_grad
            ]
        if self.reshard_after_backward:
            self.reshard()

    max_input_buffers = self.comm_ctx.reduce_scatter_max_input_buffers
    states = self.comm_ctx.reduce_scatter_states
    if (
        self._param_group_index == self._num_param_groups - 1
        and len(states) >= max_input_buffers
    ):
        with record_function(f"FSDP::post_backward_rs_wait ({self._module_fqn})"):
            while len(states) >= max_input_buffers:
                oldest = states.pop(0)
                if oldest.event is not None:
                    self.device_handle.current_stream().wait_event(oldest.event)
                del oldest
    if len(fsdp_params_with_grad) == 0:
        return

    with record_function(self._with_fqn("FSDP::post_backward_reduce")):
        all_reduce_pg = (
            self._all_reduce_process_group
            if isinstance(self.mesh_info, DDPMeshInfo)
            else None
        )
        all_reduce_stream: torch.musa.Stream
        if all_reduce_pg is None and self._all_reduce_hook_stream is not None:
            # this means the native HSDP is not enabled,
            # but user may want to have a custom HSDP setup
            if self._all_reduce_hook is None:
                raise AssertionError(
                    "all reduce hook stream is specified but hook itself is missing."
                )
            all_reduce_stream = self._all_reduce_hook_stream
        else:
            all_reduce_stream = self.comm_ctx.all_reduce_stream
        lazy_hsdp_allreduce = (
            getattr(self, "lazy_hsdp_allreduce", False)
            and all_reduce_pg is not None
            and self.all_reduce_grads
        )
        if lazy_hsdp_allreduce:
            logger.debug("Setting up lazy HSDP all-reduce in post_backward")
            self.all_reduce_stream = all_reduce_stream
            self.fsdp_params_with_grad = fsdp_params_with_grad
            world_size = self._reduce_scatter_process_group.size()
            self.padded_unsharded_sizes = tuple(
                _get_dim0_padded_size(grad.size(), world_size) for grad in unsharded_grads
            )
        all_reduce_grads = (
            self.all_reduce_grads
            and not getattr(self, "lazy_hsdp_allreduce", False)
        )
        self._wait_for_post_backward()
        (
            reduce_scatter_input,
            reduce_scatter_event,
            post_reduce_stream,
            self._post_reduce_event,
            all_reduce_input,
            all_reduce_event,
            self._partial_reduce_output,
        ) = foreach_reduce(
            fsdp_params_with_grad,
            unsharded_grads,
            (
                self._reduce_scatter_process_group
                if isinstance(self.mesh_info, FSDPMeshInfo)
                else None
            ),
            self.comm_ctx.reduce_scatter_stream,
            self._reduce_scatter_comm,
            self._orig_dtype,
            self._reduce_dtype,
            self.device,
            self.gradient_divide_factor,
            all_reduce_pg,
            all_reduce_stream,
            all_reduce_grads,
            self._partial_reduce_output,
            self._all_reduce_hook,
            self.force_sum_reduction_for_comms,
        )
        self.comm_ctx._last_post_reduce_events[post_reduce_stream] = (
            self._post_reduce_event
        )
        self.comm_ctx.reduce_scatter_states.append(
            ReduceScatterState(reduce_scatter_input, reduce_scatter_event)
        )
        if is_partial_group_backward:
            self.device_handle.current_stream().wait_event(self._post_reduce_event)
        if all_reduce_input is not None and not getattr(self, "lazy_hsdp_allreduce", False):
            if self.device.type != "cpu":
                if all_reduce_event is None:
                    raise AssertionError(
                        "Expected all_reduce_event to be set for non-CPU device"
                    )
            self._all_reduce_state = AllReduceState(all_reduce_input, all_reduce_event)

def post_backward_final_lazy_hsdp_all_reduce(self):
    """
    Execute the lazy HSDP all-reduce after all backwards operations are done, 
    instead of executing the all-reduce in each module's `post_backward`.
    Aim to reduce the bubble between the backwards.
    1. This function is called in the root FSDP's `_root_post_backward_final_callback`.
    2. It assumes all FSDPParamGroups with lazy HSDP all-reduce have already
        finished their reduce-scatter operations and have their
        `_partial_reduce_output` ready.
    3. It performs the all-reduce on the saved `_partial_reduce_output` and
        resets the `_partial_reduce_output` to None.
    4. It saves the all-reduce state in `_all_reduce_state` to keep the
        all-reduce input alive until the end of backward.
    """
    if (runtime := getattr(self, "_zero_copy_runtime", None)) is not None:
        runtime.lazy_hsdp_all_reduce()
        return
    assert (self._partial_reduce_output is not None), (
        "HSDP all-reduce called without reduce-scatter output."
    )
    assert (len(self.fsdp_params_with_grad) != 0), (
        "HSDP all-reduce called without FSDP params with gradients."
    )

    reduce_output = self._partial_reduce_output
    
    all_reduce_group = self._all_reduce_process_group if self._is_hsdp else None
    reduce_dtype = self._reduce_dtype or self.fsdp_params_with_grad[0]._unsharded_param.dtype

    (
        all_reduce_input,
        all_reduce_event,
        self.postdivide_factor
    ) = lazy_hsdp_all_reduce(
        self._reduce_scatter_process_group,
        self.comm_ctx.reduce_scatter_stream,
        reduce_dtype,
        self.device,
        self.gradient_divide_factor,
        all_reduce_group,
        self.all_reduce_stream,
        reduce_output,
        self.force_sum_reduction_for_comms,
    )

    if all_reduce_input is not None:
        assert all_reduce_event is not None
        self._all_reduce_state = AllReduceState(all_reduce_input, all_reduce_event)

def post_backward_final_lazy_hsdp_update_grads(self):
    """Write deferred HSDP all-reduce results into sharded gradients."""
    if (runtime := getattr(self, "_zero_copy_runtime", None)) is not None:
        runtime.lazy_hsdp_update_grads()
        return
    self._partial_reduce_output = None

    post_reduce_event = lazy_hsdp_update_grads(
        self.fsdp_params_with_grad,
        self._reduce_scatter_process_group,
        self.comm_ctx.reduce_scatter_stream,
        self._orig_dtype,
        self.device,
        self.postdivide_factor,
        self.all_reduce_stream,
        self._all_reduce_state.all_reduce_input,
        self._all_reduce_hook,
        self.padded_unsharded_sizes,
    )
    self._post_reduce_event = post_reduce_event
    if post_reduce_event is not None:
        self.comm_ctx._last_post_reduce_events[self.all_reduce_stream] = (
            post_reduce_event
        )


def _apply_fsdp_param_group_patch():
    """Install lazy HSDP dispatch methods on PyTorch FSDPParamGroup."""
    (torch.distributed.fsdp._fully_shard._fsdp_param_group.FSDPParamGroup
    .post_backward) = post_backward
    (torch.distributed.fsdp._fully_shard._fsdp_param_group.FSDPParamGroup.
    post_backward_final_lazy_hsdp_all_reduce ) = post_backward_final_lazy_hsdp_all_reduce
    (torch.distributed.fsdp._fully_shard._fsdp_param_group.FSDPParamGroup.
    post_backward_final_lazy_hsdp_update_grads ) = post_backward_final_lazy_hsdp_update_grads
