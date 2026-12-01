# Zero Copy FSDP

## Overview

> **Experimental:** Zero Copy FSDP is under active development. Its APIs,
> communication behavior, and performance characteristics may change.
> It is not yet recommended as the default training path.

Zero Copy FSDP is an experimental, opt-in execution mode for PyTorch FSDP2 on MUSA. It eliminates redundant full-parameter buffers and post-all-gather copies through bucket-backed parameter storage, while preserving the standard FSDP2 programming model and DTensor semantics.

## Benefits

- **Reduced memory footprint.** Eliminates redundant full-parameter buffers, potentially reducing peak device memory depending on bucket padding and shard balance.
- **Lower memory traffic.** Avoids post-all-gather parameter copies by directly exposing parameter views into communication buffers.
- **FSDP2 compatibility.** Preserves standard FSDP2 APIs, DTensor semantics, and checkpointing interfaces, with support for HSDP and tensor parallelism.

Zero Copy FSDP is disabled by default and can be enabled independently for each model root, allowing zero-copy and standard FSDP2 execution to coexist within the same process.

## Design Relationship to Megatron-FSDP

Zero Copy FSDP is inspired by [Megatron-FSDP](https://github.com/NVIDIA/Megatron-LM/blob/main/docs/user-guide/features/megatron_fsdp.md), particularly its bucket-backed parameter storage, non-uniform sharding, and zero-copy communication design.

Rather than porting Megatron-FSDP, Zero Copy FSDP builds on these principles as an independent extension to PyTorch composable FSDP2, with several design distinctions:

- **Native FSDP2 integration.** Zero-copy parameter storage is integrated into the existing FSDP2 execution model, preserving its `fully_shard()` API, per-parameter DTensor semantics, and standard distributed checkpointing (DCP) interfaces.
- **Optimizer-aware layout planning (planned).** Beyond conventional row-wise sharding, the layout planner is designed to accommodate optimizer-specific constraints, including matrix-level atomicity for matrix-based optimizers such as Muon. It jointly considers sharding constraints, padding overhead, and per-rank payload balance to improve memory efficiency and optimizer compatibility.
- **MUSA-optimized communication.** Zero Copy FSDP integrates MUSA symmetric-memory collectives, including variable-count all-gather and reduce-scatter, to support uneven sharding and padding-free communication layouts where available.

These extensions aim to combine the memory efficiency of bucket-backed zero-copy communication with the flexibility of PyTorch FSDP2 and optimizer-aware parameter sharding.

## Supported Features

- [x] **Bucket-backed zero-copy FSDP runtime.** AllGather directly materializes parameters as views into a contiguous full bucket, eliminating per-parameter copy-out.
- [ ] **Optimizer-aware bucket layout planner.** Support optimizer-specific sharding constraints, including matrix-level atomicity for Muon, while optimizing padding overhead and per-rank payload balance. Public interfaces are available; the planner implementation is supplied separately.
- [ ] **Direct backward gradient writes.** Eliminate per-parameter gradient packing into communication buckets while preserving stream synchronization and ReduceScatter ordering.
- [ ] **Outer ZeRO-1 composition.** Support optimizer-state sharding across an outer data-parallel dimension while retaining the inner FSDP2 parameter and gradient bucket layouts.

## Usage

The recommended way to enable Zero Copy FSDP is through an environment variable set before launching training:

```bash
export TORCH_MUSA_ENABLE_ZERO_COPY_FSDP=1
torchrun --nproc_per_node=8 train.py
```

When `enable_zero_copy` is omitted, `fully_shard()` follows the environment setting. The mode can also be explicitly configured per call:

```python
from torch.distributed.fsdp import fully_shard

for module in (*model.layers, model):
    fully_shard(module, mesh=mesh, enable_zero_copy=True)
```

An explicit value overrides the environment default. The setting must be consistent within each model root, but different roots may use different execution modes.

Existing FSDP2 communication settings, including `TORCH_MUSA_FSDP2_COMM_TYPE` and `TORCH_MUSA_FSDP2_OVERLAP_LEVEL`, remain applicable.

If a model root is not eligible for Zero Copy FSDP, execution falls back to standard FSDP2 with a warning.

### Communication and Layout Constraints

Padding-free layouts require variable-count collectives provided by the MUSA symmetric-memory backend. They are therefore supported only with `TORCH_MUSA_FSDP2_COMM_TYPE=1`.

Do not use padding-free layouts with `TORCH_MUSA_FSDP2_COMM_TYPE=0` or `2`, as these communication paths do not support the required all-gather-v and reduce-scatter-v operations.

For computation/communication overlap with `TORCH_MUSA_FSDP2_COMM_TYPE=1` or `2`, the FSDP sharding domain must reside within a single node.

See the [FSDP2 MUSA README](../README.md) for communication backend configuration details.

## Scope

Zero Copy FSDP supports FSDP2 and HSDP with DP `Shard(0)` semantics, including TP-local parameters.

Supported precisions include:

- **Parameter and compute:** FP16, BF16, FP32.
- **Gradient reduction:** BF16, FP32.

CPU offload is not yet supported. Expert parallelism compatibility has not been validated.

## Checkpointing

Model and optimizer checkpointing use the standard PyTorch `state_dict()` and Distributed Checkpoint (DCP) APIs.

Direct sharded checkpoint loading requires unchanged TP/DP meshes. Use DCP to reshard checkpoints across different mesh configurations.

When loading into an initialized model, use `assign=False` to preserve the existing parameter storage layout.