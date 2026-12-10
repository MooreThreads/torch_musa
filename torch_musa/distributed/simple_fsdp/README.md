# SimpleFSDP joint-step runtime

SimpleFSDP is an **experimental** feature.

The supported training path is:

```text
apply_simple_fsdp
  -> compile_simple_fsdp_step
    -> forward/loss/backward FX trace
    -> foundational memory and collective passes
    -> joint manual bucketing and prefetch
    -> process-group low-contention communication and optional dense overlap
    -> full_inductor_compilation_pass
       -> regional_inductor -> PyTorch standalone_compile
  -> step.forward_backward_step -> accumulate parameter gradients
```

The caller owns optimizer.step(), zero_grad(), and loss normalization. The
runtime returns detached local loss; do not call backward() on it again.
Omitting example inputs defers compilation to first execution. Explicit
example inputs compile without updating gradients. `step(...)` is an alias
for `forward_backward_step()`. For explicit teardown, the optional `close()`
method drains pending AO sources, drops the step's graph references, and prevents
further execution. The AO source queue is currently process-wide.

The supported target is PyTorch 2.13.

## Public API

Import user-facing interfaces from `torch_musa.distributed.simple_fsdp`:

| Interface | Usage |
| ------ | ------ |
| `apply_simple_fsdp`, `SimpleFSDPConfig`, `MixedPrecisionPolicy` | Configure parameter sharding and mixed precision. |
| `compile_simple_fsdp_step`, `SimpleFSDPGraphConfig` | Create a joint training step and configure memory and communication policies. |
| `CompileConfig`, `DebugConfig`, `SimpleFSDPTraceConfig` | Configure dynamic inputs, compiler caching, tracing, and diagnostics. |

## Minimal example

Save the following as `simple_fsdp_example.py`. This example shards parameters
and reshards after forward, but disables CPU offload, bucketing, and dense-region
overlap to keep the setup minimal.

```python
import os

import torch
import torch.distributed as dist
import torch_musa
from torch.distributed.device_mesh import init_device_mesh
from torch_musa.distributed.simple_fsdp import (
    SimpleFSDPConfig,
    SimpleFSDPGraphConfig,
    apply_simple_fsdp,
    compile_simple_fsdp_step,
)

torch.musa.set_device(int(os.environ["LOCAL_RANK"]))
dist.init_process_group("mccl")
mesh = init_device_mesh("musa", (dist.get_world_size(),))

model = apply_simple_fsdp(
    torch.nn.Linear(8, 8, bias=False).to("musa"),
    config=SimpleFSDPConfig(dp_mesh=mesh, dp_mode="fully_shard"),
)
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)


def loss_fn(inputs):
    return model(inputs).square().mean()


step = compile_simple_fsdp_step(
    model,
    loss_fn,
    graph_config=SimpleFSDPGraphConfig(
        memory_policy="default",
        enable_fsdp_bucketing=False,
        enable_fsdp_dense_region_overlap=False,
    ),
)
for _ in range(3):
    optimizer.zero_grad(set_to_none=True)
    loss = step(torch.randn(4, 8, device="musa"))
    optimizer.step()

step.close()
dist.destroy_process_group()
```

Run with one process per MUSA device, for example on two devices. This command
uses the default process-group communication path:

```bash
torchrun --standalone --nproc_per_node=2 simple_fsdp_example.py
```

The first `step(...)` call traces and compiles the joint forward/backward graph;
later calls reuse it. Each call already accumulates parameter gradients, so do
not call `loss.backward()`.

## Dynamic shapes

Use `CompileConfig(dynamic_dims={"input_ids": (1,), "attention_mask": (1,)})`
to reuse a compiled encoder step across sequence lengths. Regional compilation
preserves existing symbolic dimensions and their shared scalar shape inputs;
preparing example tensors must not specialize those symbols to their first
observed values. One representative forward can compile and warm up the step
before the training loop without maintaining static sequence-length buckets.
When a regional input has a composite size, such as a flattened video sequence,
its underlying symbols are passed from outer runtime size/stride bindings so
Inductor can generate the expression without specializing it.
Scalar regional inputs use canonical symbols after shape substitutions, rather
than stale aliases that would leave tensor dimensions unbound during codegen.

## Supported configuration

- Replicated and fully sharded DP use a 1D DeviceMesh. Hybrid sharding uses
  a 2D DeviceMesh. Existing DTensor parameters may use one inner TP mesh axis.
- Parameters passed to `apply_simple_fsdp` must be nonempty and not shared between
  parameter names. Trainable parameters are required by default; callers that
  only need frozen forward-time sharding may set
  `SimpleFSDPConfig(allow_frozen_params=True)`. Frozen parameters retain
  `requires_grad=False` and do not participate in gradient collectives.
  Shared parameters are rejected before wrapping, since the current
  implementation cannot preserve alias identity. Scalar parameters cannot be
  sharded.
- EP/MoE is not supported yet. Expert-specific configuration and scheduling arguments
  are removed. Known expert module paths (`moe`, `experts`, `routed_experts`,
  `inner_experts`), DTensor mesh axes named `ep`/`edp`, and multiple inner mesh
  axes are rejected before parameter wrapping. Custom model/axis names are not
  used to infer expert-parallel semantics.
- Execution uses joint AOT FX tracing and the foundational FSDP graph passes.
  `CompileConfig(backend="inductor")` (default) then lowers the rewritten graph
  through the regional Inductor pipeline; `CompileConfig(backend="aot_eager")`
  instead replays the rewritten FX graph without Inductor lowering. Both use an
  unboxed GraphModule. Direct standalone compilation,
  untagged regional-only execution, serializable regional artifacts, and boxed
  replay are not supported by this runtime.
- `SimpleFSDPGraphConfig.memory_policy` is the sole CPU-offload control:
  `sac_and_offload` (the default) enables selective activation checkpointing and
  CPU offload; `default` uses non-offload rematerialization. The Wan integration
  uses `sac_and_offload` for DiT and `default` for the frozen encoder.
- Set `ENABLE_INTRA_NODE_COMM=1` before `dist.init_process_group()` to enable
  routing through `ProcessGroupMCCL` and `IntraNodeComm`; setting it after PG
  creation does not reconfigure an existing group. The PG selects low-contention
  symmetric-memory operators when topology and tensor requirements are met,
  otherwise it falls back to MCCL. Functional AG/RS and `wait_tensor` nodes
  stay unchanged in the graph; PG owns buffer lifetime and stream ordering.
  This setting is independent of FSDP2 and also affects other supported
  collectives on the same process groups.
- Joint bucketing includes prefetch. Configure bucketing with
  `SimpleFSDPGraphConfig.enable_fsdp_bucketing` and resharding with
  `reshard_after_forward`. Dense-region overlap requires bucketing
  and numbered `layers` or `blocks` metadata. AG/RS process-group overlap is
  unsupported and raises explicitly.
- Offload planning requires statically decidable contiguity and tensor byte
  sizes. Backed symbolic sizes that can be evaluated remain supported;
  unresolved sizes raise instead of guessing a transfer size. Budgets must
  be finite. The CPU budget must be positive and the GPU residency budget
  must be non-negative.

### Parameter placement and precision

Pass `SimpleFSDPConfig` to `apply_simple_fsdp(model, config=...)`.

| Parameter | Default | Usage |
| ------ | ------ | ------ |
| `dp_mesh` | Required | Already-created data-parallel `DeviceMesh`: 1D for replicate/fully-shard, 2D for hybrid-shard. |
| `dp_mode` | `"replicate"` | `"replicate"`, `"fully_shard"`, or `"hybrid_shard"`; must match the mesh dimensionality. |
| `mp_policy` | `None` | Optional `MixedPrecisionPolicy` for parameter computation and gradient communication dtypes. |
| `shard_dim` | `0` | Parameter tensor dimension to shard; must be valid for each parameter. |
| `allow_frozen_params` | `False` | Accept frozen parameters without enabling gradients; useful for forward-only encoders. |

`MixedPrecisionPolicy(param_dtype=None, reduce_dtype=None)` leaves each dtype
unchanged. Set `param_dtype=torch.bfloat16` and `reduce_dtype=torch.float32`
for BF16 parameter computation and FP32 gradient reduction. This does not change
the dtype of the optimizer's underlying parameter storage.

### Graph and offload policy

Pass `SimpleFSDPGraphConfig` through the `graph_config` argument of
`compile_simple_fsdp_step`. These are per-compiled-step planning settings,
not import-time environment switches.

| Parameter | Default | Usage |
| ------ | ------ | ------ |
| `memory_policy` | `"sac_and_offload"` | Enables selective activation recomputation and CPU offload. `"default"` uses graph rematerialization without activation offload. |
| `reshard_after_forward` | `True` | Recompute parameter unshards for backward instead of retaining the forward unsharded values. |
| `reshard_keep_last_n_layers` | `0` | Keep forward unsharded parameters for the last N recognized numbered layers when resharding is enabled. Parameters, gradients, and optimizer states remain sharded. Activation recomputation is configured separately. Must be a non-negative integer. |
| `activation_recompute_layers` | `None` | Apply graph activation recomputation to all recognized layers. A non-negative integer selects layer indices smaller than that value. With CPU offload enabled, the last selected layer and all subsequent layers retain saved values on the GPU instead of offloading them. `0` disables layer activation recomputation and activation offload, not parameter resharding. |
| `enable_fsdp_bucketing` | `True` | Joint collective bucketing and communication prefetch. |
| `module_bucket_plans` | `None` | Optional explicit bucket scopes. Each entry is one module FQN or a sequence of FQNs sharing a bucket. Overrides name-based inference and is shared by bucketing and overlap scheduling. |
| `enable_fsdp_dense_region_overlap` | `True` | Schedule communication into legal dense-computation windows. Requires bucketing and recognized layer metadata. |
| `rs_max_inflight` | `-1` | Reduce-scatter wait scheduling window for dense overlap. `-1` sinks eligible waits to the graph tail, `0` keeps the bucketer schedule, and positive values specify a backward-layer window. |
| `offload_layer_boundaries` | `False` | With `memory_policy="sac_and_offload"`, save additional layer-boundary hidden activations for offload. Normal SAC targets are unchanged. |
| `offload_saved_fsdp_unshard_slices` | `False` | Offload saved unsharded parameter values for backward reload. Requires `memory_policy="sac_and_offload"`, `reshard_after_forward=False`, and graph-owned rematerialization. |
| `cpu_offload_prefetch_n_layers` | `1` | Backward H2D reload lookahead in layers. `0` disables this scheduling pass; positive values place reload before the target layer's first legal dense node, after its AG boundary when present. |
| `cpu_offload_defer_n_layers` | `1` | Forward D2H lifetime-wait deferral in layers. `0` places waits at the source layer's end; positive values use a later layer end, subject to dependencies and consumers. Does not delay launching D2H itself. |
| `cpu_offload_min_bytes` | `4096` | Inclusive minimum activation tensor size in **bytes**, applied before residency selection. Must be a non-negative integer; `0` disables size filtering. |
| `cpu_offload_gpu_budget_gb` | `0.0` | Additional per-rank **GiB** GPU residency allowance for eligible mm/addmm outputs, preferring lower FLOPs per output byte. Must be finite and non-negative; `0` disables the allowance. This is not a total GPU-memory limit. |

The GPU residency allowance keeps mm/addmm outputs with lower FLOPs per output
byte on the GPU first. All remaining eligible activation outputs are offloaded;
host memory must accommodate their CPU buffers.

When `module_bucket_plans` is explicit, each string FQN also selects that
module's input-gradient boundary during tracing. A sequence of FQNs groups
communication only and does not add input boundaries. For example,
`(("embed", "head"), "blocks.0")` adds a boundary only to `blocks.0`.
If the plan is `None`, boundary selection uses the default layer-list inference.
Boundary selection is independent of whether communication bucketing is enabled.

Offload-specific settings apply only with `memory_policy="sac_and_offload"`.
The policy saves mm/addmm and MUSA FlashAttention outputs for backward, then
selects eligible saved activations by size and GPU residency allowance, without interval
sampling. Explicit saved-parameter offload is controlled separately.
Under this policy, parameter resharding preserves mm/addmm outputs for activation
selection instead of forcing them into parameter recomputation paths; unsharded
parameter values are still replayed for backward.

The activation selector skips the last recognized layer when multiple layers
exist, because backward consumes it immediately. It also excludes views and
ordinary non-contiguous outputs; FA outputs can preserve their original layout
on reload. Size filtering runs before GPU-residency selection.
Reload prefetch and D2H wait deferral use the same rules in both AG-offload modes.

Example for a large Transformer with mm/FA activation offload and no AG offload:

```python
graph_config = SimpleFSDPGraphConfig(
    memory_policy="sac_and_offload",
    reshard_after_forward=True,
    cpu_offload_min_bytes=8 * 1024**2,
    cpu_offload_gpu_budget_gb=2,
    cpu_offload_prefetch_n_layers=1,
    cpu_offload_defer_n_layers=1,
)
```

The example GPU residency allowance is workload-specific; adjust it to available
GPU memory and ensure sufficient host memory for offloaded activations.

The Wan adapter maps `WAN_SIMPLEFSDP_CPU_OFFLOAD_GPU_BUDGET_GB` (launcher default
2 GiB) to `cpu_offload_gpu_budget_gb`, and converts
`TORCH_MUSA_SIMPLEFSDP_MIN_OFFLOAD_MB` (launcher default 8 MiB) to
`cpu_offload_min_bytes`. The core graph planner reads these values from
`SimpleFSDPGraphConfig`, not directly from those environment variables.

### Compilation and diagnostics

Pass these configs to `compile_simple_fsdp_step` with the corresponding keyword.

| Config | Parameter | Default | Usage |
| ------ | ------ | ------ | ------ |
| `CompileConfig` (`compile_config`) | `cache_dir` | `None` | Optional cache `Path`; when set, updates process-wide `TORCHINDUCTOR_CACHE_DIR`. Otherwise uses PyTorch's environment/default cache. |
| `CompileConfig` (`compile_config`) | `dynamic_dims` | `{}` | Map step-function argument names to dynamic tensor dimension indices, e.g. `{"input_ids": (1,)}`. Shapes must remain valid for the captured graph. |
| `DebugConfig` (`debug`) | `graph_dir` | `None` | Optional output `Path` for per-rank FX graphs at `traced`, `after_foundational`, and `after_inductor` stages. Also enables native Inductor traces under `inductor/rank{rank}/torchinductor/`, including the transformed FX graph, fusion IR, and generated code when compilation runs; cache hits may omit these artifacts. Explicit `inductor_configs` settings for `trace.*` take precedence. `None` falls back to `WAN_SIMPLEFSDP_GRAPH_DUMP_DIR`; no dumps are requested when neither is set. |
| `DebugConfig` (`debug`) | `validate_runtime` | `True` | Validate replay input/output structure and traced module state. |
| `SimpleFSDPTraceConfig` (`trace_config`) | `validate_runtime` | `False` | Enable validation when directly replaying a traced step. When both configs are supplied, this must agree with `DebugConfig.validate_runtime`. |
| `SimpleFSDPTraceConfig` (`trace_config`) | `record_stack_traces` | `True` | Record trace-time FX stack metadata. CPU call stacks in a profiler additionally require its `with_stack=True`. |
| `SimpleFSDPTraceConfig` (`trace_config`) | `allow_unused` | `False` | Allow trainable parameters unused by the loss to produce `None` gradients during tracing. |

### Process-wide environment settings

Forward offload always retains GPU sources asynchronously until D2H completes;
reload waits for that completion before H2D. Dense, non-overlapping layouts keep
their strides, while other layouts use contiguous CPU buffers.

Runtime source queues and pinned-memory pools are shared by compiled steps in
one process. Configure these settings **before importing** SimpleFSDP. They are
distinct from per-graph activation selection.

| Environment variable | Default | Usage |
| ------ | ------ | ------ |
| `TORCH_MUSA_SIMPLEFSDP_ASYNC_SOURCE_LIMIT_MB` | `4096` | Non-negative source-queue capacity in **MiB**. Positive values bound retained GPU sources using host-side backpressure; `0` uses stream-based retention without a bounded queue. |
| `TORCH_MUSA_SIMPLEFSDP_PINNED_SLAB_MB` | `1024` | Pinned-pool slab size in **MiB**. Positive values must be powers of two; `0` allocates pinned buffers individually instead of using the slab pool. |
| `TORCH_MUSA_SIMPLEFSDP_D2H_ON_COMM_STREAM` | `0` | `1` submits D2H copies to the default PG's collective stream instead of dedicated D2H streams. Intended for single-PG experiments with CE-based communication; H2D is unchanged. Keep the PG alive until transfers finish. |
| `ENABLE_INTRA_NODE_COMM` | `0` | Set to `1` before process-group creation to let PG choose supported low-contention symmetric-memory collectives; unsupported cases fall back to MCCL. |
| `TORCHINDUCTOR_CACHE_DIR` | PyTorch default | Inductor cache directory; `CompileConfig.cache_dir` takes precedence when provided. |
| `WAN_SIMPLEFSDP_GRAPH_DUMP_DIR` | Unset | FX graph dump directory when `DebugConfig.graph_dir` is not supplied. |
| `WAN_SIMPLEFSDP_DIAGNOSTICS` | `0` | `1` enables detailed graph/offload planning logs. Does not change the scheduling policy. |
| `WAN_SIMPLEFSDP_LIFETIME_DIAGNOSTICS` | `0` | Positive integer enables forward/backward storage-lifetime diagnostics and limits detailed records per category to that number; non-positive values disable it. |

For example, the large-Transformer configuration can use:

```bash
export ENABLE_INTRA_NODE_COMM=1
export TORCH_MUSA_SIMPLEFSDP_ASYNC_SOURCE_LIMIT_MB=4096
export TORCH_MUSA_SIMPLEFSDP_PINNED_SLAB_MB=1024
```

## Recomputation ownership

Model checkpointing and graph rematerialization must not be stacked. The
pipeline records model-checkpoint markers before dead-code elimination and
skips graph rematerialization when model checkpoint regions already exist.
Saved unshard-slice offload requires graph rematerialization, memory policy
`sac_and_offload`, and `reshard_after_forward=False`.

For model-owned checkpointing, `recompute_num_layers=None` means all blocks,
zero means none, and a positive value selects the first N blocks (bounded by
model depth). Hybrid checkpointing must remain the sole recomputation owner.
