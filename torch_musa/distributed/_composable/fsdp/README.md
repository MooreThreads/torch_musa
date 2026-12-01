# FSDP2 Optimizations on MUSA

This directory contains the `torch_musa` patches for PyTorch composable FSDP2
(`torch.distributed.fsdp.fully_shard`). The patches keep the FSDP2 user API
unchanged and provide two optional optimizations:

- **Communication/overlap**: replace the all-gather and reduce-scatter
  communication paths and adjust the MUSA streams used for FSDP2
  computation/communication overlap.
- **Zero copy (experimental)**: remove the extra full-parameter buffer and copy
  required after all-gather. See [zero_copy/README.md](zero_copy/README.md).

The communication/overlap optimization is mainly for intra-node FSDP2 training.
It targets parameter all-gather in forward/backward prefetch paths and gradient
reduce-scatter in backward, so that communication can overlap better with model
computation.

## Zero Copy FSDP

> **Experimental:** Zero copy FSDP is under active development. Its APIs,
> communication behavior, and performance characteristics may change, and it
> is not yet recommended as the default training path.

Zero copy FSDP reduces memory traffic by avoiding the extra full-parameter
buffer and copy after all-gather. When bucket layout planning is relatively
even, peak device memory is also expected to decrease. Enable it with
`TORCH_MUSA_ENABLE_ZERO_COPY_FSDP=1`; when the `enable_zero_copy` argument is
omitted, `fully_shard()` follows that environment setting.

Zero copy is independent of the communication and overlap settings described
below and can be combined with them. See
[zero_copy/README.md](zero_copy/README.md) for supported configurations,
explicit per-call usage, and checkpointing notes.

## Communication/Overlap Usage

For communication/overlap optimization, most users only need to set
`TORCH_MUSA_FSDP2_COMM_TYPE`.

```bash
export TORCH_MUSA_FSDP2_COMM_TYPE=1
unset TORCH_MUSA_FSDP2_OVERLAP_LEVEL
python train.py
```

`TORCH_MUSA_FSDP2_COMM_TYPE=1` enables the low-contention symmetric-memory
all-gather/reduce-scatter implementation. This is the recommended first choice
for FSDP2 overlap optimization, and it generally has better memory consumption
than `TORCH_MUSA_FSDP2_COMM_TYPE=2`.

`TORCH_MUSA_FSDP2_OVERLAP_LEVEL` is an advanced tuning/debugging knob. Most
users should leave it unset; when `TORCH_MUSA_FSDP2_COMM_TYPE` is set to `1` or
`2` on supported hardware, `torch_musa` automatically selects the overlap mode
intended for the custom communication path.

## Import Order

Set the environment variables before importing `torch`. The safest pattern is
to set them in the shell before starting Python. The FSDP2 patches are installed
when `torch` loads `torch_musa`, so changing these environment variables after
FSDP2 initialization may not update the selected overlap policy.

Import `torch` before importing `fully_shard`, so that `torch` loads `torch_musa`
and installs the FSDP2 patch before `fully_shard` is bound in user code:

```python
import torch
from torch.distributed.fsdp import fully_shard

# Build the model, initialize process groups/device meshes, then call fully_shard
# exactly as in regular PyTorch FSDP2 code.
```

If `fully_shard` was imported before `torch`, restart the process.

## Environment Variables

### `TORCH_MUSA_FSDP2_COMM_TYPE`

This variable chooses the FSDP2 all-gather/reduce-scatter communication
implementation.

| Value | Behavior |
| --- | --- |
| unset or `0` | Use the default PyTorch FSDP2 communication objects. No custom FSDP2 communication is enabled. |
| `1` | Use low-contention symmetric-memory all-gather/reduce-scatter ops. Recommended for most users who want FSDP2 overlap optimization. Usually uses less memory than `2`. |
| `2` | Use MCCL all-gather/reduce-scatter with communication buffers allocated from a symmetric memory pool. Useful for comparison or when this path performs better for a workload. |

Custom communication is enabled only on MUSA arch `mp_31` or newer. On older
architectures, the custom communication path is disabled.

If `TORCH_MUSA_FSDP2_OVERLAP_LEVEL` is unset, setting
`TORCH_MUSA_FSDP2_COMM_TYPE=1` or `2` on supported hardware also selects the
default overlap policy for the custom communication path:
`OVERLAP_FSDP_COMM_COPY_IN_WITH_COPY_OUT` (`2`).

### `TORCH_MUSA_FSDP2_OVERLAP_LEVEL`

This variable explicitly selects the FSDP2 stream-overlap policy. It has higher
priority than the automatic policy selected from `TORCH_MUSA_FSDP2_COMM_TYPE`.
Most users do not need to set it.

| Value | Policy |
| --- | --- |
| unset | Use the automatic policy described below. |
| `0` | `NO_OVERLAP`: use the current stream for FSDP2 communication and computation. |
| `1` | `OVERLAP_FSDP_COMM_ONLY`: move FSDP communication to a high-priority stream. This mode only overlaps effectively when the user sets an explicit FSDP prefetch order. |
| `2` | `OVERLAP_FSDP_COMM_COPY_IN_WITH_COPY_OUT`: overlap the next all-gather copy-in with the previous copy-out/compute path. This is the automatic choice when custom communication is enabled. |
| `3` | `OVERLAP_FSDP_COMM_COPY_IN_WITH_COMM`: use separate high-priority streams for all-gather copy-in and all-gather communication. |

Overlap level `4` is disabled because communication overlap in this mode may
hang. Configuring it raises an error.

When `TORCH_MUSA_FSDP2_OVERLAP_LEVEL` is unset, `torch_musa` resolves the
overlap policy as follows:

1. If `TORCH_MUSA_FSDP2_DISABLE_OVERLAP=0`, raise an error because the overlap
   level `4` selected by this deprecated compatibility variable is disabled.
2. If `TORCH_MUSA_FSDP2_COMM_TYPE` is `1` or `2` and the MUSA arch is
   `mp_31` or newer, use `OVERLAP_FSDP_COMM_COPY_IN_WITH_COPY_OUT` (`2`).
3. Otherwise, use `NO_OVERLAP` (`0`).

### `TORCH_MUSA_FSDP2_DISABLE_OVERLAP`

This is a deprecated compatibility variable. Do not use it in new setups.
When `TORCH_MUSA_FSDP2_OVERLAP_LEVEL` is unset, setting
`TORCH_MUSA_FSDP2_DISABLE_OVERLAP=0` raises an error because its corresponding
overlap level `4` is disabled.

### `TORCH_MUSA_ENABLE_ZERO_COPY_FSDP`

Enables zero copy FSDP2 by default when `enable_zero_copy` is not passed to
`fully_shard()`. See [zero_copy/README.md](zero_copy/README.md) for details.

## Common Configurations

Except for the zero copy example, the configurations below assume
`TORCH_MUSA_ENABLE_ZERO_COPY_FSDP` is unset.

Baseline behavior:

```bash
unset TORCH_MUSA_FSDP2_COMM_TYPE
unset TORCH_MUSA_FSDP2_OVERLAP_LEVEL
python train.py
```

Recommended custom overlap optimization:

```bash
export TORCH_MUSA_FSDP2_COMM_TYPE=1
unset TORCH_MUSA_FSDP2_OVERLAP_LEVEL
python train.py
```

Recommended custom overlap with zero copy FSDP2:

```bash
export TORCH_MUSA_FSDP2_COMM_TYPE=1
export TORCH_MUSA_ENABLE_ZERO_COPY_FSDP=1
unset TORCH_MUSA_FSDP2_OVERLAP_LEVEL
python train.py
```

Try the MCCL symmetric-memory-pool communication path:

```bash
export TORCH_MUSA_FSDP2_COMM_TYPE=2
unset TORCH_MUSA_FSDP2_OVERLAP_LEVEL
python train.py
```

Force a specific overlap policy for debugging:

```bash
export TORCH_MUSA_FSDP2_COMM_TYPE=1
export TORCH_MUSA_FSDP2_OVERLAP_LEVEL=2
python train.py
```

Only set `TORCH_MUSA_FSDP2_OVERLAP_LEVEL` when you need to compare or debug a
specific overlap mode. For regular use, prefer selecting the communication path
with `TORCH_MUSA_FSDP2_COMM_TYPE` and leave the overlap level unset.
