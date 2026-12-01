# pylint: disable=all
import weakref
from typing import (
    Any,
    cast,
    Dict,
    Optional,
)

import torch
import torch.distributed as dist
from torch.distributed._state_dict_utils import (
    _iterate_state_dict,
    _identity_func,
)


def _create_cpu_state_dict(
    state_dict: Dict[str, Any], pin_memory: bool = False, share_memory: bool = False
) -> Dict[str, Any]:
    """Prepare staging buffers while preserving uneven DTensor metadata on CPU.

    Non-scalar plain tensors honor pin/share options; DTensors use metadata-aware
    CPU conversion and may alias CPU inputs. ShardedTensors pass through unchanged.
    The staging caller copies values into the prepared buffers.
    """

    from ._composable.fsdp.zero_copy._uneven_dtensor import _cpu_dtensor

    def tensor_func(
        obj: torch.Tensor,
        pg: Optional[dist.ProcessGroup],
        device: Optional[torch.device],
        _: Any,
    ) -> torch.Tensor:
        if len(obj.size()) == 0:
            return torch.tensor(0, dtype=obj.dtype)

        if share_memory:
            t = torch.empty(*tuple(obj.size()), dtype=obj.dtype)
            t = t.share_memory_()
            if pin_memory:

                def unpin_memory(t):
                    succ = int(torch.musa.musart().musaHostUnregister(t.data_ptr()))
                    assert (
                        succ == 0
                    ), f"Unpinning shared memory failed with error-code: {succ}"

                weakref.finalize(t, unpin_memory, t)
                succ = int(
                    torch.musa.musart().musaHostRegister(
                        t.data_ptr(),
                        t.numel() * t.element_size(),
                        1,  # lines up with 'cudaHostRegisterPortable'
                    )
                )
                assert (
                    succ == 0
                ), f"Pinning shared memory failed with error-code: {succ}"
            return t
        elif pin_memory:
            return torch.empty(*tuple(obj.size()), dtype=obj.dtype).pin_memory()
        else:
            return torch.empty(*tuple(obj.size()), dtype=obj.dtype)

    ret = _iterate_state_dict(
        state_dict,
        _identity_func,
        _cpu_dtensor,
        tensor_func,
        pg=None,
        device=None,
        cpu_offload=False,
        ranks_only=(),
        type_check=False,
    )
    return ret


def _apply_state_dict_utils_patch() -> None:
    """
    Apply the state_dict_utils patch.
    """
    from torch.distributed import _state_dict_utils
    from torch.distributed.checkpoint import staging

    _state_dict_utils._create_cpu_state_dict = _create_cpu_state_dict
    staging._create_cpu_state_dict = _create_cpu_state_dict
