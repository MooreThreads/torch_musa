"""Opt-in CUDA-to-MUSA compatibility layer.

Importing this package patches the current process so CUDA-authored training
and inference code runs on MUSA without modification::

    import torch_musa.cuda_compat  # apply the patches
    import torch

    device = torch.device("cuda")      # -> musa device
    tensor = torch.randn(3, device="cuda").cuda()
    torch.cuda.synchronize()

It can also be enabled while importing torch_musa by setting
``TORCH_MUSA_CUDA_COMPAT=1``.
"""

from ._patch import patch_all

patch_all()
