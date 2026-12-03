"""Python utility functions for musa testing"""

import os
import torch

from .base_test_tool import (
    DefaultComparator,
    BooleanComparator,
    AbsDiffComparator,
    RelDiffComparator,
    QuantizedComparator,
    OpTest,
    InplaceOpChek,
    get_raw_data,
    get_all_support_types,
    get_all_support_types_withfp16,
    get_float_types,
    get_all_types,
    skip_if_musa_unavailable,
    skip_if_not_multiple_musa_device,
    skip_on_edge_platform,
    MULTIGPU_AVAILABLE,
    test_on_nonzero_card_if_multiple_musa_device,
    gen_ip_port,
    _complex_cpu_to_musa_adjust,
    _complex_musa_to_cpu_adjust,
)

from .common_utils import (
    get_musa_arch,
    get_cycles_per_ms,
    freeze_rng_state,
    cpu_and_musa,
    needs_musa,
    assert_equal,
    tf32_off,
    with_tf32_off,
)

# This is only used for testing purpose!
no_tf32 = os.environ.get("TORCH_MUSA_TESTING_NO_TF32", None)
if no_tf32:
    torch.backends.mudnn.set_flags(False)
