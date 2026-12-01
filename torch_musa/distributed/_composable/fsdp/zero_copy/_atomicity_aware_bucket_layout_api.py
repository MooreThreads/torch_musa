"""Interfaces for the optional atomicity-aware bucket-layout planner."""

from typing import Tuple

from ._bucket_layout import BucketLayout


class PaddingFreeBucketLayout(BucketLayout):
    """Marker type for compact layouts supplied by the planner implementation."""

    rank_numels: Tuple[int, ...]


class AtomicityAwareBucketLayoutPlanner:
    """Interface for the optional atomicity-aware layout implementation."""

    padding_free = False

    def __init__(self, *args, **kwargs):
        del args, kwargs
        raise NotImplementedError(
            "atomicity-aware bucket layout implementation is not included"
        )


__all__ = [
    "AtomicityAwareBucketLayoutPlanner",
    "PaddingFreeBucketLayout",
]

# Use the real classes automatically when a later implementation is available.
try:  # pragma: no cover - depends on the optional implementation file
    from ._atomicity_aware_bucket_layout import (  # type: ignore
        AtomicityAwareBucketLayoutPlanner as _AtomicityAwareBucketLayoutPlanner,
        PaddingFreeBucketLayout as _PaddingFreeBucketLayout,
    )
except ImportError:
    pass
else:
    AtomicityAwareBucketLayoutPlanner = _AtomicityAwareBucketLayoutPlanner
    PaddingFreeBucketLayout = _PaddingFreeBucketLayout
