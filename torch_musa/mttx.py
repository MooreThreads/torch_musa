# mypy: allow-untyped-defs
r"""This package adds support for MUSA Tools Extension ranges used in profiling.

The range API mirrors :mod:`torch.cuda.nvtx`, so code written against NVTX works
unchanged. :func:`is_available` is a MUSA-specific addition: unlike NVTX, MTTX is
only compiled in when torch_musa is built against MUSA rc5.3.0 or newer, so
callers need a way to check support without probing for a ``RuntimeError``.
"""

from contextlib import contextmanager

# Mirror `torch.cuda.nvtx`: keep the module importable (and the API raising a
# clear RuntimeError) when the extension is missing, e.g. on a driverless
# machine where `torch_musa._MUSAC` is only a placeholder proxy.
try:
    from torch_musa._MUSAC import _mttx
except ImportError:

    class _MTTXStub:
        """Stand-in used when `torch_musa._MUSAC` has no MTTX bindings."""

        @staticmethod
        def _fail(*args, **kwargs):
            raise RuntimeError(
                "MTTX functions not installed. Are you sure you have a MUSA build?"
            )

        @staticmethod
        def is_available() -> bool:
            return False

        rangePushA = _fail
        rangePop = _fail
        rangeStartA = _fail
        rangeEnd = _fail
        markA = _fail
        deviceRangeStart = _fail
        deviceRangeEnd = _fail

    _mttx = _MTTXStub()  # type: ignore[assignment]

__all__ = [
    "is_available",
    "range_push",
    "range_pop",
    "range_start",
    "range_end",
    "mark",
    "range",
]


def is_available() -> bool:
    """Return whether MTTX is supported by the MUSA runtime used at build time.

    This reports build-time runtime support, not whether an external profiling
    tool is attached to the process. When no tool is attached the range APIs
    are still safe to call, they just record nothing.
    """
    return _mttx.is_available()


def range_push(msg):
    """
    Push a range onto a stack of nested range spans. Returns the zero-based depth
    of the range that is started.

    Args:
        msg (str): ASCII message to associate with range
    """
    return _mttx.rangePushA(msg)


def range_pop():
    """
    Pop a range off of a stack of nested range spans. Returns the zero-based depth
    of the range that is ended.
    """
    return _mttx.rangePop()


def range_start(msg) -> int:
    """
    Mark the start of a range with string message. It returns a unique handle
    for this range to pass to the corresponding call to range_end().

    Unlike range_push/range_pop, this process range can overlap and its start
    and end calls may run on different threads.

    Args:
        msg (str): ASCII message to associate with the range.
    """
    return _mttx.rangeStartA(msg)


def range_end(range_id) -> None:
    """
    Mark the end of a process range for a given range_id. The ID returned by
    range_start must be passed back exactly once.

    Args:
        range_id (int): a unique handle for the start range.
    """
    _mttx.rangeEnd(range_id)


def _device_range_start(msg: str, stream: int = 0) -> object:
    """
    Marks the start of a range with string message.
    It returns an opaque heap-allocated handle for this range
    to pass to the corresponding call to device_range_end().

    A key difference between this and range_start is that the
    range_start marks the range right away, while _device_range_start
    marks the start of the range as soon as all the tasks on the
    MUSA stream are completed.

    Returns: An opaque heap-allocated handle that should be passed to _device_range_end().
    The start and end calls must be paired in stream order.

    Args:
        msg (str): ASCII message to associate with the range.
        stream (int): MUSA stream id, represented by its raw ``musaStream_t`` value.
    """
    return _mttx.deviceRangeStart(msg, stream)


def _device_range_end(range_handle: object, stream: int = 0) -> None:
    """
    Mark the end of a range for a given range_handle as soon as all the tasks
    on the MUSA stream are completed.

    Args:
        range_handle: a unique handle for the start range.
        stream (int): MUSA stream id.
    """
    _mttx.deviceRangeEnd(range_handle, stream)


def mark(msg):
    """
    Describe an instantaneous event that occurred at some point.

    Args:
        msg (str): ASCII message to associate with the event.
    """
    return _mttx.markA(msg)


@contextmanager
# pylint: disable=redefined-builtin
def range(msg, *args, **kwargs):
    """
    Context manager / decorator that pushes an MTTX range at the beginning
    of its scope, and pops it at the end. If extra arguments are given,
    they are passed as arguments to msg.format().

    Args:
        msg (str): message to associate with the range
        *args: arguments passed to msg.format().
        **kwargs: keyword arguments passed to msg.format().
    """
    range_push(msg.format(*args, **kwargs))
    try:
        yield
    finally:
        range_pop()
