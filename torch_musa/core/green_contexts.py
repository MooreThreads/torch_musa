"""MUSA green contexts and SM resources, following torch.cuda.green_contexts."""

from __future__ import annotations

import ctypes as ct
import sys
import threading
import warnings
from collections.abc import Sequence
from typing_extensions import deprecated

import torch

from ._green_context_driver import (
    _BACKFILL,
    _DEFAULT_STREAM,
    _NON_BLOCKING,
    _SIGNATURES,
    _SM_RESOURCE,
    _WORKQUEUE_RESOURCE,
    _DevResource,
    _SMGroupParams,
    _check_musa,
    _get_driver_version,
    _get_musa_library,
)

__all__ = [
    "GreenContext",
    "SMPartition",
    "get_num_locality_domains",
    "is_localization_supported",
]

_STREAMS_PER_GREEN_CONTEXT_POOL = 32
_MIN_GREEN_CONTEXT_DRIVER_VERSION = 50300
_WORKQUEUE_SCOPE_VALUES = {"device_ctx": 0, "balanced": 1}
_CONTEXT_STACK_DEPRECATION = (
    "GreenContext.set_context and GreenContext.pop_context are deprecated. "
    "Use GreenContext.Stream() with torch.musa.stream(stream) instead."
)


def _ensure_supported():
    """Check the platform, driver version, and required MUSA symbols."""
    if sys.platform != "linux" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("MUSA green contexts require 64-bit Linux")
    try:
        driver = _get_musa_library()
    except OSError as error:
        raise RuntimeError(
            f"MUSA driver library could not be loaded: {error}"
        ) from error
    # The version query also uses the shared error handler on failure.
    version_query_apis = {"muDriverGetVersion", "muGetErrorString"}
    for name in sorted(version_query_apis):
        if not hasattr(driver, name):
            raise RuntimeError(f"MUSA green contexts require driver API {name}")
    # torch.version.musa reports the build SDK, not the installed driver.
    version = _get_driver_version()
    if version < _MIN_GREEN_CONTEXT_DRIVER_VERSION:
        raise RuntimeError(
            "MUSA green contexts require MUSA driver 5.3.0 or newer "
            f"(found driver version {version})"
        )
    required_apis = set(_SIGNATURES) - version_query_apis
    for name in sorted(required_apis):
        if not hasattr(driver, name):
            raise RuntimeError(f"MUSA green contexts require driver API {name}")


def _ensure_workqueue_supported():
    """Warn that MUSA does not currently support workqueue configuration."""
    warnings.warn(
        "Workqueue configuration is not currently supported by MUSA.",
        UserWarning,
        stacklevel=3,
    )


def _ensure_locality_supported():
    """Reject locality-domain options until MUSA exposes the required ABI."""
    # TODO: add locality metadata and split flags when MUSA exposes their ABI.
    raise NotImplementedError("MUSA driver does not expose locality domains")


def get_num_locality_domains(device_id: int | None = None) -> int:
    """Return the number of locality domains reported for a MUSA device.

    MUSA 5.3 does not expose the locality-domain driver attributes used by
    the CUDA implementation, so this compatibility query returns ``1``.
    ``device_id`` is accepted to keep the API aligned with CUDA.
    """
    # pylint: disable=unused-argument
    return 1


def is_localization_supported(device_id: int | None = None) -> bool:
    """Return whether MUSA supports locality-aware SM partitioning.

    The current MUSA driver does not expose locality-domain metadata, so this
    returns ``False``. Explicit locality-domain requests raise
    :class:`NotImplementedError` in :meth:`SMPartition.split`.
    """
    # pylint: disable=unused-argument
    return False


def _get_device(device_id):
    """Initialize the driver and convert a logical index to a MUSA handle."""
    _check_musa("muInit", 0)
    device = ct.c_int()
    _check_musa("muDeviceGet", ct.byref(device), device_id)
    return device.value


def _get_workqueue_resource(device):
    """Query a workqueue configuration resource from the driver."""
    resource = _DevResource()
    # TODO: validate workqueue scheduling once the driver supports this resource.
    _check_musa(
        "muDeviceGetDevResource", device, ct.byref(resource), _WORKQUEUE_RESOURCE
    )
    return resource


def _parse_workqueue_scope(workqueue_scope: str | None) -> int | None:
    if workqueue_scope is None:
        return None
    if workqueue_scope not in _WORKQUEUE_SCOPE_VALUES:
        raise ValueError(
            "workqueue_scope must be 'device_ctx' or 'balanced', "
            f"got '{workqueue_scope}'"
        )
    return _WORKQUEUE_SCOPE_VALUES[workqueue_scope]


class SMPartition:
    r"""An SM resource selected by MUSA, with its device and allocation metadata.

    Obtain resources with :meth:`from_device`, :meth:`split`, or
    :attr:`GreenContext.sm_partition`. Construct a :class:`GreenContext` with
    ``sm_partition=partition`` to run work on the selected SMs.

    A partition describes a set of SMs; it does not reserve them against other
    contexts. Reusing a partition for multiple contexts shares those SMs.
    Siblings from one split, including the remainder, are disjoint. Results
    from separate splits on the same resource may overlap.
    """

    def __init__(self, _resource, _device_id, _owner=None):
        self._resource = _resource
        self._device_id = _device_id
        self._owner = _owner

    @classmethod
    def from_device(cls, device_id: int | None = None) -> SMPartition:
        r"""Return the full device SM resource.

        This initializes the MUSA driver. When ``device_id`` is omitted, the
        current MUSA device is used and PyTorch initializes its device state if
        necessary.
        """
        _ensure_supported()
        if device_id is None:
            device_id = torch.musa.current_device()
        device = _get_device(device_id)
        resource = _DevResource()
        _check_musa("muDeviceGetDevResource", device, ct.byref(resource), _SM_RESOURCE)
        return cls(resource, device_id)

    @property
    def device_id(self) -> int:
        """Return the device index owning this resource."""
        return self._device_id

    @property
    def sm_count(self) -> int:
        """Return the number of SMs in this resource."""
        return self._resource.sm.smCount

    @property
    def coscheduled_sm_count(self) -> int:
        """Return the SM co-scheduling alignment reported by MUSA."""
        return self._resource.sm.smCoscheduledAlignment

    @property
    def locality_domain_id(self) -> int | None:
        """Return the resource locality domain, if MUSA exposes one."""
        _ensure_locality_supported()

    def split(
        self,
        *,
        num_sms: int | Sequence[int] = 0,
        coscheduled_sm_count: int | Sequence[int] = 0,
        preferred_coscheduled_sm_count: int | Sequence[int] = 0,
        backfill: bool | Sequence[bool] = False,
        locality_domain_ids: int | None | Sequence[int | None] = None,
    ) -> tuple[tuple[SMPartition, ...], SMPartition | None]:
        r"""Split this resource into disjoint groups and an optional remainder.

        Requires MUSA driver 5.3.0 or newer. MUSA checks the requested counts
        and hardware constraints; counts are not automatically rounded. A
        count of zero requests discovery of the largest remaining group
        satisfying its constraints. Groups are
        processed in order, and an early discovery group can exhaust resources
        needed by later groups.

        Args:
            num_sms (int or sequence of int): SM count for each group. Zero
                requests discovery. The default is ``0``.
            coscheduled_sm_count (int or sequence of int): Co-scheduled SM
                grouping size. Zero lets MUSA determine the capability. The
                default is ``0``.
            preferred_coscheduled_sm_count (int or sequence of int): Preferred
                larger co-scheduled grouping size. Zero selects the driver
                default. The default is ``0``.
            backfill (bool or sequence of bool): Allow MUSA to fill groups
                outside co-scheduling constraints. The default is ``False``.
            locality_domain_ids (object, optional):
                Select SMs from these locality domains during splitting. ``None``
                leaves locality unconstrained. MUSA does not currently expose
                this ABI, so explicit values raise NotImplementedError.

        Scalars broadcast to the length of sequence options. All sequences must
        have the same nonzero length; if every option is scalar, the split has
        one group. A group with both ``num_sms=0`` and ``backfill=True`` must
        be the last group because it consumes all remaining SMs.

        Returns:
            A tuple ``(partitions, remainder)``. The remainder is ``None`` when
            no unassigned SMs remain and does not inherit the requested
            co-scheduling alignment.

        To subdivide a returned partition or remainder, create a
        :class:`GreenContext` from it and split that context's queried
        :attr:`GreenContext.sm_partition`. MUSA may reject raw split outputs
        that have already been partitioned.
        """
        _ensure_supported()
        options = {
            "num_sms": num_sms,
            "coscheduled_sm_count": coscheduled_sm_count,
            "preferred_coscheduled_sm_count": preferred_coscheduled_sm_count,
            "backfill": backfill,
            "locality_domain_ids": locality_domain_ids,
        }
        sequences = {
            name: tuple(value)
            for name, value in options.items()
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes))
        }
        lengths = {len(value) for value in sequences.values()}
        if len(lengths) > 1:
            raise ValueError("All sequence options must have the same length")
        count = lengths.pop() if lengths else 1
        if count == 0:
            raise ValueError("A split must contain at least one group")
        values = {
            name: sequences[name] if name in sequences else (value,) * count
            for name, value in options.items()
        }
        counts = values["num_sms"]
        co_counts = values["coscheduled_sm_count"]
        preferred = values["preferred_coscheduled_sm_count"]
        backfills = values["backfill"]
        domains = values["locality_domain_ids"]
        for name, values in (
            ("num_sms", counts),
            ("coscheduled_sm_count", co_counts),
            ("preferred_coscheduled_sm_count", preferred),
        ):
            for value in values:
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    msg = f"{name} entries must be nonnegative integers, got {value!r}"
                    raise ValueError(msg)
                # ctypes silently wraps out-of-range c_uint values.
                if value > 0xFFFFFFFF:
                    msg = f"{name} entries must fit in uint32, got {value!r}"
                    raise ValueError(msg)
        if any(not isinstance(value, bool) for value in backfills):
            raise ValueError("backfill entries must be bool values")
        for domain in domains:
            if domain is not None:
                if (
                    not isinstance(domain, int)
                    or isinstance(domain, bool)
                    or domain < 0
                ):
                    raise ValueError(
                        "locality_domain_ids entries must be nonnegative integers or None"
                    )
                _ensure_locality_supported()
        params = (_SMGroupParams * count)()
        for index, param in enumerate(params):
            param.smCount = counts[index]
            param.coscheduledSmCount = co_counts[index]
            param.preferredCoscheduledSmCount = preferred[index]
            if backfills[index]:
                if param.smCount == 0 and index < count - 1:
                    raise ValueError(
                        "Only the last group may use num_sms=0 and backfill=True"
                    )
                param.flags = _BACKFILL
        resources = (_DevResource * count)()
        remainder = _DevResource()
        _check_musa(
            "muDevSmResourceSplit",
            resources,
            count,
            ct.byref(self._resource),
            ct.byref(remainder),
            0,
            params,
        )
        children = tuple(
            SMPartition(resource, self.device_id, self) for resource in resources
        )
        remaining = None
        if remainder.type == _SM_RESOURCE and remainder.sm.smCount:
            remaining = SMPartition(remainder, self.device_id, self)
        return children, remaining


class GreenContext:
    r"""Wrapper around a MUSA green context.

    This API is experimental and requires MUSA driver 5.3.0 or newer.
    Work should be placed on streams created from the green context:

    .. code-block:: python

        ctx = GreenContext(num_sms=4)
        stream = ctx.Stream()
        with torch.musa.stream(stream):
            result = torch.ones(16, device="musa") + 1
        stream.synchronize()

    Green-context streams are custom MUSA streams. Synchronization with other
    streams is the user's responsibility and should be handled with events or
    ``wait_stream``. Keep the context alive while any of its streams are used.
    """

    def __init__(
        self,
        *,
        num_sms: int | None = None,
        sm_partition: SMPartition | None = None,
        workqueue_scope: str | None = None,
        workqueue_concurrency_limit: int | None = None,
        device_id: int | None = None,
    ) -> None:
        r"""Create a MUSA green context.

        Specify ``num_sms``, ``sm_partition``, or ``workqueue_scope``.
        ``num_sms`` and ``sm_partition`` are mutually exclusive. Either can be
        combined with workqueue configuration.

        Args:
            num_sms (int, optional): Number of SMs to use. When omitted, an
                explicit ``sm_partition`` is used, or all driver-selected
                resources are used when only workqueue configuration is given.
            sm_partition (SMPartition, optional): Existing SM resource to use.
                The context is created on the partition's device.
            workqueue_scope (str, optional): ``"device_ctx"`` or ``"balanced"``.
                Currently unsupported by MUSA; emits a warning before the
                driver resource query.
            workqueue_concurrency_limit (int, optional): Maximum concurrent
                stream-ordered workloads. Requires ``workqueue_scope``.
            device_id (int, optional): Device index. When omitted, the current
                device is used, or the partition's device is used.
        """
        self._device_id = None
        self._green_ctx = None
        self._context = None
        _ensure_supported()

        scope_value = _parse_workqueue_scope(workqueue_scope)
        if scope_value is not None:
            # MUSA does not support workqueue configuration; warn explicitly
            # instead of applying CUDA's separate workqueue version gate.
            _ensure_workqueue_supported()

        if sm_partition is not None and not isinstance(sm_partition, SMPartition):
            raise TypeError("sm_partition must be an SMPartition")
        if num_sms is not None and sm_partition is not None:
            raise ValueError("num_sms and sm_partition are mutually exclusive")
        if num_sms is None and sm_partition is None and scope_value is None:
            raise RuntimeError(
                "At least one of num_sms, sm_partition, or workqueue_scope must be specified"
            )
        if workqueue_concurrency_limit is not None and scope_value is None:
            raise RuntimeError(
                "workqueue_concurrency_limit requires workqueue_scope to be set"
            )

        if sm_partition is not None:
            if device_id is not None and device_id != sm_partition.device_id:
                raise ValueError("device_id must match the SM partition's device")
            device_id = sm_partition.device_id
        elif device_id is None:
            device_id = torch.musa.current_device()

        # Unlike cuda.bindings, MUSA's Python runtime bindings do not expose
        # musaFree(0). Initialize the requested device through its stream API;
        # _lazy_init() alone does not activate a primary context. Always select
        # the requested device: a non-null current context may be on another GPU.
        with torch.musa.device(device_id):
            torch.musa.current_stream(device_id)

        device = _get_device(device_id)
        resources = []
        if sm_partition is not None:
            resources.append(sm_partition._resource)

        if num_sms is not None:
            # MUSA uses ctypes rather than cuda.bindings, so driver calls need
            # explicit output objects and pointers instead of tuple returns.
            sm_resource = _DevResource()
            _check_musa(
                "muDeviceGetDevResource", device, ct.byref(sm_resource), _SM_RESOURCE
            )
            # Validate integers explicitly before passing them to the uint32 ABI.
            if (
                not isinstance(num_sms, int)
                or isinstance(num_sms, bool)
                or not 0 < num_sms <= sm_resource.sm.smCount
            ):
                raise RuntimeError(
                    f"Invalid number of SMs requested for green context: {num_sms} "
                    f"(device has {sm_resource.sm.smCount} SMs)"
                )
            split_result = (_DevResource * 1)()
            nb_groups = ct.c_uint(1)
            _remaining = _DevResource()
            _check_musa(
                "muDevSmResourceSplitByCount",
                split_result,
                ct.byref(nb_groups),
                ct.byref(sm_resource),
                ct.byref(_remaining),
                0,
                num_sms,
            )
            if nb_groups.value != 1:
                raise RuntimeError("Failed to create single SM resource group")
            resources.append(split_result[0])

        if scope_value is not None:
            wq_resource = _get_workqueue_resource(device)
            wq_resource.wqConfig.sharingScope = scope_value
            if workqueue_concurrency_limit is not None:
                # ctypes wraps out-of-range uint32 values; leave zero to the driver.
                if not 0 <= workqueue_concurrency_limit <= 0xFFFFFFFF:
                    raise ValueError("workqueue_concurrency_limit must fit in uint32")
                wq_resource.wqConfig.wqConcurrencyLimit = workqueue_concurrency_limit
            resources.append(wq_resource)

        desc = ct.c_void_p()
        # ctypes requires a contiguous resource array rather than a Python list.
        resource_array = (_DevResource * len(resources))(*resources)
        _check_musa(
            "muDevResourceGenerateDesc", ct.byref(desc), resource_array, len(resources)
        )
        green_ctx = ct.c_void_p()
        _check_musa(
            "muGreenCtxCreate", ct.byref(green_ctx), desc, device, _DEFAULT_STREAM
        )
        try:
            context = ct.c_void_p()
            _check_musa("muCtxFromGreenCtx", ct.byref(context), green_ctx)
            if not context.value:
                raise RuntimeError("Green ctx conversion to regular ctx failed!")
            # Retain the partition because its ctypes metadata can depend on a
            # parent green context remaining alive.
            self._partition_owner = sm_partition
            self._init_from_musa_objects(device_id, green_ctx, context)
        except Exception:
            _check_musa("muGreenCtxDestroy", green_ctx)
            raise

    def __del__(self) -> None:
        green_ctx = getattr(self, "_green_ctx", None)
        if green_ctx is None:
            return
        # ctypes and module globals may already be torn down at interpreter exit.
        if sys is None or sys.is_finalizing():
            return

        # Destroy streams before the green context. Ignore errors to avoid
        # leaking exceptions during __del__.
        end = min(_STREAMS_PER_GREEN_CONTEXT_POOL, self._curr_stream_idx + 1)
        for idx in reversed(range(end)):
            try:
                _check_musa("muStreamDestroy_v2", self._green_ctx_streams[idx])
            except RuntimeError as error:
                warnings.warn(
                    f"Error while destroying green context stream at idx {idx} "
                    f"for green context {green_ctx}: {error}"
                )
        self._green_ctx = None
        try:
            _check_musa("muGreenCtxDestroy", green_ctx)
        except RuntimeError as error:
            warnings.warn(f"Error while destroying green context {green_ctx}: {error}")

    def _init_from_musa_objects(self, device_id: int, green_ctx, context) -> None:
        self._device_id = device_id
        self._context = context
        self._sm_count: int | None = None
        self._parent_stream: torch.musa.Stream | None = None
        self._green_ctx_streams: list[ct.c_void_p | None] = [
            None
        ] * _STREAMS_PER_GREEN_CONTEXT_POOL
        self._curr_stream_idx = -1
        self._stream_lock = threading.Lock()
        self._green_ctx = green_ctx

    @staticmethod
    def split(
        *,
        num_sms: int | Sequence[int] = 0,
        coscheduled_sm_count: int | Sequence[int] = 0,
        preferred_coscheduled_sm_count: int | Sequence[int] = 0,
        backfill: bool | Sequence[bool] = False,
        locality_domain_ids: int | None | Sequence[int | None] = None,
        workqueue_scope: str | None = None,
        workqueue_concurrency_limit: int | None = None,
        device_id: int | None = None,
    ) -> tuple[GreenContext, ...]:
        r"""Create contexts backed by disjoint SM partitions of a device.

        Partition arguments have the same meaning as in
        :meth:`SMPartition.split`. Workqueue options are applied to every
        context. Unassigned SMs are left unused; use :meth:`SMPartition.split`
        directly when the remainder is needed.

        Example::

            a, b = GreenContext.split(
                num_sms=(4, 8), coscheduled_sm_count=2, device_id=0
            )
        """
        source = SMPartition.from_device(device_id)
        partitions, _ = source.split(
            num_sms=num_sms,
            coscheduled_sm_count=coscheduled_sm_count,
            preferred_coscheduled_sm_count=preferred_coscheduled_sm_count,
            backfill=backfill,
            locality_domain_ids=locality_domain_ids,
        )
        return tuple(
            GreenContext(
                sm_partition=partition,
                workqueue_scope=workqueue_scope,
                workqueue_concurrency_limit=workqueue_concurrency_limit,
            )
            for partition in partitions
        )

    @property
    def device_id(self) -> int:
        """Return the device index of this green context."""
        self._ensure_alive()
        if self._device_id is None:
            raise RuntimeError("GreenContext has been destroyed")
        return self._device_id

    @property
    def sm_partition(self) -> SMPartition:
        r"""Return this context's actual SM resource.

        The returned partition retains this context through its owner reference
        and can be subdivided with :meth:`SMPartition.split`.
        """
        self._ensure_alive()
        resource = _DevResource()
        _check_musa(
            "muGreenCtxGetDevResource",
            self._green_ctx,
            ct.byref(resource),
            _SM_RESOURCE,
        )
        return SMPartition(resource, self.device_id, self)

    @property
    def sm_count(self) -> int:
        """Return the actual number of SMs available to this context."""
        self._ensure_alive()
        if self._sm_count is None:
            self._sm_count = self.sm_partition.sm_count
        return self._sm_count

    @property
    def locality_domain_id(self) -> int | None:
        """Return the context's locality domain when supported by MUSA."""
        # MUSA lacks the locality-domain ABI; SMPartition raises explicitly.
        return self.sm_partition.locality_domain_id

    @staticmethod
    def create(
        *,
        num_sms: int | None = None,
        sm_partition: SMPartition | None = None,
        workqueue_scope: str | None = None,
        workqueue_concurrency_limit: int | None = None,
        device_id: int | None = None,
    ) -> GreenContext:
        r"""Create a MUSA green context.

        This compatibility factory delegates to the :class:`GreenContext`
        constructor. See its documentation for argument semantics.
        """
        return GreenContext(
            num_sms=num_sms,
            sm_partition=sm_partition,
            workqueue_scope=workqueue_scope,
            workqueue_concurrency_limit=workqueue_concurrency_limit,
            device_id=device_id,
        )

    @staticmethod
    def max_workqueue_concurrency(device_id: int | None = None) -> int:
        r"""Return the device's maximum workqueue concurrency limit.

        This queries the workqueue configuration resource for the default
        number of concurrent stream-ordered workloads. Currently unsupported
        by MUSA; emits a warning before the driver query, which reports
        ``MUSA_ERROR_NOT_SUPPORTED``.

        Args:
            device_id (int, optional): Device index. When omitted, the current
                device is used.
        """
        _ensure_supported()
        _ensure_workqueue_supported()
        if device_id is None:
            device_id = torch.musa.current_device()

        device = _get_device(device_id)
        wq_resource = _get_workqueue_resource(device)
        return wq_resource.wqConfig.wqConcurrencyLimit

    def _ensure_alive(self) -> None:
        """Raise when the underlying green context has been destroyed."""
        if self._green_ctx is None or self._context is None:
            raise RuntimeError("GreenContext has been destroyed")

    @deprecated(_CONTEXT_STACK_DEPRECATION, category=FutureWarning)
    def set_context(self) -> None:
        r"""Make this green context current on the calling thread.

        Deprecated. Create a stream with :meth:`Stream` and use
        :func:`torch.musa.stream` instead. The previous stream is restored by
        :meth:`pop_context`.
        """
        self._ensure_alive()
        if self._parent_stream is not None:
            raise RuntimeError("set_context called twice before pop_context")
        current_stream = torch.musa.current_stream()

        event = torch.musa.Event()
        event.record(current_stream)

        current_ctx = ct.c_void_p()
        _check_musa("muCtxGetCurrent", ct.byref(current_ctx))
        if not current_ctx.value:
            _check_musa("muCtxSetCurrent", self._context)
        else:
            _check_musa("muCtxPushCurrent_v2", self._context)

        try:
            green_ctx_stream = torch.musa.default_stream(self._device_id)
            event.wait(green_ctx_stream)
            torch.musa.set_stream(green_ctx_stream)
        except Exception:
            # Keep the existing MUSA rollback so failed setup restores both
            # driver context and PyTorch stream and allows set_context to retry.
            popped = ct.c_void_p()
            _check_musa("muCtxPopCurrent_v2", ct.byref(popped))
            torch.musa.set_stream(current_stream)
            raise
        # Commit the saved stream only after setup succeeds, for the same reason.
        self._parent_stream = current_stream

    @deprecated(_CONTEXT_STACK_DEPRECATION, category=FutureWarning)
    def pop_context(self) -> None:
        r"""Pop this context and restore the stream saved by :meth:`set_context`.

        Deprecated. Create a stream with :meth:`Stream` and use
        :func:`torch.musa.stream` instead. This must be called on the matching
        thread after a successful :meth:`set_context`.
        """
        try:
            self._ensure_alive()
            if self._parent_stream is None:
                raise RuntimeError("pop_context called without matching set_context")

            event = torch.musa.Event()
            event.record(torch.musa.current_stream())

            popped = ct.c_void_p()
            _check_musa("muCtxPopCurrent_v2", ct.byref(popped))
            if popped.value != self._context.value:
                raise RuntimeError("expected popped context to be the current ctx")

            event.wait(self._parent_stream)
            torch.musa.set_stream(self._parent_stream)
        finally:
            self._parent_stream = None

    def Stream(self) -> torch.musa.Stream:  # pylint: disable=invalid-name
        r"""Return a stream associated with this green context.

        Use the returned stream with :func:`torch.musa.stream` to run work on
        the green context. Synchronization with other streams is not automatic;
        use MUSA events or ``wait_stream`` as with any custom stream. Calls from
        multiple threads safely share a bounded pool, but streams are reused
        rather than exclusively leased to a caller. The context must remain
        alive while the returned stream is in use.
        """
        self._ensure_alive()
        with self._stream_lock:
            curr_idx = self._curr_stream_idx + 1
            idx = curr_idx % _STREAMS_PER_GREEN_CONTEXT_POOL
            if curr_idx < _STREAMS_PER_GREEN_CONTEXT_POOL:
                green_ctx_stream = ct.c_void_p()
                _check_musa(
                    "muGreenCtxStreamCreate",
                    ct.byref(green_ctx_stream),
                    self._green_ctx,
                    _NON_BLOCKING,
                    0,
                )
                self._green_ctx_streams[idx] = green_ctx_stream
            else:
                green_ctx_stream = self._green_ctx_streams[idx]
            self._curr_stream_idx = curr_idx
        # ctypes exposes the raw handle through .value rather than int(handle).
        return torch.musa.ExternalStream(green_ctx_stream.value, self._device_id)
