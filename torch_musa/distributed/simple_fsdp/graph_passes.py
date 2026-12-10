"""Foundational, numerics-preserving passes for SimpleFSDP FX graphs.

The passes are intentionally independent of a training framework. They accept
the common ``(gm, example_inputs)`` signature and always lint/recompile after a
rewrite. Unsupported graph shapes fail before compiler execution; there is no
eager fallback for the product path.
"""

# Imports inside the pass dispatcher avoid optional-feature import cycles.
# pylint: disable=import-outside-toplevel,invalid-name

from __future__ import annotations

import logging
import math
import operator
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal

import torch
from torch import fx
from torch._functorch._activation_checkpointing import (
    remat_using_tags_for_fwd_loss_bwd_graph_pass as _remat_pass,
)
from torch._functorch.compile_utils import raise_getitems
from torch._inductor.fx_passes import bucketing as _bucketing
from torch.utils.checkpoint import CheckpointPolicy

from .offload_runtime import AO_OPS

_is_backward_node = getattr(_remat_pass, "_is_backward_node")
is_all_gather_into_tensor = _bucketing.is_all_gather_into_tensor
is_all_reduce = _bucketing.is_all_reduce_tensor
is_reduce_scatter_tensor = _bucketing.is_reduce_scatter_tensor
is_wait_tensor = _bucketing.is_wait_tensor

logger = logging.getLogger(__name__)
PARAMETER_GRADIENT_FQNS_META = "parameter_gradient_fqns"
_RECOMPUTE_META = "simple_fsdp_recompute"
_BACKWARD_META = "autograd_backward"
_MODEL_CHECKPOINT_META = "simple_fsdp_model_checkpoint_recompute"
_FSDP_RESHARD_META = "simple_fsdp_reshard_after_forward"
_UPSTREAM_RECOMPUTE_META = "recompute"
_FSDP_UNSHARD_STRUCTURAL_TARGETS = frozenset(
    {
        operator.getitem,
        torch.ops.aten.alias.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.view.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.split.Tensor,
        torch.ops.aten.split_with_sizes.default,
        torch.ops.aten.slice.Tensor,
        torch.ops.aten.permute.default,
        torch.ops.aten.transpose.int,
        torch.ops.aten.t.default,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.constant_pad_nd.default,
        torch.ops.prims.convert_element_type.default,
        torch.ops._c10d_functional.wait_tensor.default,
    }
)
_FORCE_PURE_TARGETS = (
    torch.ops.aten._assert_async.msg,
    torch.ops.aten._assert_async.default,
)


@dataclass(frozen=True)
class SimpleFSDPGraphConfig:
    """Configuration for the supported FX trace and compiler path."""

    memory_policy: Literal["default", "sac_and_offload"] = "sac_and_offload"
    reshard_after_forward: bool = True
    reshard_keep_last_n_layers: int = 0
    activation_recompute_layers: int | None = None
    enable_fsdp_bucketing: bool = True
    enable_fsdp_dense_region_overlap: bool = True
    offload_saved_fsdp_unshard_slices: bool = False
    cpu_offload_prefetch_n_layers: int = 1
    cpu_offload_defer_n_layers: int = 1
    cpu_offload_min_bytes: int = 4096
    cpu_offload_gpu_budget_gb: float = 0.0
    module_bucket_plans: Sequence[str | Sequence[str]] | None = None
    rs_max_inflight: int = -1
    offload_layer_boundaries: bool = False

    def __post_init__(self) -> None:
        if self.memory_policy not in {"default", "sac_and_offload"}:
            raise ValueError(
                "SimpleFSDP memory_policy must be 'default' or "
                f"'sac_and_offload', got {self.memory_policy!r}"
            )
        if self.offload_saved_fsdp_unshard_slices and (
            self.memory_policy != "sac_and_offload" or self.reshard_after_forward
        ):
            raise ValueError(
                "offload_saved_fsdp_unshard_slices requires "
                "memory_policy='sac_and_offload' and reshard_after_forward=False"
            )
        if self.enable_fsdp_dense_region_overlap and not self.enable_fsdp_bucketing:
            raise ValueError("Dense-region overlap requires enable_fsdp_bucketing=True")
        if (
            not isinstance(self.rs_max_inflight, int)
            or isinstance(self.rs_max_inflight, bool)
            or self.rs_max_inflight < -1
        ):
            raise ValueError("rs_max_inflight must be an integer >= -1")
        if not isinstance(self.offload_layer_boundaries, bool):
            raise ValueError("offload_layer_boundaries must be a boolean")
        if (
            not isinstance(self.reshard_keep_last_n_layers, int)
            or isinstance(self.reshard_keep_last_n_layers, bool)
            or self.reshard_keep_last_n_layers < 0
        ):
            raise ValueError(
                "reshard_keep_last_n_layers must be a non-negative integer"
            )
        if (
            isinstance(self.cpu_offload_gpu_budget_gb, bool)
            or not isinstance(self.cpu_offload_gpu_budget_gb, (int, float))
            or not math.isfinite(self.cpu_offload_gpu_budget_gb)
            or self.cpu_offload_gpu_budget_gb < 0
        ):
            raise ValueError(
                "cpu_offload_gpu_budget_gb must be a finite, non-negative GiB budget"
            )
        if self.cpu_offload_prefetch_n_layers < 0:
            raise ValueError("cpu_offload_prefetch_n_layers must be non-negative")
        if self.cpu_offload_defer_n_layers < 0:
            raise ValueError("cpu_offload_defer_n_layers must be non-negative")
        if (
            not isinstance(self.cpu_offload_min_bytes, int)
            or isinstance(self.cpu_offload_min_bytes, bool)
            or self.cpu_offload_min_bytes < 0
        ):
            raise ValueError("cpu_offload_min_bytes must be a non-negative integer")
        if (
            self.activation_recompute_layers is not None
            and self.activation_recompute_layers < 0
        ):
            raise ValueError("activation_recompute_layers must be non-negative")


@dataclass(frozen=True)
class CollectiveRecord:
    """Stable diagnostic record for one functional collective node."""

    name: str
    kind: str
    target: str
    args: tuple[str, ...]
    kwargs: tuple[tuple[str, str], ...]
    users: tuple[str, ...]
    wait_users: tuple[str, ...]
    metadata: dict[str, Any]
    returns: str = ""


@dataclass(frozen=True)
class GraphContract:
    """Structural counts used to verify semantics-preserving rewrites."""

    node_count: int
    output_count: int
    collective_counts: tuple[tuple[str, int], ...]
    wait_dependencies: tuple[tuple[str, str], ...]
    output_targets: tuple[str, ...]
    output_signatures: tuple[str, ...] = ()
    gradient_count: int = 0
    gradient_signatures: tuple[str, ...] = ()


def _value_summary(value: Any) -> str:
    if isinstance(value, fx.Node):
        return value.name
    if isinstance(value, torch.Tensor):
        return f"Tensor(shape={tuple(value.shape)}, dtype={value.dtype})"
    return repr(value)


def _hashable_signature_value(value: Any) -> Any:
    """Normalize symbolic collective arguments for dictionary keys."""
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _output_signature(value: Any) -> str:
    """Return a rewrite-stable signature for one graph output value."""
    if not isinstance(value, fx.Node):
        return type(value).__name__

    # These operations are identity wrappers in the foundational pipeline. By
    # following them, output checks remain meaningful when a pass removes the
    # wrapper and exposes its input node under a different FX name.
    identity_targets = {
        torch.ops.aten.alias.default,
        torch.ops.aten.detach.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
    }
    if value.target in identity_targets and value.args:
        return _output_signature(value.args[0])
    if value.target is torch.ops.aten.t.default and value.args:
        source = value.args[0]
        if isinstance(source, fx.Node) and source.target is torch.ops.aten.t.default:
            return _output_signature(source.args[0])
    return f"{value.op}:{str(value.target)}"


def _collective_kind(node: fx.Node) -> str | None:
    if is_all_gather_into_tensor(node):
        return "all_gather"
    if is_reduce_scatter_tensor(node):
        return "reduce_scatter"
    if is_all_reduce(node):
        return "all_reduce"
    if is_wait_tensor(node):
        return "wait"
    return None


def _is_all_gather_node(node: fx.Node) -> bool:
    return node.target in {
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        torch.ops._c10d_functional.all_gather_into_tensor_out.default,
    }


def _is_all_gather_wait_node(node: fx.Node) -> bool:
    if not is_wait_tensor(node) or not node.args:
        return False
    source = node.args[0]
    return isinstance(source, fx.Node) and _is_all_gather_node(source)


def _is_resharded_all_gather_node(node: fx.Node) -> bool:
    """Return whether this collective belongs to a resharded unshard chain."""
    if not node.meta.get(_FSDP_RESHARD_META, False):
        return False
    return _is_all_gather_node(node) or _is_all_gather_wait_node(node)


def _is_sac_reload_target(node: fx.Node) -> bool:
    """Return whether SAC must preserve this value for an AO reload."""
    return (
        node.target in {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
        or _is_all_gather_node(node)
        or _is_all_gather_wait_node(node)
        or (
            node.meta.get(_FSDP_RESHARD_META, False)
            and node.target in _FSDP_UNSHARD_STRUCTURAL_TARGETS
        )
        or "scaled_dot_product_attention_flash_musa" in str(node.target)
    )


def collectives_in_graph(gm: fx.GraphModule) -> tuple[CollectiveRecord, ...]:
    """Return actual collective targets, arguments, returns, and metadata."""
    records: list[CollectiveRecord] = []
    for node in gm.graph.nodes:
        kind = _collective_kind(node)
        if kind is None:
            continue
        wait_users = tuple(user.name for user in node.users if is_wait_tensor(user))
        metadata = {
            key: value
            for key, value in node.meta.items()
            if key in {"val", "tensor_meta", "stack_trace", "custom"}
        }
        records.append(
            CollectiveRecord(
                name=node.name,
                kind=kind,
                target=str(node.target),
                args=tuple(_value_summary(arg) for arg in node.args),
                kwargs=tuple(
                    (key, _value_summary(value))
                    for key, value in sorted(node.kwargs.items())
                ),
                returns=_value_summary(node.meta.get("val", node)),
                users=tuple(user.name for user in node.users),
                wait_users=wait_users,
                metadata=metadata,
            )
        )
    return tuple(records)


def graph_contract(gm: fx.GraphModule) -> GraphContract:
    """Capture node, output, collective, and wait dependency structure."""
    records = collectives_in_graph(gm)
    counts = Counter(record.kind for record in records)
    waits = tuple(
        (record.name, record.args[0])
        for record in records
        if record.kind == "wait" and record.args
    )
    output_nodes = [node for node in gm.graph.nodes if node.op == "output"]
    output = output_nodes[0] if output_nodes else None
    output_values = output.args[0] if output is not None else ()
    if not isinstance(output_values, (tuple, list)):
        output_values = (output_values,)
    output_targets = tuple(
        value.name if isinstance(value, fx.Node) else repr(value)
        for value in output_values
    )
    output_signatures = tuple(_output_signature(value) for value in output_values)
    gradient_values = output_values[1:] if len(output_values) > 1 else ()
    return GraphContract(
        node_count=sum(1 for _ in gm.graph.nodes),
        output_count=len(output_values),
        collective_counts=tuple(sorted(counts.items())),
        wait_dependencies=waits,
        output_targets=output_targets,
        output_signatures=output_signatures,
        gradient_count=len(gradient_values),
        gradient_signatures=tuple(
            _output_signature(value) for value in gradient_values
        ),
    )


def assert_graph_contract(
    before: GraphContract,
    after: GraphContract,
    *,
    allow_collective_count_change: bool = False,
) -> None:
    """Assert that a graph rewrite preserves its observable structure."""
    if before.output_count != after.output_count:
        raise AssertionError(
            f"graph output count changed: {before.output_count} -> {after.output_count}"
        )
    if before.output_signatures != after.output_signatures:
        raise AssertionError(
            "graph output structure changed: "
            f"{before.output_signatures} -> {after.output_signatures}"
        )
    if before.gradient_count != after.gradient_count:
        raise AssertionError(
            f"gradient output count changed: {before.gradient_count} -> "
            f"{after.gradient_count}"
        )
    if before.gradient_signatures != after.gradient_signatures:
        raise AssertionError(
            "gradient output structure changed: "
            f"{before.gradient_signatures} -> {after.gradient_signatures}"
        )
    if (
        not allow_collective_count_change
        and before.collective_counts != after.collective_counts
    ):
        raise AssertionError(
            "collective counts changed: "
            f"{before.collective_counts} -> {after.collective_counts}"
        )
    if (
        not allow_collective_count_change
        and before.wait_dependencies != after.wait_dependencies
    ):
        raise AssertionError(
            "wait dependencies changed: "
            f"{before.wait_dependencies} -> {after.wait_dependencies}"
        )


def _finish_pass(gm: fx.GraphModule, pass_name: str, changed: bool) -> fx.GraphModule:
    if changed:
        gm.graph.lint()
        gm.recompile()
        logger.debug("%s rewrote the graph", pass_name)
    return gm


def _annotate_reduce_grad_path(gradient: fx.Node, parameter_fqn: str) -> None:
    module_fqn = parameter_fqn.rsplit(".", 1)[0]
    pending = [gradient]
    visited: set[fx.Node] = set()
    while pending:
        node = pending.pop()
        if node in visited:
            continue
        visited.add(node)
        if is_reduce_scatter_tensor(node):
            custom = node.meta.get("custom")
            custom = dict(custom) if isinstance(custom, dict) else {}
            custom.setdefault("module_fqn", module_fqn)
            custom.setdefault("fsdp_param_fqn", parameter_fqn)
            node.meta["custom"] = custom
            continue
        pending.extend(node.all_input_nodes)


def remove_parameter_gradient_markers_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Erase alias markers after moving parameter FQNs to gradient values."""
    del example_inputs
    changed = False
    for marker in list(gm.graph.nodes):
        if not (
            marker.op == "call_function"
            and marker.target is torch.ops.aten.alias.default
            and PARAMETER_GRADIENT_FQNS_META in marker.meta.get("custom", {})
        ):
            continue
        gradient = marker.args[0]
        if not isinstance(gradient, fx.Node):
            raise ValueError(f"gradient marker {marker.name} has no input node")
        custom = gradient.meta.setdefault("custom", {})
        existing = custom.get(PARAMETER_GRADIENT_FQNS_META, ())
        marker_fqns = marker.meta["custom"][PARAMETER_GRADIENT_FQNS_META]
        if not isinstance(existing, tuple) or not isinstance(marker_fqns, tuple):
            raise ValueError("gradient marker metadata must contain tuple FQNs")
        for parameter_fqn in marker_fqns:
            _annotate_reduce_grad_path(gradient, parameter_fqn)
        custom[PARAMETER_GRADIENT_FQNS_META] = tuple(
            dict.fromkeys((*existing, *marker_fqns))
        )
        marker.replace_all_uses_with(gradient)
        gm.graph.erase_node(marker)
        changed = True
    return _finish_pass(gm, "remove_parameter_gradient_markers_pass", changed)


def _is_impure(node: fx.Node) -> bool:
    if node.op == "call_function" and node.target in _FORCE_PURE_TARGETS:
        return False
    return node.is_impure()


def eliminate_dead_code_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Remove unused pure nodes while preserving collectives and mutations."""
    del example_inputs
    changed = gm.graph.eliminate_dead_code(is_impure_node=_is_impure)
    return _finish_pass(gm, "eliminate_dead_code_pass", changed)


def remove_detach_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Remove autograd-only detach nodes from the traced graph."""
    del example_inputs
    changed = False
    for node in list(gm.graph.nodes):
        if node.op == "call_function" and node.target is torch.ops.aten.detach.default:
            node.replace_all_uses_with(node.args[0])
            gm.graph.erase_node(node)
            changed = True
    return _finish_pass(gm, "remove_detach_pass", changed)


_IDENTITY_VIEW_TARGETS = {
    torch.ops.aten.view.default,
    torch.ops.aten.reshape.default,
    torch.ops.aten._unsafe_view.default,
}


def remove_identity_view_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Drop view/reshape nodes whose fake metadata proves equal shape."""
    del example_inputs
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target not in _IDENTITY_VIEW_TARGETS:
            continue
        source = node.args[0]
        source_value = source.meta.get("val") if isinstance(source, fx.Node) else None
        output_value = node.meta.get("val")
        if not isinstance(source_value, torch.Tensor) or not isinstance(
            output_value, torch.Tensor
        ):
            continue
        if source_value.shape == output_value.shape:
            node.replace_all_uses_with(source)
            gm.graph.erase_node(node)
            changed = True
    return _finish_pass(gm, "remove_identity_view_pass", changed)


def remove_b2b_transpose_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Collapse adjacent transpose pairs that cancel each other."""
    del example_inputs
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not torch.ops.aten.t.default:
            continue
        source = node.args[0]
        if isinstance(source, fx.Node) and source.target is torch.ops.aten.t.default:
            node.replace_all_uses_with(source.args[0])
            gm.graph.erase_node(node)
            if not source.users:
                gm.graph.erase_node(source)
            changed = True
    return _finish_pass(gm, "remove_b2b_transpose_pass", changed)


def remove_identity_slice_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Remove static slices that select an entire tensor dimension."""
    del example_inputs
    changed = False
    for node in list(gm.graph.nodes):
        if node.op != "call_function" or node.target is not torch.ops.aten.slice.Tensor:
            continue
        args = node.args
        source = args[0]
        if not isinstance(source, fx.Node):
            continue
        dim = args[1] if len(args) > 1 else 0
        start = args[2] if len(args) > 2 else 0
        end = args[3] if len(args) > 3 else sys.maxsize
        step = args[4] if len(args) > 4 else 1
        value = source.meta.get("val")
        if (
            isinstance(value, torch.Tensor)
            and isinstance(dim, int)
            and isinstance(start, int)
            and isinstance(end, int)
            and isinstance(step, int)
            and start == 0
            and step == 1
            and end >= value.shape[dim]
        ):
            node.replace_all_uses_with(source)
            gm.graph.erase_node(node)
            changed = True
    return _finish_pass(gm, "remove_identity_slice_pass", changed)


def normalize_view_ops_as_reshape(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Normalize view targets to the canonical reshape overload."""
    del example_inputs
    changed = False
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in {
            torch.ops.aten.view.default,
            torch.ops.aten._unsafe_view.default,
        }:
            node.target = torch.ops.aten.reshape.default
            changed = True
    return _finish_pass(gm, "normalize_view_ops_as_reshape", changed)


def canonicalize_graph_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Apply the numerics-preserving foundational graph cleanup passes."""
    for pass_fn in (
        remove_detach_pass,
        remove_identity_view_pass,
        remove_b2b_transpose_pass,
        remove_identity_slice_pass,
        normalize_view_ops_as_reshape,
    ):
        gm = pass_fn(gm, example_inputs)
    return gm


_SHAPE_QUERY_TARGETS = frozenset(
    {
        torch.ops.aten.sym_size.int,
        torch.ops.aten.sym_size.default,
        torch.ops.aten.sym_numel.default,
        torch.ops.aten.sym_stride.int,
        torch.ops.aten.sym_stride.default,
    }
)


def _is_shape_query_node(node: fx.Node) -> bool:
    return node.op == "call_function" and node.target in _SHAPE_QUERY_TARGETS


def normalize_collective_shape_users_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Retarget shape-only users of functional collectives onto their wait.

    ``make_fx`` can record ``sym_size`` / ``sym_numel`` / ``sym_stride`` against
    the async collective result. TorchTitan's FSDP matcher and upstream
    ``merge_all_gather_bucket`` both require that collective to have only its
    schedulable wait user. Shape queries read metadata of the same tensor, so
    moving them onto the wait preserves symbolic shape semantics without
    changing collective behavior.
    """
    del example_inputs
    changed = False
    for node in list(gm.graph.nodes):
        if _collective_kind(node) not in {
            "all_gather",
            "reduce_scatter",
            "all_reduce",
        }:
            continue
        users = list(node.users)
        wait_users = [user for user in users if is_wait_tensor(user)]
        if len(wait_users) != 1:
            continue
        wait = wait_users[0]
        shape_users = [user for user in users if _is_shape_query_node(user)]
        if not shape_users:
            continue
        other_users = [
            user for user in users if user is not wait and user not in shape_users
        ]
        if other_users:
            raise ValueError(
                "Functional collective "
                f"{node.name} has non-wait users that are not shape queries: "
                f"{[user.name for user in other_users]}"
            )
        insertion_point = wait
        for user in shape_users:
            user.replace_input_with(node, wait)
            insertion_point.append(user)
            insertion_point = user
            changed = True
        print(
            f"[SimpleFSDP][Graph] retargeted {len(shape_users)} shape user(s) "
            f"of {node.name} onto {wait.name}",
            flush=True,
        )
    return _finish_pass(gm, "normalize_collective_shape_users_pass", changed)


def deduplicate_fsdp_unshard_chains_pass(
    gm: fx.GraphModule, example_inputs: Any = None
) -> fx.GraphModule:
    """Share equivalent unshard chains within one execution region.

    The tracer can contain an original checkpoint replay chain and a graph
    rematerialization chain for the same state parameter. They are equivalent
    only within the same forward or backward region. Grouping by state
    placeholder makes this pass linear in the graph size and avoids retaining a
    second chain that bucketing would otherwise leave unmerged.
    """
    del example_inputs
    nodes = list(gm.graph.nodes)
    order = {node: index for index, node in enumerate(nodes)}
    output_values = _graph_output_values(gm)
    loss = output_values[0] if output_values else None
    loss_index = order.get(loss, len(nodes)) if loss is not None else len(nodes)
    placeholder_cache: dict[fx.Node, tuple[fx.Node, ...]] = {}

    def placeholder_signature(node: fx.Node) -> tuple[fx.Node, ...]:
        cached = placeholder_cache.get(node)
        if cached is not None:
            return cached
        if node.op == "placeholder":
            result = (node,)
        else:
            values: list[fx.Node] = []
            for input_node in node.all_input_nodes:
                for placeholder in placeholder_signature(input_node):
                    if placeholder not in values:
                        values.append(placeholder)
            result = tuple(values)
        placeholder_cache[node] = result
        return result

    groups: dict[tuple[str, fx.Node, Any, Any, Any], list[fx.Node]] = defaultdict(list)
    for node in nodes:
        if not is_all_gather_into_tensor(node):
            continue
        signature = placeholder_signature(node)
        if len(signature) == 1:
            region = "backward" if order.get(node, -1) > loss_index else "forward"
            value = node.meta.get("val")
            dtype = value.dtype if isinstance(value, torch.Tensor) else None
            groups[
                (
                    region,
                    signature[0],
                    _hashable_signature_value(node.args[1]),
                    _hashable_signature_value(node.args[2]),
                    dtype,
                )
            ].append(node)

    removable: set[fx.Node] = set()
    for records in groups.values():
        canonical = records[0]
        canonical_wait = next(
            (user for user in canonical.users if is_wait_tensor(user)), None
        )
        if canonical_wait is None:
            continue
        canonical_value = canonical.meta.get("val")
        for duplicate in records[1:]:
            duplicate_wait = next(
                (user for user in duplicate.users if is_wait_tensor(user)),
                None,
            )
            if duplicate_wait is None:
                continue
            duplicate_value = duplicate.meta.get("val")
            if (
                isinstance(canonical_value, torch.Tensor)
                and isinstance(duplicate_value, torch.Tensor)
                and (
                    canonical_value.shape != duplicate_value.shape
                    or canonical_value.dtype != duplicate_value.dtype
                )
            ):
                continue

            # Redirect metadata users on the collective before replacing the
            # waited data path. This keeps shape expressions from pinning the
            # duplicate result.
            for user in list(duplicate.users):
                if user is not duplicate_wait:
                    user.replace_input_with(duplicate, canonical)
            duplicate_wait.replace_all_uses_with(canonical_wait)
            removable.update({duplicate, duplicate_wait})

    if not removable:
        return gm

    def is_impure_for_dedup(node: fx.Node) -> bool:
        return False if node in removable else node.is_impure()

    gm.graph.eliminate_dead_code(is_impure_node=is_impure_for_dedup)
    return _finish_pass(gm, "deduplicate_fsdp_unshard_chains_pass", True)


def _graph_output_values(gm: fx.GraphModule) -> tuple[fx.Node, ...] | None:
    output = next((node for node in gm.graph.nodes if node.op == "output"), None)
    if output is None or not output.args:
        return None
    values = output.args[0]
    if not isinstance(values, (tuple, list)):
        return None
    return tuple(value for value in values if isinstance(value, fx.Node))


def _mark_backward_region(gm: fx.GraphModule) -> tuple[list[fx.Node], int] | None:
    """Mark the explicit-gradient suffix emitted by ``autograd.grad``.

    The MUSA make_fx tracer emits a complete step as ``[loss, *grads]``.  Some
    PyTorch versions do not attach ``autograd_backward`` metadata while tracing
    ``torch.autograd.grad`` outside Dynamo, so the output ordering is the stable
    boundary available to the backend.  Nodes after the loss are the backward
    region in this graph shape; ordinary single-output graphs are left alone.
    """
    output_values = _graph_output_values(gm)
    if output_values is None or len(output_values) < 2:
        return None
    loss = output_values[0]
    nodes = list(gm.graph.nodes)
    try:
        loss_index = nodes.index(loss)
    except ValueError:
        return None
    backward_nodes: list[fx.Node] = []
    for node in nodes[loss_index + 1 :]:
        if node.op == "call_function":
            # A deferred forward offload wait may intentionally sit after the
            # loss and immediately before the backward region.  It is still a
            # forward lifetime operation: marking it as backward would make
            # selective rematerialization rewrite its keepalive input to the
            # backward wait, creating a reload -> wait cycle.
            if (
                node.target is AO_OPS.wait_tensor.default
                and node.args
                and isinstance(node.args[0], fx.Node)
                and node.args[0].target is AO_OPS.offload.default
            ):
                continue
            node.meta[_BACKWARD_META] = True
            backward_nodes.append(node)
    return backward_nodes, loss_index


def _is_checkpoint_marker(node: fx.Node) -> bool:
    """Return whether ``node`` is the zero-size marker emitted by checkpoint."""
    if (
        node.op != "call_function"
        or node.target is not torch.ops.aten.empty.memory_format
    ):
        return False
    value = node.meta.get("val")
    return isinstance(value, torch.Tensor) and value.numel() == 0


def _mark_model_checkpoint_recompute(gm: fx.GraphModule) -> bool:
    """Remember model checkpointing before dead-code elimination removes markers.

    Non-reentrant ``torch.utils.checkpoint`` lowers to two zero-size ``empty``
    nodes per checkpointed region.  They are intentionally unused and are
    removed by the normal DCE pass, so the presence bit must be captured before
    the foundational pipeline starts.  The bit is graph metadata rather than a
    new graph node and therefore survives DCE and compiler wrapping.
    """
    if gm.meta.get(_MODEL_CHECKPOINT_META, False):
        return True
    found = any(
        _is_checkpoint_marker(node)
        for module in gm.modules()
        if isinstance(module, fx.GraphModule)
        for node in module.graph.nodes
    )
    if found:
        gm.meta[_MODEL_CHECKPOINT_META] = True
    return found


def _is_fsdp_unshard_all_gather(
    node: fx.Node,
    state_placeholders: set[fx.Node] | None,
) -> bool:
    """Return whether an all-gather consumes one state placeholder chain."""
    if not is_all_gather_into_tensor(node) or not node.args:
        return False
    pending = [node.args[0]]
    visited: set[fx.Node] = set()
    while pending:
        current = pending.pop()
        if not isinstance(current, fx.Node) or current in visited:
            continue
        if current.op == "placeholder":
            return state_placeholders is None or current in state_placeholders
        visited.add(current)
        if (
            current.target in _FSDP_UNSHARD_STRUCTURAL_TARGETS
            or current.target is torch.ops.aten.cat.default
        ):
            pending.extend(current.all_input_nodes)
    return False


def _is_fsdp_unshard_slice(
    node: fx.Node, state_placeholders: set[fx.Node] | None
) -> bool:
    if node.target is not torch.ops.aten.slice.Tensor or node.args[1:4] != (0, 0, 1):
        return False
    pending = list(node.all_input_nodes)
    visited: set[fx.Node] = set()
    while pending:
        parent = pending.pop()
        if parent in visited:
            continue
        visited.add(parent)
        if _is_fsdp_unshard_all_gather(parent, state_placeholders):
            return True
        if parent.target in _FSDP_UNSHARD_STRUCTURAL_TARGETS:
            pending.extend(parent.all_input_nodes)
    return False


def _mark_reshard_node(node: fx.Node) -> bool:
    if node.meta.get(_RECOMPUTE_META) == CheckpointPolicy.MUST_SAVE:
        return False
    node.meta[_RECOMPUTE_META] = CheckpointPolicy.MUST_RECOMPUTE
    node.meta[_UPSTREAM_RECOMPUTE_META] = CheckpointPolicy.PREFER_RECOMPUTE
    node.meta[_FSDP_RESHARD_META] = True
    return True


def _mark_unshard_chain(root: fx.Node) -> int:
    """Mark only the structural input/output chain around one all-gather."""
    marked = 0
    forward: list[fx.Node] = [root]
    seen: set[fx.Node] = set()
    while forward:
        node = forward.pop()
        if node in seen:
            continue
        seen.add(node)
        if _mark_reshard_node(node):
            marked += 1
        for user in node.users:
            if (
                user.op == "call_function"
                and user.target in _FSDP_UNSHARD_STRUCTURAL_TARGETS
            ):
                forward.append(user)

    backward: list[fx.Node] = list(root.all_input_nodes)
    seen.clear()
    while backward:
        node = backward.pop()
        if node in seen or node.op in {"placeholder", "get_attr"}:
            continue
        seen.add(node)
        if not (
            node.op == "call_function"
            and node.target in _FSDP_UNSHARD_STRUCTURAL_TARGETS
        ):
            continue
        if _mark_reshard_node(node):
            marked += 1
        backward.extend(node.all_input_nodes)
    return marked


def _layer_scope(node: fx.Node) -> tuple[str, int] | None:
    """Return a numbered transformer-layer scope from module metadata."""
    custom = node.meta.get("custom")
    fqn = custom.get("module_fqn") if isinstance(custom, dict) else None
    if not isinstance(fqn, str):
        return None
    parts = fqn.split(".")
    for index, part in enumerate(parts[:-1]):
        if part in {"blocks", "layers"} and parts[index + 1].isdigit():
            return part, int(parts[index + 1])
    return None


def _is_graph_epilogue(node: fx.Node) -> bool:
    custom = node.meta.get("custom")
    fqn = custom.get("module_fqn") if isinstance(custom, dict) else None
    return isinstance(fqn, str) and fqn.startswith(("loss", "lm_head"))


def _mark_layer_consumers(
    gm: fx.GraphModule,
    loss_index: int,
    *,
    keep_high_compute_offload: bool = False,
    kept_layer_scopes: frozenset[tuple[str, int]] = frozenset(),
) -> tuple[int, int]:
    """Mark layer-local forward paths that feed backward values.

    This is the graph analogue of TorchTitan's layer-boundary memory policy.
    It follows module FQN scopes, so a shared value crossing two layers is not
    replayed speculatively.
    """
    nodes = list(gm.graph.nodes)
    forward_nodes = nodes[:loss_index]
    scopes: dict[fx.Node, frozenset[tuple[str, int]]] = {}
    for node in forward_nodes:
        inherited: set[tuple[str, int]] = set()
        for input_node in node.all_input_nodes:
            inherited.update(scopes.get(input_node, ()))
        own_scope = _layer_scope(node)
        if own_scope is not None:
            inherited = (
                {own_scope}
                if not inherited
                else {scope for scope in inherited if scope == own_scope}
            )
        if inherited:
            scopes[node] = frozenset(inherited)

    marked = 0
    kept_high_compute = 0
    visited: set[tuple[fx.Node, tuple[str, int]]] = set()

    def mark_path(node: fx.Node, scope: tuple[str, int]) -> None:
        nonlocal marked, kept_high_compute
        key = (node, scope)
        if key in visited:
            return
        visited.add(key)
        if node.op != "call_function" or _is_backward_node(node):
            return
        if _is_graph_epilogue(node):
            return
        if not node.meta.get(_FSDP_RESHARD_META, False):
            node_scopes = scopes.get(node, frozenset())
            if scope not in node_scopes or len(node_scopes) != 1:
                return
        keep_high_compute = (
            keep_high_compute_offload
            and not node.meta.get(_FSDP_RESHARD_META, False)
            and node.target in {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
        )
        if keep_high_compute:
            kept_high_compute += 1
        elif node.meta.get(_FSDP_RESHARD_META, False) or not _must_save_for_remat(node):
            if _mark_reshard_node(node):
                marked += 1
        for input_node in node.all_input_nodes:
            if input_node.meta.get(_FSDP_RESHARD_META, False) or scope in scopes.get(
                input_node, ()
            ):
                mark_path(input_node, scope)

    for node in forward_nodes:
        if not any(_is_backward_node(user) for user in node.users):
            continue
        node_scopes = scopes.get(node, frozenset())
        if len(node_scopes) != 1:
            continue
        scope = next(iter(node_scopes))
        if scope not in kept_layer_scopes:
            mark_path(node, scope)
    return marked, kept_high_compute


def fsdp_reshard_after_forward_pass(
    gm: fx.GraphModule,
    example_inputs: Any = None,
    *,
    state_fqns: list[str] | None = None,
    keep_high_compute_offload: bool = False,
    keep_last_n_layers: int = 0,
) -> fx.GraphModule:
    """Tag forward FSDP unshards for graph-level reshard and replay.

    The graph tracer represents an unsharded parameter as ordinary tensors.
    A runtime hook cannot safely release that storage after tracing because
    compiler aliases own its lifetime. The graph equivalent is to mark the
    structural unshard chain for recomputation; the remat pass then creates an
    independent backward all-gather chain.
    """
    del example_inputs
    marked_region = _mark_backward_region(gm)
    loss_index = (
        marked_region[1] if marked_region is not None else len(list(gm.graph.nodes))
    )
    kept_layer_scopes = (
        frozenset(
            sorted(
                {
                    scope
                    for node in gm.graph.nodes
                    if (scope := _layer_scope(node)) is not None
                },
                key=lambda scope: scope[1],
            )[-keep_last_n_layers:]
        )
        if keep_last_n_layers
        else frozenset()
    )
    state_placeholders = None
    state_module_fqns: dict[fx.Node, str] = {}
    if state_fqns is not None:
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        state_placeholders = set(placeholders[: len(state_fqns)])
        state_module_fqns = {
            placeholder: fqn.rsplit(".", 1)[0]
            for placeholder, fqn in zip(placeholders, state_fqns, strict=False)
            if "." in fqn
        }
    marked_roots = 0
    marked_nodes = 0
    kept_high_compute = 0
    for node in gm.graph.nodes:
        if node.op != "call_function" or _is_backward_node(node):
            continue
        if _is_fsdp_unshard_all_gather(node, state_placeholders):
            if not _layer_scope(node):
                pending = list(node.all_input_nodes)
                seen_inputs: set[fx.Node] = set()
                input_fqn = ""
                while pending:
                    input_node = pending.pop()
                    if input_node in seen_inputs:
                        continue
                    seen_inputs.add(input_node)
                    if input_node in state_module_fqns:
                        input_fqn = state_module_fqns[input_node]
                        break
                    pending.extend(input_node.all_input_nodes)
                if input_fqn:
                    custom = node.meta.get("custom")
                    custom = dict(custom) if isinstance(custom, dict) else {}
                    custom["module_fqn"] = input_fqn
                    node.meta["custom"] = custom
            if _layer_scope(node) in kept_layer_scopes:
                continue
            marked_roots += 1
            marked_nodes += _mark_unshard_chain(node)
    if marked_roots:
        marked_consumers, kept_high_compute = _mark_layer_consumers(
            gm,
            loss_index,
            keep_high_compute_offload=keep_high_compute_offload,
            kept_layer_scopes=kept_layer_scopes,
        )
        marked_nodes += marked_consumers
        logger.debug(
            "SimpleFSDP reshard policy tagged %d forward unshards (%d nodes)",
            marked_roots,
            marked_nodes,
        )
        if kept_high_compute:
            logger.info(
                "SimpleFSDP reshard kept %d mm/addmm outputs saveable for "
                "high-compute offload",
                kept_high_compute,
            )
    return gm


def _is_marked_for_remat(node: fx.Node) -> bool:
    return node.meta.get(_RECOMPUTE_META) == CheckpointPolicy.MUST_RECOMPUTE or (
        node.meta.get(_UPSTREAM_RECOMPUTE_META)
        in (CheckpointPolicy.PREFER_RECOMPUTE, CheckpointPolicy.MUST_RECOMPUTE)
    )


def _must_save_for_remat(node: fx.Node) -> bool:
    """Keep communication and nondeterministic values out of recomputation."""
    if _collective_kind(node) is not None:
        return True
    tags = getattr(node.target, "tags", ())
    # MUSA flash attention is conservatively tagged as seeded-nondeterministic,
    # even when dropout_p is zero (the Wan path).  With no dropout the kernel
    # has no RNG-dependent output, so recomputing it is numerically stable and
    # is required to release its Q/K/V and auxiliary tensors before backward.
    # Keep the generic seeded-op rule for every other operator.
    is_zero_dropout_flash_attention = (
        str(node.target).endswith("_scaled_dot_product_attention_flash_musa.default")
        and node.kwargs.get("dropout_p", node.args[4] if len(node.args) > 4 else 0.0)
        == 0.0
    )
    if (
        torch.Tag.nondeterministic_seeded in tags
        and not is_zero_dropout_flash_attention
    ):
        return True
    if node.target in {
        torch.ops.aten.sym_size.int,
        torch.ops.aten.sym_numel.default,
        torch.ops.aten.sym_stride.int,
    }:
        return True
    return False


def tag_activation_remat_policy_pass(
    gm: fx.GraphModule,
    example_inputs: Any = None,
    *,
    activation_recompute_layers: int | None = None,
    memory_policy: Literal["default", "sac_and_offload"] = "default",
    offload_layer_boundaries: bool = False,
) -> fx.GraphModule:
    """Apply TorchTitan-style save/recompute tags before offload and remat."""
    del example_inputs
    if memory_policy not in {"default", "sac_and_offload"}:
        raise ValueError(f"Unsupported SimpleFSDP memory policy: {memory_policy!r}")
    if gm.meta.get(_MODEL_CHECKPOINT_META, False):
        return gm

    marked_region = _mark_backward_region(gm)
    loss_index = (
        marked_region[1] if marked_region is not None else len(list(gm.graph.nodes))
    )
    forward_nodes = list(gm.graph.nodes)[:loss_index]

    for node in forward_nodes:
        if node.op != "call_function" or _is_backward_node(node):
            continue
        if _is_graph_epilogue(node):
            node.meta.pop(_RECOMPUTE_META, None)
            node.meta.pop(_UPSTREAM_RECOMPUTE_META, None)
            continue
        scope = _layer_scope(node)
        if activation_recompute_layers is not None and (
            scope is None or scope[1] >= activation_recompute_layers
        ):
            node.meta.pop(_RECOMPUTE_META, None)
            node.meta.pop(_UPSTREAM_RECOMPUTE_META, None)
            continue

        if node.target in (
            operator.getitem,
            torch.ops._c10d_functional.wait_tensor.default,
        ):
            parent = node.args[0] if node.args else None
            if isinstance(parent, fx.Node) and _is_resharded_all_gather_node(parent):
                # Resharding releases the unsharded parameter storage, so its
                # all-gather must be replayed instead of retained.
                policy = CheckpointPolicy.MUST_RECOMPUTE
            elif isinstance(parent, fx.Node) and _RECOMPUTE_META in parent.meta:
                policy = parent.meta[_RECOMPUTE_META]
            elif node.meta.get(_FSDP_RESHARD_META, False):
                policy = CheckpointPolicy.MUST_RECOMPUTE
            elif memory_policy == "sac_and_offload":
                policy = (
                    CheckpointPolicy.MUST_SAVE
                    if _is_sac_reload_target(node)
                    or (isinstance(parent, fx.Node) and _is_sac_reload_target(parent))
                    else CheckpointPolicy.MUST_RECOMPUTE
                )
            else:
                policy = CheckpointPolicy.MUST_SAVE
        elif isinstance(node.meta.get("val"), torch.SymInt):
            policy = CheckpointPolicy.MUST_SAVE
        elif _is_resharded_all_gather_node(node):
            policy = CheckpointPolicy.MUST_RECOMPUTE
        elif (
            memory_policy == "sac_and_offload"
            and "scaled_dot_product_attention_flash_musa" in str(node.target)
        ):
            policy = CheckpointPolicy.MUST_SAVE
        elif node.meta.get(_FSDP_RESHARD_META, False):
            policy = CheckpointPolicy.MUST_RECOMPUTE
        elif memory_policy == "sac_and_offload":
            if _is_sac_reload_target(node):
                policy = CheckpointPolicy.MUST_SAVE
            else:
                policy = CheckpointPolicy.MUST_RECOMPUTE
        elif _must_save_for_remat(node):
            policy = CheckpointPolicy.MUST_SAVE
        else:
            policy = CheckpointPolicy.MUST_RECOMPUTE

        node.meta[_RECOMPUTE_META] = policy
        node.meta[_UPSTREAM_RECOMPUTE_META] = policy

    for node in forward_nodes:
        if _is_backward_node(node) or not _is_marked_for_remat(node):
            continue
        if _is_resharded_all_gather_node(node):
            continue
        if (
            memory_policy == "sac_and_offload"
            and not offload_layer_boundaries
            and not _is_sac_reload_target(node)
        ):
            continue
        node_scope = _layer_scope(node)
        for user in node.users:
            if (
                not _is_backward_node(user)
                and _is_marked_for_remat(user)
                and _layer_scope(user) != node_scope
            ):
                node.meta[_RECOMPUTE_META] = CheckpointPolicy.MUST_SAVE
                node.meta[_UPSTREAM_RECOMPUTE_META] = CheckpointPolicy.MUST_SAVE
                break

    policy_counts = Counter(
        node.meta.get(_RECOMPUTE_META)
        for node in forward_nodes
        if _RECOMPUTE_META in node.meta
    )
    flash_save_count = sum(
        "scaled_dot_product_attention_flash_musa" in str(node.target)
        and node.meta.get(_RECOMPUTE_META) is CheckpointPolicy.MUST_SAVE
        for node in forward_nodes
    )
    all_gather_save_count = sum(
        (_is_all_gather_node(node) or _is_all_gather_wait_node(node))
        and node.meta.get(_RECOMPUTE_META) is CheckpointPolicy.MUST_SAVE
        for node in forward_nodes
    )
    matmul_save_count = sum(
        node.target in {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
        and node.meta.get(_RECOMPUTE_META) is CheckpointPolicy.MUST_SAVE
        for node in forward_nodes
    )
    print(
        "[SimpleFSDP][MemoryPolicy] "
        f"policy={memory_policy} "
        f"must_save={policy_counts[CheckpointPolicy.MUST_SAVE]} "
        f"must_recompute={policy_counts[CheckpointPolicy.MUST_RECOMPUTE]} "
        f"flash_save={flash_save_count} "
        f"all_gather_save={all_gather_save_count} "
        f"matmul_save={matmul_save_count}",
        flush=True,
    )
    return gm


def selective_activation_remat_pass(
    gm: fx.GraphModule,
    example_inputs: Any = None,
    *,
    activation_recompute_layers: int | None = None,
    offload_saved_fsdp_unshard_slices: bool = False,
    state_fqns: list[str] | None = None,
) -> fx.GraphModule:
    """Rematerialize forward activations before their explicit backward uses.

    This is the memory pass used by TorchTitan's graph trainer, kept local so
    SimpleFSDP remains framework-independent. The pass tags ordinary forward
    ops for recomputation, saves all functional collectives, and duplicates only
    the tagged subgraphs needed by the backward suffix. Thus no new
    communication is introduced while long transformer activations are released
    before the backward pass. When the graph already contains non-reentrant
    model checkpoint regions, those regions own recomputation and this pass is
    skipped to prevent duplicate forward work.
    """
    del example_inputs
    model_checkpoint = _mark_model_checkpoint_recompute(gm)
    has_fsdp_reshard = any(
        node.meta.get(_FSDP_RESHARD_META, False) for node in gm.graph.nodes
    )
    if model_checkpoint and not has_fsdp_reshard:
        logger.info(
            "Skipping SimpleFSDP activation rematerialization: "
            "the traced graph already owns model checkpoint recomputation"
        )
        return gm
    marked = _mark_backward_region(gm)
    if marked is None:
        return gm
    backward_nodes, loss_index = marked
    if not backward_nodes:
        return gm

    nodes = list(gm.graph.nodes)
    for node in nodes[:loss_index]:
        if node.op != "call_function" or _is_backward_node(node):
            continue
        if node.meta.get(_RECOMPUTE_META) in (
            CheckpointPolicy.MUST_SAVE,
            CheckpointPolicy.MUST_RECOMPUTE,
        ):
            continue
        if node.meta.get(_FSDP_RESHARD_META, False):
            if node.meta.get(_RECOMPUTE_META) != CheckpointPolicy.MUST_SAVE:
                node.meta[_RECOMPUTE_META] = CheckpointPolicy.MUST_RECOMPUTE
        elif model_checkpoint:
            continue
        elif activation_recompute_layers is not None and (
            (scope := _layer_scope(node)) is None
            or scope[1] >= activation_recompute_layers
        ):
            node.meta.pop(_RECOMPUTE_META, None)
            node.meta.pop(_UPSTREAM_RECOMPUTE_META, None)
        elif _must_save_for_remat(node):
            node.meta.pop(_RECOMPUTE_META, None)
        else:
            node.meta[_RECOMPUTE_META] = CheckpointPolicy.MUST_RECOMPUTE

    for node in nodes[:loss_index]:
        scope = _layer_scope(node)
        if scope is None or not _is_marked_for_remat(node):
            continue
        if any(
            not _is_backward_node(user)
            and _is_marked_for_remat(user)
            and isinstance(user.meta.get("custom"), dict)
            and user.meta["custom"].get("module_fqn")
            and _layer_scope(user) != scope
            for user in node.users
        ):
            node.meta[_RECOMPUTE_META] = CheckpointPolicy.MUST_SAVE
            node.meta[_UPSTREAM_RECOMPUTE_META] = CheckpointPolicy.MUST_SAVE

    remat_targets: dict[fx.Node, fx.Node] = {}

    def collect_forward_dependencies(backward_node: fx.Node) -> None:
        seen: set[fx.Node] = set()

        def gather(node: fx.Node) -> None:
            if node in seen or not _is_marked_for_remat(node):
                return
            seen.add(node)
            remat_targets.setdefault(node, backward_node)
            for dependency in node.all_input_nodes:
                gather(dependency)

        for dependency in backward_node.all_input_nodes:
            gather(dependency)

    for node in backward_nodes:
        collect_forward_dependencies(node)
    if not remat_targets:
        return gm

    order = {node: index for index, node in enumerate(nodes)}
    recomputed_nodes: dict[fx.Node, fx.Node] = {}
    state_placeholders = None
    if state_fqns is not None:
        state_placeholders = set(
            [node for node in nodes if node.op == "placeholder"][: len(state_fqns)]
        )
    offloaded_to_backward_wait: dict[fx.Node, fx.Node] = {}
    for offload_node in gm.graph.find_nodes(
        op="call_function", target=AO_OPS.offload.default
    ):
        forward_value = offload_node.args[0]
        forward_wait = next(
            (
                user
                for user in offload_node.users
                if user.target is AO_OPS.wait_tensor.default
            ),
            None,
        )
        if forward_wait is None:
            continue
        reload_node = next(
            (
                user
                for user in forward_wait.users
                if user.target is AO_OPS.reload.default
            ),
            None,
        )
        if reload_node is None:
            continue
        backward_wait = next(
            (
                user
                for user in reload_node.users
                if user.target is AO_OPS.wait_tensor.default
            ),
            None,
        )
        if backward_wait is not None and isinstance(forward_value, fx.Node):
            offloaded_to_backward_wait[forward_value] = backward_wait

    def ensure_reload_chain_before(
        backward_wait: fx.Node, backward_target: fx.Node
    ) -> None:
        reload_node = backward_wait.args[0]
        if not isinstance(reload_node, fx.Node):
            return
        reload_shape_nodes = [
            value
            for shape_spec in reload_node.args[2:4]
            for value in shape_spec
            if isinstance(value, fx.Node)
        ]
        current_order = {node: index for index, node in enumerate(gm.graph.nodes)}
        source_node = reload_node.args[0]
        if not isinstance(source_node, fx.Node):
            return
        source_index = current_order.get(source_node, -1)
        reload_index = current_order.get(reload_node, -1)
        if reload_index <= source_index:
            # A deferred forward wait may sit immediately before the first
            # backward region. Keep the reload after that source without
            # sinking forward metadata reads that hold its GPU storage alive.
            insertion = source_node
            for shape_node in reload_shape_nodes:
                if current_order[shape_node] > source_index:
                    insertion.append(shape_node)
                    insertion = shape_node
            insertion.append(reload_node)
            backward_wait_index = current_order.get(backward_wait, -1)
            if backward_wait_index <= reload_index:
                reload_node.append(backward_wait)
            current_order = {node: index for index, node in enumerate(gm.graph.nodes)}
        if (
            current_order.get(reload_node, -1) <= current_order.get(backward_target, -1)
            and current_order.get(backward_wait, -1)
            <= current_order.get(backward_target, -1)
            and all(
                current_order.get(shape_node, -1)
                <= current_order.get(backward_target, -1)
                for shape_node in reload_shape_nodes
            )
        ):
            return
        for shape_node in reload_shape_nodes:
            if current_order[shape_node] > current_order[backward_target]:
                backward_target.prepend(shape_node)
        backward_target.prepend(reload_node)
        backward_target.prepend(backward_wait)

    def remat_input(value: object) -> object:
        if isinstance(value, fx.Node):
            if value in recomputed_nodes:
                return recomputed_nodes[value]
            return offloaded_to_backward_wait.get(value, value)
        return value

    for forward_node in sorted(remat_targets, key=order.__getitem__):
        backward_target = remat_targets[forward_node]
        if (
            offload_saved_fsdp_unshard_slices
            and (
                activation_recompute_layers is None
                or (
                    (scope := _layer_scope(forward_node)) is not None
                    and scope[1] < activation_recompute_layers - 1
                )
            )
            and _is_fsdp_unshard_slice(forward_node, state_placeholders)
        ):
            with gm.graph.inserting_after(forward_node):
                saved_value = gm.graph.call_function(
                    torch.ops.aten.clone.default, (forward_node,)
                )
            saved_value.meta = dict(forward_node.meta)
            saved_value.meta["val"] = forward_node.meta["val"].clone()
            saved_value.meta[_RECOMPUTE_META] = CheckpointPolicy.MUST_CPU_OFFLOAD
            saved_value.meta[_UPSTREAM_RECOMPUTE_META] = (
                CheckpointPolicy.MUST_CPU_OFFLOAD
            )
            saved_value.meta["simple_fsdp_saved_unshard_value"] = True
            recomputed_nodes[forward_node] = saved_value
            continue
        for input_node in forward_node.all_input_nodes:
            backward_wait = offloaded_to_backward_wait.get(input_node)
            if backward_wait is not None:
                ensure_reload_chain_before(backward_wait, backward_target)
        with gm.graph.inserting_before(backward_target):
            duplicate = gm.graph.node_copy(forward_node, remat_input)
        duplicate.name = forward_node.name + "_recomputed"
        duplicate.meta = dict(forward_node.meta)
        duplicate.meta.pop(_RECOMPUTE_META, None)
        duplicate.meta.pop(_UPSTREAM_RECOMPUTE_META, None)
        duplicate.meta.pop(_FSDP_RESHARD_META, None)
        duplicate.meta[_BACKWARD_META] = True
        recomputed_nodes[forward_node] = duplicate

    for forward_node in recomputed_nodes:
        for user in list(forward_node.users):
            if not _is_backward_node(user):
                continue
            user.args = torch.fx.map_arg(user.args, remat_input)
            user.kwargs = torch.fx.map_arg(user.kwargs, remat_input)

    for forward_node in reversed(list(recomputed_nodes)):
        if not forward_node.users:
            gm.graph.erase_node(forward_node)

    # Keep tuple-producing operators' getitem users adjacent to the producer.
    # Structural FSDP replay only raises selected getitems; the generic path
    # retains the upstream behavior.
    gm = raise_getitems(gm)

    gm.graph.lint()
    gm.recompile()
    logger.info(
        "SimpleFSDP activation rematerialization: duplicated %d forward nodes",
        len(recomputed_nodes),
    )
    return gm


def apply_graph_passes(
    gm: fx.GraphModule,
    example_inputs: Any,
    passes: Iterable[Callable[..., fx.GraphModule]] | None = None,
    *,
    validate_contract: bool = True,
) -> fx.GraphModule:
    """Apply an ordered pass list with structural diagnostics."""
    for pass_fn in passes or ():
        before = graph_contract(gm) if validate_contract else None
        pass_name = (
            pass_fn.func.__name__
            if isinstance(pass_fn, partial)
            else getattr(pass_fn, "__name__", repr(pass_fn))
        )
        gm = pass_fn(gm, example_inputs)
        if not isinstance(gm, fx.GraphModule):
            raise TypeError(
                f"graph pass {getattr(pass_fn, '__name__', pass_fn)!r} returned "
                f"{type(gm).__name__}, expected GraphModule"
            )
        gm.graph.lint()
        if validate_contract and before is not None:
            after = graph_contract(gm)
            allow_collective_change = pass_name in {
                "deduplicate_fsdp_unshard_chains_pass",
                "selective_activation_remat_pass",
            }
            assert_graph_contract(
                before,
                after,
                allow_collective_count_change=allow_collective_change,
            )
            logger.debug(
                "%s graph contract: nodes %d -> %d, outputs=%d, gradients=%d, "
                "collectives=%s",
                pass_name,
                before.node_count,
                after.node_count,
                after.output_count,
                after.gradient_count,
                after.collective_counts,
            )
    return gm


def apply_foundational_passes(
    gm: fx.GraphModule,
    example_inputs: Any = None,
    *,
    graph_config: SimpleFSDPGraphConfig | None = None,
    enable_marker_cleanup: bool = True,
    enable_dce: bool = True,
    enable_canonicalize: bool = True,
    enable_unshard_dedup: bool = True,
    enable_activation_remat: bool = True,
    state_fqns: list[str] | None = None,
    strict_bucketing: bool = False,
    validate_contract: bool = True,
) -> fx.GraphModule:
    """Run the minimal correctness pipeline for a SimpleFSDP graph.

    Individual switches control the compiler graph pipeline. Unsupported passes
    fail instead of falling back to eager execution. The activation
    rematerialization pass is skipped automatically when the traced graph
    contains model checkpoint regions. Set ``enable_activation_remat`` to
    ``False`` only when the caller wants to disable graph rematerialization
    explicitly.
    """
    if graph_config is None:
        graph_config = SimpleFSDPGraphConfig(
            enable_fsdp_bucketing=False,
            enable_fsdp_dense_region_overlap=False,
        )
    if graph_config.offload_saved_fsdp_unshard_slices and not enable_activation_remat:
        raise ValueError("Saved unshard offload requires enable_activation_remat=True")
    _mark_model_checkpoint_recompute(gm)
    pass_list: list[Callable[..., fx.GraphModule]] = []
    if enable_marker_cleanup:
        pass_list.append(remove_parameter_gradient_markers_pass)
    if enable_dce:
        pass_list.append(eliminate_dead_code_pass)
    if enable_canonicalize:
        pass_list.append(canonicalize_graph_pass)
    if enable_unshard_dedup:
        pass_list.append(deduplicate_fsdp_unshard_chains_pass)
    use_cpu_offload = graph_config.memory_policy == "sac_and_offload"
    if graph_config.reshard_after_forward:
        pass_list.append(
            partial(
                fsdp_reshard_after_forward_pass,
                state_fqns=state_fqns,
                keep_high_compute_offload=use_cpu_offload,
                keep_last_n_layers=graph_config.reshard_keep_last_n_layers,
            )
        )
    if use_cpu_offload:
        from .cpu_offload import (
            apply_cpu_offload_pass,
            tag_all_offloadable_activations,
        )

        pass_list.extend(
            [
                partial(
                    tag_activation_remat_policy_pass,
                    activation_recompute_layers=graph_config.activation_recompute_layers,
                    memory_policy=graph_config.memory_policy,
                    offload_layer_boundaries=graph_config.offload_layer_boundaries,
                ),
                partial(
                    tag_all_offloadable_activations,
                    activation_recompute_layers=graph_config.activation_recompute_layers,
                    gpu_budget_gb=graph_config.cpu_offload_gpu_budget_gb,
                    min_offload_bytes=graph_config.cpu_offload_min_bytes,
                ),
                apply_cpu_offload_pass,
            ]
        )
    if enable_activation_remat:
        pass_list.append(
            partial(
                selective_activation_remat_pass,
                activation_recompute_layers=graph_config.activation_recompute_layers,
                offload_saved_fsdp_unshard_slices=(
                    graph_config.offload_saved_fsdp_unshard_slices
                ),
                state_fqns=state_fqns,
            )
        )
        if enable_unshard_dedup:
            # Rematerialization can create a second replay chain for a
            # placeholder that already had a checkpoint backward chain. Keep
            # one chain per execution region before collective bucketing.
            pass_list.append(deduplicate_fsdp_unshard_chains_pass)
        if use_cpu_offload:
            pass_list.append(apply_cpu_offload_pass)
    pass_list.append(normalize_collective_shape_users_pass)
    result = apply_graph_passes(
        gm,
        example_inputs,
        pass_list,
        validate_contract=validate_contract,
    )
    if graph_config.enable_fsdp_bucketing:
        from .bucketing import apply_bucketing_passes, get_default_module_bucket_plans

        plans = graph_config.module_bucket_plans
        module_bucket_plans = (
            get_default_module_bucket_plans(state_fqns or ())
            if plans is None
            else [
                bucket if isinstance(bucket, str) else list(bucket) for bucket in plans
            ]
        )
        result = apply_bucketing_passes(
            result,
            example_inputs,
            module_bucket_plans=module_bucket_plans,
            state_fqns=state_fqns,
            strict=strict_bucketing,
        )
        if graph_config.enable_fsdp_dense_region_overlap:
            from .fsdp_passes import (
                _layer_id_from_fqn,
                get_transformer_block_bucket_counts,
                schedule_fsdp_comms_to_dense_regions_pass,
            )

            layer_ids = {
                layer_id
                for fqn in state_fqns or []
                if (layer_id := _layer_id_from_fqn(fqn)) is not None
            }
            if not layer_ids:
                raise ValueError(
                    "Dense-region overlap requires numbered layers or blocks"
                )
            n_layers = max(layer_ids) + 1
            result = schedule_fsdp_comms_to_dense_regions_pass(
                result,
                example_inputs,
                n_layers=n_layers,
                transformer_bucket_counts_by_layer=(
                    get_transformer_block_bucket_counts(
                        module_bucket_plans,
                        n_layers=n_layers,
                    )
                ),
                keep_last_n_layers=(
                    graph_config.reshard_keep_last_n_layers
                    if graph_config.reshard_after_forward
                    else 0
                ),
                rs_max_inflight=graph_config.rs_max_inflight,
                strict=True,
            )
    if use_cpu_offload:
        from .cpu_offload import defer_offload_waits, prefetch_reloads

        deferred_waits = defer_offload_waits(
            result,
            n_layers=graph_config.cpu_offload_defer_n_layers,
        )
        moved = prefetch_reloads(
            result,
            graph_config.cpu_offload_prefetch_n_layers,
        )
        if moved or deferred_waits:
            result.graph.lint()
            result.recompile()
    return result


__all__ = [
    "CollectiveRecord",
    "GraphContract",
    "SimpleFSDPGraphConfig",
    "PARAMETER_GRADIENT_FQNS_META",
    "apply_graph_passes",
    "apply_foundational_passes",
    "assert_graph_contract",
    "canonicalize_graph_pass",
    "collectives_in_graph",
    "deduplicate_fsdp_unshard_chains_pass",
    "eliminate_dead_code_pass",
    "fsdp_reshard_after_forward_pass",
    "graph_contract",
    "normalize_collective_shape_users_pass",
    "normalize_view_ops_as_reshape",
    "remove_b2b_transpose_pass",
    "remove_detach_pass",
    "remove_identity_slice_pass",
    "remove_identity_view_pass",
    "remove_parameter_gradient_markers_pass",
]
