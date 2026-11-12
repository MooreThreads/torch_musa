"""CPU offload pass for activation offloading in graph_trainer.

Uses SimpleFSDP-owned custom ops from ``offload_runtime`` for async GPU<->CPU
transfers with event-based synchronization, and graph passes that insert
them around saved activations to reduce GPU memory.

Offload pattern (forward):
    cpu = torch_musa_simple_fsdp_ao.offload(gpu_tensor)
    ... forward consumers use gpu_tensor ...
    cpu = torch_musa_simple_fsdp_ao.wait_tensor(cpu, keepalive=gpu_tensor)
    # wait_tensor frees gpu_tensor's storage after D2H completes

Reload pattern (backward):
    gpu = torch_musa_simple_fsdp_ao.reload(cpu, device)
    gpu = torch_musa_simple_fsdp_ao.wait_tensor(gpu)
    ... backward consumers use gpu ...

This module works with the make_fx traced joint fwd+bwd graph, using
``meta["custom"]["module_fqn"]`` for layer boundaries and
``meta["autograd_backward"]`` to distinguish forward from backward nodes.

"""

# FX pass interfaces use ``gm`` as established compiler terminology, and
# optional PyTorch APIs are imported lazily for version compatibility.
# pylint: disable=import-outside-toplevel,invalid-name

import logging
import operator
import os
from typing import NamedTuple

import torch
import torch.fx
from torch.fx import Node
from torch._functorch._activation_checkpointing import (
    remat_using_tags_for_fwd_loss_bwd_graph_pass as _remat_pass,
)
from torch.utils.checkpoint import CheckpointPolicy

# Register the SimpleFSDP async activation offload operators.
from .offload_runtime import AO_OPS, _offload_output_stride

_is_backward_node = getattr(_remat_pass, "_is_backward_node")

logger = logging.getLogger(__name__)
_NOT_IN_LAYERS = -1


def _cpu_offload_log(message: str) -> None:
    if os.environ.get("WAN_SIMPLEFSDP_DIAGNOSTICS", "0") != "1":
        return
    rank = os.environ.get("RANK", "?")
    print(f"[SimpleFSDP][CPUOffload][rank={rank}] {message}", flush=True)


def _get_layer_id(node: Node) -> int:
    fqn = node.meta.get("custom", {}).get("module_fqn", "")
    parts = fqn.split(".")
    for index, part in enumerate(parts[:-1]):
        if part in {"layers", "blocks"} and parts[index + 1].isdigit():
            return int(parts[index + 1])
    return _NOT_IN_LAYERS


aten = torch.ops.aten


# ============================================================
# Helpers
# ============================================================


def _find_last_tensor_consumer(node: Node) -> Node | None:
    """Return a Tensor-producing node for wait_tensor's last_use_of_storage arg.

    If *node* itself produces a Tensor, return it directly.  Otherwise search
    its immediate users for a Tensor-producing child (e.g. getitem after sort).
    Returns None if no Tensor node can be found.
    """
    if isinstance(node.meta.get("val"), torch.Tensor):
        return node
    for user in node.users:
        if user.op == "call_function" and isinstance(
            user.meta.get("val"), torch.Tensor
        ):
            return user
    return None


# ============================================================
# Node eligibility
# ============================================================

# View ops by overloadpacket -- matches all overloads (e.g. aten.view.default,
# aten.view.dtype). Views share storage with input, so offloading doesn't free
# the base tensor's memory.
_VIEW_OPS = frozenset(
    {
        aten.t,
        aten.transpose,
        aten.view,
        aten._unsafe_view,
        aten.reshape,
        aten.unsqueeze,
        aten.squeeze,
        aten.slice,
        aten.select,
        aten.expand,
        aten.permute,
        aten.as_strided,
        aten.alias,
        aten.split,
        aten.narrow,
        aten.unfold,
        aten.detach,
    }
)


def _is_view(node: Node) -> bool:
    """Check if a node produces a view (aliased memory, not a new allocation)."""
    return getattr(node.target, "overloadpacket", node.target) in _VIEW_OPS


def _get_storage_chain(node: Node) -> tuple[set[Node], bool]:
    """Walk the view chain to find all nodes sharing this tensor's storage.

    Views alias the base tensor's storage, so any node reachable through view
    edges (and its non-view consumers) depends on the storage being alive.

    Returns:
        (chain_nodes, has_bwd) where chain_nodes is every forward
        ``call_function`` node reachable through the view chain (including
        non-view endpoints) and has_bwd is True if any node in the chain
        has un-redirected backward consumers.
    """
    chain_nodes: set[Node] = set()
    has_bwd = False

    def _walk(n: Node) -> None:
        nonlocal has_bwd
        for user in n.users:
            if user.op != "call_function":
                continue
            if _is_backward_node(user):
                has_bwd = True
                continue
            chain_nodes.add(user)
            if _is_view(user):
                _walk(user)

    _walk(node)
    return chain_nodes, has_bwd


def _is_collective_or_wait(node: Node) -> bool:
    """Check if a node is a distributed collective or wait op."""
    target = node.target
    namespace = getattr(target, "namespace", None)
    return namespace in {"_c10d_functional", "torch_musa_simple_fsdp"}


def _is_all_gather_node(node: Node) -> bool:
    """Return whether *node* is an all-gather, including symm-memory variants."""
    return "all_gather" in getattr(node.target, "__name__", "")


def _is_fsdp_all_gather_wait(node: Node) -> bool:
    if node.target is not torch.ops._c10d_functional.wait_tensor.default:
        return False
    if not node.args or not isinstance(node.args[0], Node):
        return False
    return node.args[0].target in {
        torch.ops._c10d_functional.all_gather_into_tensor.default,
        torch.ops._c10d_functional.all_gather_into_tensor_out.default,
    }


def _tensor_is_contiguous(val: torch.Tensor) -> bool:
    """Check contiguity, handling symbolic FakeTensors gracefully."""
    try:
        return bool(val.is_contiguous())
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            "SimpleFSDP offload requires statically decidable tensor contiguity"
        ) from exc


def _tensor_bytes(val: torch.Tensor) -> int:
    """Get tensor size in bytes, handling symbolic FakeTensors gracefully."""
    try:
        nbytes = val.nelement() * val.element_size()
        # Force evaluation to a concrete int; symbolic expressions may
        # raise GuardOnDataDependentSymNode when compared with <.
        return int(nbytes)
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(
            "SimpleFSDP offload requires a statically evaluable tensor byte size"
        ) from exc


def _node_description(node: Node) -> str:
    value = node.meta.get("val")
    custom = node.meta.get("custom", {})
    module_fqn = custom.get("module_fqn", "") if isinstance(custom, dict) else ""
    if isinstance(value, torch.Tensor):
        shape = tuple(str(size) for size in value.shape)
        num_bytes = _tensor_bytes(value)
    else:
        shape = "unknown"
        num_bytes = 0
    return (
        f"name={node.name} target={node.target} module_fqn={module_fqn or '<none>'} "
        f"layer={_get_layer_id(node)} shape={shape} bytes={num_bytes}"
    )


def _offload_kind(node: Node) -> str:
    if _is_fsdp_all_gather_wait(node):
        return "fsdp_all_gather_wait"
    if _is_flash_attention_output(node):
        return "flash_attention_output"
    return "activation"


def _matmul_compute_intensity(node: Node) -> float | None:
    """Estimate matrix multiplication FLOPs per output byte."""
    if node.target is torch.ops.aten.mm.default:
        operands = node.args[:2]
    elif node.target is torch.ops.aten.addmm.default:
        operands = node.args[1:3]
    else:
        return None
    if len(operands) < 2 or not all(isinstance(arg, Node) for arg in operands):
        return None
    lhs = operands[0].meta.get("val")
    rhs = operands[1].meta.get("val")
    output = node.meta.get("val")
    if not all(isinstance(value, torch.Tensor) for value in (lhs, rhs, output)):
        return None
    if lhs.dim() != 2 or rhs.dim() != 2 or output.dim() != 2:
        return None
    output_bytes = _tensor_bytes(output)
    if output_bytes <= 0:
        return None
    flops = 2 * lhs.shape[0] * lhs.shape[1] * rhs.shape[1]
    return float(flops) / output_bytes


def _is_flash_attention_output(node: Node) -> bool:
    if node.target is not operator.getitem or not node.args:
        return False
    source = node.args[0]
    return isinstance(source, Node) and (
        "scaled_dot_product_attention_flash_musa" in str(source.target)
    )


def _can_offload_node(node: Node, min_offload_bytes: int) -> bool:
    """Check if a node's output can be profitably offloaded to CPU.

    Excludes views (offloading doesn't free base tensor memory), small tensors
    (overhead exceeds benefit), non-contiguous tensors, and collective/wait ops.

    getitem nodes are allowed -- they unpack multi-output ops and produce
    real tensors, not views.
    """
    if node.op != "call_function":
        return False
    if _is_view(node):
        return False
    if _is_collective_or_wait(node) and not _is_fsdp_all_gather_wait(node):
        return False
    val = node.meta.get("val")
    return (
        isinstance(val, torch.Tensor)
        and (_is_flash_attention_output(node) or _tensor_is_contiguous(val))
        and _tensor_bytes(val) >= min_offload_bytes
    )


def _has_recompute_consumer(node: Node) -> bool:
    """Check if any forward user (or transitive view user) is tagged for recomputation."""
    for user in node.users:
        if user.op != "call_function" or _is_backward_node(user):
            continue
        policy = user.meta.get("recompute")
        if policy in (
            CheckpointPolicy.MUST_RECOMPUTE,
            CheckpointPolicy.PREFER_RECOMPUTE,
        ):
            return True
        if _is_view(user) and _has_recompute_consumer(user):
            return True
    return False


def _collect_view_replay_info(
    node: Node,
) -> tuple[list[Node], list[tuple[Node, Node]]]:
    """Collect view chain nodes and backward consumers reachable through views.

    Starting from node, walks through view op users recursively. For each
    view node encountered, records backward consumers that need redirection
    after the view chain is replayed in backward.

    Does not include direct backward users of node itself (those are handled
    separately by the caller).

    Returns:
        replay_views: view nodes to replay in backward (graph order)
        view_bwd_redirects: (consumed_view_node, bwd_user) pairs to redirect
    """
    replay_views: list[Node] = []
    view_bwd_redirects: list[tuple[Node, Node]] = []
    visited_views: set[Node] = set()

    def _walk(n: Node, in_chain: bool) -> None:
        for user in n.users:
            if user.op != "call_function":
                continue
            if _is_backward_node(user):
                if in_chain:
                    view_bwd_redirects.append((n, user))
            elif _is_view(user) and user not in visited_views:
                visited_views.add(user)
                replay_views.append(user)
                _walk(user, True)

    _walk(node, False)
    return replay_views, view_bwd_redirects


# ============================================================
# Tagging pass
# ============================================================


def tag_all_offloadable_activations(
    gm: torch.fx.GraphModule,
    example_inputs: tuple | None = None,
    *,
    activation_recompute_layers: int | None = None,
    gpu_budget_gb: float = 0.0,
    min_offload_bytes: int = 4096,
) -> torch.fx.GraphModule:
    """Tag saved activations eligible for CPU offloading.

    Sets ``node.meta["recompute"] = CheckpointPolicy.MUST_CPU_OFFLOAD`` on
    eligible forward nodes. Nodes already tagged MUST_SAVE (by SAC) are
    offloaded; nodes tagged for recomputation are skipped. Without any
    prior tagging, any forward node with backward consumers is eligible.

    Heuristic: the last layer is skipped because its activations are
    consumed immediately in backward, so offloading adds overhead with no
    benefit. This may not hold for chunked loss where the last layer's
    activations are consumed later. When activation recomputation is limited,
    the last recomputed layer and all subsequent layers also stay on the GPU.

    Keeps eligible mm/addmm outputs within the GPU residency allowance,
    preferring lower FLOPs per output byte, and offloads all remaining candidates.

    Args:
        gm: The GraphModule containing the full fwd+bwd graph.
        example_inputs: Example inputs (unused, required by graph pass interface).
        activation_recompute_layers: Recompute layer-count boundary. Offload
            excludes layer indices at or above this value minus one.
        gpu_budget_gb: Per-rank mm/addmm output residency allowance in GiB.
            Zero disables extra GPU residency.
        min_offload_bytes: Minimum eligible tensor size in bytes, inclusive.

    Returns:
        The GraphModule with eligible nodes tagged for offload.
    """
    del example_inputs
    if gpu_budget_gb < 0:
        raise ValueError("gpu_budget_gb must be non-negative")
    summary = {
        "forward": 0,
        "missing_layer": 0,
        "ineligible": 0,
        "recompute": 0,
        "no_recompute_backward": 0,
        "candidates": 0,
    }

    # Find all layer IDs to determine the last layer
    all_layer_ids: set[int] = set()
    for node in gm.graph.nodes:
        lid = _get_layer_id(node)
        if lid != _NOT_IN_LAYERS:
            all_layer_ids.add(lid)
    last_layer_id = max(all_layer_ids) if len(all_layer_ids) > 1 else _NOT_IN_LAYERS

    candidates: list[tuple[Node, int]] = []

    for node in gm.graph.nodes:
        if node.op not in ("call_function", "get_attr") or _is_backward_node(node):
            continue
        summary["forward"] += 1
        layer_id = _get_layer_id(node)
        if layer_id in (_NOT_IN_LAYERS, last_layer_id) or (
            activation_recompute_layers is not None
            and layer_id >= activation_recompute_layers - 1
        ):
            summary["missing_layer"] += 1
            continue
        if not _can_offload_node(node, min_offload_bytes):
            summary["ineligible"] += 1
            continue
        existing = node.meta.get("recompute")
        if existing == CheckpointPolicy.MUST_SAVE:
            pass
        elif existing in (
            CheckpointPolicy.MUST_RECOMPUTE,
            CheckpointPolicy.PREFER_RECOMPUTE,
        ):
            summary["recompute"] += 1
            continue
        else:
            if _has_recompute_consumer(node):
                summary["recompute"] += 1
                continue
            _, has_bwd = _get_storage_chain(node)
            if not has_bwd:
                summary["no_recompute_backward"] += 1
                continue

        candidates.append((node, _tensor_bytes(node.meta["val"])))
        summary["candidates"] += 1

    resident_nodes: set[Node] = set()
    resident_bytes = 0
    if gpu_budget_gb > 0:
        matmuls = []
        for node, nbytes in candidates:
            intensity = _matmul_compute_intensity(node)
            if intensity is not None:
                matmuls.append((node, nbytes, intensity))
        matmuls.sort(key=lambda item: (item[2], -item[1]))
        for node, nbytes, _intensity in matmuls:
            if resident_bytes + nbytes <= gpu_budget_gb * (1024**3):
                resident_nodes.add(node)
                resident_bytes += nbytes
        candidates = [item for item in candidates if item[0] not in resident_nodes]

    tagged = 0
    total_bytes = 0
    selected_sizes: list[int] = []
    for node, nbytes in candidates:
        node.meta["recompute"] = CheckpointPolicy.MUST_CPU_OFFLOAD
        tagged += 1
        total_bytes += nbytes
        selected_sizes.append(nbytes)
        _cpu_offload_log(f"selected output: {_node_description(node)}")

    logger.info(
        "CPU offload GPU residency: budget=%.3f GiB resident=%.3f GiB",
        gpu_budget_gb,
        resident_bytes / 1024**3,
    )

    sizes_mb = sorted([nb / (1024 * 1024) for nb in selected_sizes])
    targeted_nodes = [
        node
        for node in gm.graph.nodes
        if node.op == "call_function" and _offload_kind(node) != "activation"
    ]
    targeted_candidates = [
        node for node, _nbytes in candidates if _offload_kind(node) != "activation"
    ]
    targeted_tagged = [
        node
        for node in targeted_nodes
        if node.meta.get("recompute") is CheckpointPolicy.MUST_CPU_OFFLOAD
    ]
    flash_graph_count = sum(
        _offload_kind(node) == "flash_attention_output" for node in targeted_nodes
    )
    flash_candidate_count = sum(
        _offload_kind(node) == "flash_attention_output" for node in targeted_candidates
    )
    ag_graph_count = sum(
        _offload_kind(node) == "fsdp_all_gather_wait" for node in targeted_nodes
    )
    ag_candidate_count = sum(
        _offload_kind(node) == "fsdp_all_gather_wait" for node in targeted_candidates
    )
    _cpu_offload_log(
        "targeted summary: "
        f"graph={len(targeted_nodes)} candidates={len(targeted_candidates)} "
        f"tagged={len(targeted_tagged)} "
        f"flash_graph={flash_graph_count} flash_candidates={flash_candidate_count} "
        f"ag_graph={ag_graph_count} ag_candidates={ag_candidate_count}"
    )
    if os.environ.get("WAN_SIMPLEFSDP_DIAGNOSTICS", "0") == "1":
        rejected_flash = [
            node
            for node in targeted_nodes
            if _offload_kind(node) == "flash_attention_output"
            and node not in targeted_candidates
        ]
        for node in rejected_flash[:32]:
            value = node.meta.get("val")
            contiguous = (
                _tensor_is_contiguous(value)
                if isinstance(value, torch.Tensor)
                else "not_tensor"
            )
            bytes_value = _tensor_bytes(value) if isinstance(value, torch.Tensor) else 0
            _cpu_offload_log(
                "targeted reject: "
                f"kind=flash_attention_output node={node.name} "
                f"contiguous={contiguous} bytes={bytes_value}"
            )
    _cpu_offload_log(
        "tag summary: "
        f"nodes={len(list(gm.graph.nodes))} forward={summary['forward']} "
        f"last_layer={last_layer_id} missing_or_last_layer={summary['missing_layer']} "
        f"ineligible={summary['ineligible']} recompute={summary['recompute']} "
        f"no_backward={summary['no_recompute_backward']} "
        f"candidates={summary['candidates']} tagged={tagged} "
        f"bytes={total_bytes}"
    )
    if sizes_mb:
        logger.info(
            "CPU offload: tagged %d/%d activations for offload (%.2f MB), "
            "sizes: min=%.1f MB, median=%.1f MB, max=%.1f MB",
            tagged,
            len(candidates),
            total_bytes / 1024 / 1024,
            sizes_mb[0],
            sizes_mb[len(sizes_mb) // 2],
            sizes_mb[-1],
        )
    else:
        logger.info("CPU offload: no activations tagged for offload")
    return gm


# ============================================================
# Graph passes
# ============================================================


class _OffloadInfo(NamedTuple):
    node: Node
    direct_bwd_users: list[Node]
    replay_views: list[Node]
    view_bwd_redirects: list[tuple[Node, Node]]
    first_bwd_consumer: Node


def apply_cpu_offload_pass(
    gm: torch.fx.GraphModule,
    example_inputs: tuple | None = None,
) -> torch.fx.GraphModule:
    """Insert ao offload/reload/wait_tensor ops for nodes tagged ``MUST_CPU_OFFLOAD``.

    Reads ``node.meta["recompute"] is CheckpointPolicy.MUST_CPU_OFFLOAD`` (set by
    ``tag_all_offloadable_activations``) and inserts:
      Forward:  cpu = torch_musa_simple_fsdp_ao.offload(gpu_tensor)
                cpu = torch_musa_simple_fsdp_ao.wait_tensor(cpu, keepalive=gpu_tensor)
      Backward: gpu = torch_musa_simple_fsdp_ao.reload(cpu, device)
                gpu = torch_musa_simple_fsdp_ao.wait_tensor(gpu)
    Then redirects backward consumers to use the reloaded tensors.

    GPU storage is freed inside ``torch_musa_simple_fsdp_ao.wait_tensor`` when ``keepalive`` is
    provided: after the D2H sync completes, the keepalive tensor's storage
    is released back to the allocator. The ``defer_offload_waits`` pass
    physically moves each wait after the last consumer via
    ``anchor.append()``, which is preserved by the stable topological
    sort in the bucketing pass.

    Args:
        gm: The GraphModule containing the full fwd+bwd graph.
        example_inputs: Example inputs (unused, required by graph pass interface).

    Returns:
        The transformed GraphModule with offload/reload ops inserted.
    """
    del example_inputs
    # 1. Build position index for ordering queries.
    node_to_index: dict[Node, int] = {n: i for i, n in enumerate(gm.graph.nodes)}

    # 2. Collect nodes tagged for offload with backward consumers (direct + through views).
    offloadable: list[_OffloadInfo] = []
    for node in gm.graph.nodes:
        if node.meta.get("recompute") is not CheckpointPolicy.MUST_CPU_OFFLOAD:
            continue
        # A second pass after remat handles saves whose backward consumers
        # did not exist on the first pass. Never duplicate existing transfers.
        if any(user.target is AO_OPS.offload.default for user in node.users):
            continue
        assert not _is_view(node), (
            f"Node {node.name} tagged MUST_CPU_OFFLOAD is a view op; "
            f"view ops should not be tagged for offload"
        )
        direct_bwd_users = [u for u in node.users if _is_backward_node(u)]
        replay_views, view_bwd_redirects = _collect_view_replay_info(node)
        all_bwd_users = direct_bwd_users + [u for _, u in view_bwd_redirects]
        if not all_bwd_users:
            continue
        first_bwd_consumer = min(all_bwd_users, key=lambda n: node_to_index[n])
        offloadable.append(
            _OffloadInfo(
                node=node,
                direct_bwd_users=direct_bwd_users,
                replay_views=replay_views,
                view_bwd_redirects=view_bwd_redirects,
                first_bwd_consumer=first_bwd_consumer,
            )
        )

    if not offloadable:
        return gm

    # 3. Insert offload/reload/wait_tensor ops.
    total_bytes = 0

    replay_count = 0
    for info in offloadable:
        node = info.node
        val = node.meta.get("val")
        assert (
            val is not None
        ), f"Node {node.name} tagged for offload has no 'val' metadata"

        device = val.device
        transfer_kind = (
            "parameter"
            if _offload_kind(node) == "fsdp_all_gather_wait"
            or node.meta.get("simple_fsdp_saved_unshard_value", False)
            else (
                "high_compute"
                if node.target
                in {torch.ops.aten.mm.default, torch.ops.aten.addmm.default}
                or _offload_kind(node) == "flash_attention_output"
                else "activation"
            )
        )
        # Propagate source node metadata to offload chain nodes so
        # that tlparse/graph dumps show stacktraces and module_fqn.
        src_meta = {k: v for k, v in node.meta.items() if k not in ("val", "recompute")}

        # --- Forward: async GPU->CPU offload right after production ---
        with gm.graph.inserting_after(node):
            offload_node = gm.graph.call_function(
                AO_OPS.offload.default,
                args=(node, transfer_kind),
            )
            offload_node.meta.update(src_meta)
            offload_node.meta["val"] = val.to(torch.device("cpu")).as_strided(
                val.shape, _offload_output_stride(val)
            )

        # Find the last forward consumer of this node's storage (including
        # through views) so the defer pass knows the earliest safe point.
        chain_nodes, _ = _get_storage_chain(node)
        last_consumer = node
        last_consumer_pos = node_to_index[node]
        for c in chain_nodes:
            if c.target in _AO_OPS:
                continue
            c_pos = node_to_index.get(c)
            if c_pos is not None and c_pos > last_consumer_pos:
                last_consumer = c
                last_consumer_pos = c_pos

        # ao::wait_tensor's last_use_of_storage arg enforces a topo edge
        # so GPU storage stays alive until the last consumer finishes.
        # The schema requires Optional[Tensor], so if the last consumer
        # produces a non-Tensor (e.g. sort returns a tuple), find a
        # Tensor-producing child (e.g. getitem) to preserve the edge.
        last_use_arg = _find_last_tensor_consumer(last_consumer)

        with gm.graph.inserting_after(offload_node):
            wait_offload_node = gm.graph.call_function(
                AO_OPS.wait_tensor.default,
                args=(offload_node, node, last_use_arg),
            )
            wait_offload_node.meta.update(src_meta)
            wait_offload_node.meta["val"] = offload_node.meta["val"]

        # --- Backward: async CPU->GPU reload before earliest consumer ---
        value_shape = tuple(val.shape)
        value_stride = tuple(val.stride())
        dynamic_shape = (
            bool(getattr(val, "_dynamo_dynamic_indices", set()))
            or any(not isinstance(size, int) for size in value_shape)
            or any(not isinstance(stride, int) for stride in value_stride)
        )
        if dynamic_shape:
            with gm.graph.inserting_before(offload_node):
                shape_nodes = [
                    gm.graph.call_function(target, args=(node, dimension))
                    for target in (aten.sym_size.int, aten.sym_stride.int)
                    for dimension in range(val.dim())
                ]
            reload_size = shape_nodes[: val.dim()]
            reload_stride = shape_nodes[val.dim() :]
        else:
            reload_size = list(value_shape)
            reload_stride = list(value_stride)
        with gm.graph.inserting_before(info.first_bwd_consumer):
            reload_node = gm.graph.call_function(
                AO_OPS.reload.default,
                args=(
                    wait_offload_node,
                    device,
                    reload_size,
                    reload_stride,
                ),
            )
            reload_node.meta.update(src_meta)
            reload_node.meta["val"] = val
            reload_node.meta["autograd_backward"] = True

        with gm.graph.inserting_before(info.first_bwd_consumer):
            wait_node = gm.graph.call_function(
                AO_OPS.wait_tensor.default,
                args=(reload_node, wait_offload_node),
            )
            wait_node.meta.update(src_meta)
            wait_node.meta["val"] = val
            wait_node.meta["autograd_backward"] = True

        for user in info.direct_bwd_users:
            user.replace_input_with(node, wait_node)

        # View replay: clone view ops in backward, redirect view-chain consumers
        if info.replay_views:
            replay_count += 1
            replay_map: dict[Node, Node] = {node: wait_node}
            sorted_views = sorted(info.replay_views, key=lambda n: node_to_index[n])
            for view_node in sorted_views:
                new_args = tuple(
                    replay_map.get(a, a) if isinstance(a, Node) else a
                    for a in view_node.args
                )
                new_kwargs = {
                    k: replay_map.get(v, v) if isinstance(v, Node) else v
                    for k, v in view_node.kwargs.items()
                }
                with gm.graph.inserting_before(info.first_bwd_consumer):
                    replayed = gm.graph.call_function(
                        view_node.target,
                        args=new_args,
                        kwargs=new_kwargs,
                    )
                    replayed.meta.update(
                        {k: v for k, v in view_node.meta.items() if k != "recompute"}
                    )
                    replayed.meta["autograd_backward"] = True
                replay_map[view_node] = replayed

            for consumed_node, bwd_user in info.view_bwd_redirects:
                replayed = replay_map.get(consumed_node)
                if replayed is not None:
                    bwd_user.replace_input_with(consumed_node, replayed)

        logger.debug(
            "CPU offload: offloading %s (%.1f KB, %s)",
            node.name,
            _tensor_bytes(val) / 1024,
            val.shape,
        )
        _cpu_offload_log(
            "transfer: "
            f"kind={_offload_kind(node)} "
            f"source_output=({_node_description(node)}) "
            f"offload_output={offload_node.name} "
            f"forward_wait={wait_offload_node.name} "
            f"reload_output={reload_node.name} "
            f"backward_wait={wait_node.name} "
            f"last_use={getattr(last_use_arg, 'name', '<none>')}"
        )
        total_bytes += _tensor_bytes(val)

    deferred = defer_offload_waits(gm, n_layers=0)

    gm.graph.lint()
    gm.recompile()
    logger.info(
        "CPU offload: offloaded %d tensors (%.2f MB), %d with view replay, "
        "deferred %d forward waits",
        len(offloadable),
        total_bytes / 1024 / 1024,
        replay_count,
        deferred,
    )
    return gm


def _reload_shape_nodes(reload_node: Node) -> list[Node]:
    shape_nodes: list[Node] = []
    for shape_spec in reload_node.args[2:4]:
        for value in shape_spec:
            if isinstance(value, Node):
                shape_nodes.append(value)
    return shape_nodes


def _move_reload_before_anchor(
    reload_node: Node, anchor: Node, node_order: dict[Node, int]
) -> bool:
    """Advance a reload and symbolic layout reads after all their inputs."""
    shape_nodes = set(_reload_shape_nodes(reload_node))
    movable = {
        node
        for node in shape_nodes
        if node.target in {aten.sym_size.int, aten.sym_stride.int}
    }
    dependencies = set(reload_node.all_input_nodes) - movable
    for node in movable:
        dependencies.update(set(node.all_input_nodes) - movable)
    required = max((node_order[node] for node in dependencies), default=-1)
    target_index = max(node_order[anchor], required + 1)
    if target_index >= node_order[reload_node]:
        return False
    if target_index != node_order[anchor]:
        anchor = next(
            node for node, index in node_order.items() if index == target_index
        )
    for node in sorted(movable, key=node_order.__getitem__):
        if node_order[node] >= target_index:
            anchor.prepend(node)
    anchor.prepend(reload_node)
    return True


_AO_OPS = {
    AO_OPS.offload.default,
    AO_OPS.reload.default,
    AO_OPS.wait_tensor.default,
}


def defer_offload_waits(
    gm: torch.fx.GraphModule,
    n_layers: int = 1,
) -> int:
    """Move forward D2H waits to layer ends, after offload and last use.

    The same layer-based rule repairs newly inserted waits and reapplies
    deferral after communication scheduling, independently of AG offload.
    Existing waits never move earlier or past their first consumer.
    """
    graph_nodes = list(gm.graph.nodes)
    node_order = {node: index for index, node in enumerate(graph_nodes)}
    forward_nodes = []
    for node in graph_nodes:
        if node.op == "call_function" and _is_backward_node(node):
            break
        forward_nodes.append(node)
    layer_ends: dict[int, Node] = {}
    for node in forward_nodes:
        if node.op != "call_function" or node.target in _AO_OPS:
            continue
        layer_id = _get_layer_id(node)
        if layer_id != _NOT_IN_LAYERS:
            layer_ends[layer_id] = node
    layers = list(layer_ends)
    layer_position = {layer_id: index for index, layer_id in enumerate(layers)}
    moved = 0
    for wait_node in forward_nodes:
        if wait_node.target != AO_OPS.wait_tensor.default or not wait_node.args:
            continue
        offload_node = wait_node.args[0]
        if (
            not isinstance(offload_node, Node)
            or offload_node.target != AO_OPS.offload.default
        ):
            continue
        source_node = offload_node.args[0]
        anchor = offload_node
        position = layer_position.get(_get_layer_id(source_node))
        if position is not None:
            target_layer = layers[min(position + max(0, n_layers), len(layers) - 1)]
            anchor = layer_ends[target_layer]
        dependencies = [anchor, offload_node, *wait_node.all_input_nodes]
        anchor = max(dependencies, key=node_order.__getitem__)
        if node_order[anchor] <= node_order[wait_node]:
            continue
        if any(node_order[user] <= node_order[anchor] for user in wait_node.users):
            continue
        anchor.append(wait_node)
        moved += 1
    return moved


def prefetch_reloads(gm: torch.fx.GraphModule, n_layers: int) -> int:
    """Prefetch into the preceding backward layer's first legal dense node.

    Select dense nodes using the communication scheduler's predicate. If
    the target layer has a backward AG, its wait is a lower bound for the
    anchor; otherwise use that layer's first dense node. Reload waits stay
    at their consumers, and source/layout dependencies bound each move.
    The layer lookahead is the only additional GPU residency control.
    """
    if n_layers <= 0:
        return 0
    from .fsdp_passes import _is_dense_region_target_node

    graph_nodes = list(gm.graph.nodes)
    node_order = {node: index for index, node in enumerate(graph_nodes)}
    backward_nodes = [
        node
        for node in graph_nodes
        if node.op == "call_function" and _is_backward_node(node)
    ]
    dense_by_layer: dict[int, list[Node]] = {}
    first_dense = None
    for node in backward_nodes:
        if node.target in _AO_OPS or not _is_dense_region_target_node(node):
            continue
        if first_dense is None:
            first_dense = node
        layer_id = _get_layer_id(node)
        if layer_id != _NOT_IN_LAYERS:
            dense_by_layer.setdefault(layer_id, []).append(node)
    if not dense_by_layer:
        return 0

    ag_boundaries: dict[int, int] = {}
    for node in backward_nodes:
        if not _is_all_gather_node(node):
            continue
        wait_node = next(
            (
                user
                for user in node.users
                if user.target is torch.ops._c10d_functional.wait_tensor.default
                and _is_backward_node(user)
            ),
            None,
        )
        ag_boundaries.setdefault(_get_layer_id(node), node_order[wait_node or node])
    layers = list(dense_by_layer)
    layer_position = {layer_id: index for index, layer_id in enumerate(layers)}
    anchors = {
        layer_id: next(
            (
                node
                for node in nodes
                if node_order[node] > ag_boundaries.get(layer_id, -1)
            ),
            None,
        )
        for layer_id, nodes in dense_by_layer.items()
    }
    moved = 0
    for reload_node in backward_nodes:
        if reload_node.target != AO_OPS.reload.default:
            continue
        position = layer_position.get(_get_layer_id(reload_node))
        if position is None:
            continue
        target_position = position - n_layers
        anchor = (
            first_dense if target_position < 0 else anchors[layers[target_position]]
        )
        if anchor is not None and _move_reload_before_anchor(
            reload_node, anchor, node_order
        ):
            moved += 1
    if moved:
        logger.info(
            "CPU offload prefetch: moved %d reloads %d layer(s) ahead",
            moved,
            n_layers,
        )
    return moved
