"""Inference-aligned tree objectives for DSpark training.

The draft tree is replayed with stop-gradient topology: expand each frontier
parent's top-k children, prune the frontier by joint path log-probability, and
pack the global top-N candidate pool with the same shallow-first tie break as
serving. Two objectives are built on this replay:

* Target-mass ranking (coverage), evaluated on frontier parents *before*
  packing. Target top-J tokens are pushed above the draft k-th logit with a
  weighted, optionally capped hinge.
* Tree survival NLL, evaluated on candidate nodes *after* packing. Each node is
  weighted by its detached target path mass and supervised by its conditional
  log-probability under the current drafter.

All tensors use DSpark's flattened-anchor layout: ``[num_anchors, block, ...]``.
The implementation deliberately has no batch dimension because DSpark's
training contract supplies one packed sequence per rank.
"""

import math
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch.nn.functional import log_softmax, softmax
from torch.utils.checkpoint import checkpoint

from speculators.models.dspark.model_definitions import MarkovHead

__all__ = [
    "DSparkTreeLossInputs",
    "build_tree_loss_inputs",
    "compute_tree_loss_terms",
    "normalize_tree_loss",
]


@dataclass
class DSparkTreeLossInputs:
    """Per-depth tensors from a stop-gradient draft-tree replay.

    Candidate nodes are flattened ``(frontier parent, top-k child)`` pairs.
    Token ids in the candidate pool remain in draft-vocabulary space; only the
    Markov head's previous-token input is converted to verifier ids.
    """

    # Differentiable log q_theta(child | parent), [anchors, fanout * top_k].
    node_logprobs: list[torch.Tensor] = field(default_factory=list)
    # Detached target path mass, with the same per-depth candidate layout.
    node_masses: list[torch.Tensor] = field(default_factory=list)
    node_valids: list[torch.Tensor] = field(default_factory=list)
    # Pre-packing parent ranking terms and detached target top-J mass.
    rank_hinges: list[torch.Tensor] = field(default_factory=list)
    rank_weights: list[torch.Tensor] = field(default_factory=list)
    # Prefix-valid supervision mask for each anchor, [anchors].
    depth_valids: list[torch.Tensor] = field(default_factory=list)
    # None means packing was disabled for every depth.
    node_packed_masks: list[torch.Tensor | None] = field(default_factory=list)
    argmax_survived: list[torch.Tensor] = field(default_factory=list)


def _subsample_anchor_indices(
    anchor_valid: torch.Tensor,
    num_sub: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Uniformly sample up to ``num_sub`` real anchors without replacement."""
    num_anchors = anchor_valid.numel()
    random_vals = torch.rand(num_anchors, device=anchor_valid.device)
    random_vals = torch.where(
        anchor_valid,
        random_vals,
        torch.full_like(random_vals, 2.0),
    )
    selected = random_vals.topk(num_sub, largest=False).indices
    keep_count = anchor_valid.sum().clamp(max=num_sub)
    selected_valid = torch.arange(num_sub, device=anchor_valid.device) < keep_count
    selected = torch.where(selected_valid, selected, torch.zeros_like(selected))
    return selected, selected_valid


def _tree_depth_segment(
    base_logits_d: torch.Tensor,
    hidden_d: torch.Tensor,
    frontier_target_tokens: torch.Tensor,
    frontier_states: torch.Tensor | None,
    topj_ids: torch.Tensor,
    topj_probs: torch.Tensor,
    *,
    markov_head: MarkovHead | None,
    top_k: int,
    margin: float,
    hinge_cap: float,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Compute one differentiable depth; topology inputs are stop-gradient."""
    num_anchors, fanout = frontier_target_tokens.shape
    step_hidden = hidden_d.unsqueeze(1).expand(-1, fanout, -1)
    if markov_head is None:
        corrected = base_logits_d.unsqueeze(1).expand(-1, fanout, -1)
        new_states = None
    else:
        bias, new_states = markov_head.step_bias(
            prev_token_ids=frontier_target_tokens,
            hidden_states=step_hidden,
            state=frontier_states,
        )
        corrected = base_logits_d.unsqueeze(1) + bias

    corrected = corrected.float()
    top_vals, top_draft_ids = corrected.topk(top_k, dim=-1)
    log_probs = log_softmax(corrected, dim=-1)
    node_logprobs = log_probs.gather(-1, top_draft_ids).reshape(
        num_anchors, fanout * top_k
    )

    # Push target-important tokens above the k-th draft logit. This term is
    # intentionally computed before global packing (coverage, not survival).
    z_kth = top_vals[..., -1:]
    z_topj = corrected.gather(
        -1,
        topj_ids.unsqueeze(1).expand(-1, fanout, -1),
    )
    hinge = (margin - z_topj + z_kth).clamp_min(0.0)
    if hinge_cap > 0:
        hinge = hinge.clamp_max(float(hinge_cap))
    rank_hinge = (hinge * topj_probs.unsqueeze(1)).sum(dim=-1)
    return (
        node_logprobs,
        top_draft_ids.reshape(num_anchors, fanout * top_k),
        rank_hinge,
        new_states,
    )


@torch.no_grad()
def _target_topj(
    target_logits_d: torch.Tensor,
    top_j: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_probs = softmax(target_logits_d.float(), dim=-1)
    topj_probs, topj_ids = target_probs.topk(top_j, dim=-1)
    return target_probs, topj_probs, topj_ids


def _draft_ids_to_target(
    draft_ids: torch.Tensor,
    d2t: torch.Tensor | None,
) -> torch.Tensor:
    if d2t is None:
        return draft_ids
    # d2t stores offsets from draft ids, not absolute verifier ids.
    return draft_ids + d2t[draft_ids]


def _validate_tree_shapes(
    base_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    aligned_target_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    eval_mask: torch.Tensor,
    anchor_valid: torch.Tensor,
) -> None:
    if base_logits.ndim != 3:  # noqa: PLR2004
        raise ValueError(
            "base_logits must have shape [anchors, block, draft_vocab], "
            f"got {tuple(base_logits.shape)}"
        )
    num_anchors, block_size, _ = base_logits.shape
    expected = (num_anchors, block_size)
    if hidden_states.shape[:2] != expected or hidden_states.ndim != 3:  # noqa: PLR2004
        raise ValueError(
            "hidden_states must have shape [anchors, block, hidden], "
            f"got {tuple(hidden_states.shape)}"
        )
    if aligned_target_logits.shape != base_logits.shape:
        raise ValueError(
            "aligned_target_logits must match base_logits, got "
            f"{tuple(aligned_target_logits.shape)} and {tuple(base_logits.shape)}"
        )
    if eval_mask.shape != expected:
        raise ValueError(
            f"eval_mask must have shape {expected}, got {tuple(eval_mask.shape)}"
        )
    if anchor_token_ids.shape != (num_anchors,) or anchor_valid.shape != (num_anchors,):
        raise ValueError("anchor_token_ids and anchor_valid must have shape [anchors]")


def build_tree_loss_inputs(
    *,
    markov_head: MarkovHead | None,
    base_logits: torch.Tensor,
    hidden_states: torch.Tensor,
    aligned_target_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    eval_mask: torch.Tensor,
    anchor_valid: torch.Tensor,
    d2t: torch.Tensor | None = None,
    sample_from_anchor: bool = True,
    top_k: int = 4,
    top_j: int = 0,
    margin: float = 1.0,
    num_anchors_sub: int = 32,
    max_nodes: int = 32,
    hinge_cap: float = 4.0,
    grad_checkpoint: bool = True,
) -> DSparkTreeLossInputs | None:
    """Replay the serving-time draft tree on a random subset of anchors.

    ``base_logits`` are pre-Markov draft logits. ``anchor_token_ids`` and the
    Markov head's previous-token inputs use verifier ids; expanded nodes and
    target argmax comparisons use draft ids. ``d2t`` converts between them.

    A zero ``max_nodes`` disables packing. A zero ``top_j`` selects ``top_k``.
    The supervision mask is made prefix-contiguous after slicing off reserved
    slots, so a hole at one depth excludes all deeper positions as well.
    """
    _validate_tree_shapes(
        base_logits,
        hidden_states,
        aligned_target_logits,
        anchor_token_ids,
        eval_mask,
        anchor_valid,
    )
    num_anchors, block_size, vocab_size = base_logits.shape
    first_slot = 0 if sample_from_anchor else 1
    num_depths = block_size - first_slot
    num_sub = min(int(num_anchors_sub), num_anchors)
    if num_sub <= 0 or num_depths <= 0:
        return None
    if max_nodes < 0:
        raise ValueError(f"max_nodes must be >= 0, got {max_nodes}")

    top_k = max(1, min(int(top_k), vocab_size))
    top_j = top_k if int(top_j) == 0 else int(top_j)
    top_j = max(1, min(top_j, vocab_size))
    use_rnn = markov_head is not None and markov_head.head_type == "rnn"
    anchor_valid = anchor_valid.bool()
    selected, selected_valid = _subsample_anchor_indices(anchor_valid, num_sub)

    base_sub = base_logits[selected]
    hidden_sub = hidden_states[selected]
    target_sub = aligned_target_logits[selected]
    # Apply the prefix rule only after removing reserved slot 0. Otherwise its
    # fixed zero loss mask would incorrectly erase every real proposal depth.
    # Ascend aclnnCumprod has no DT_BOOL kernel; run the prefix-AND in
    # float32 (exact for 0/1 values) and cast back.
    eval_sub = eval_mask[selected, first_slot:].to(torch.float32)
    eval_sub = eval_sub.cumprod(dim=-1).bool()
    anchor_tokens_sub = anchor_token_ids[selected].long()

    frontier_tokens = anchor_tokens_sub.unsqueeze(1)
    frontier_scores = base_logits.new_zeros((num_sub, 1), dtype=torch.float32)
    frontier_mass = torch.ones_like(frontier_scores)
    frontier_pool = torch.full(
        (num_sub, 1), -1, dtype=torch.long, device=base_logits.device
    )
    frontier_states = None

    # Reserved slot 0 still updates an RNN with the verified anchor, matching
    # both ordinary block training and tree inference. Its bias is not a draft
    # proposal and is therefore discarded.
    if use_rnn and first_slot > 0:
        for reserved_slot in range(first_slot):
            _, frontier_states = markov_head.step_bias(
                prev_token_ids=frontier_tokens,
                hidden_states=hidden_sub[:, reserved_slot].unsqueeze(1),
                state=frontier_states,
            )

    inputs = DSparkTreeLossInputs()
    pool_tokens_all: list[torch.Tensor] = []
    pool_scores_all: list[torch.Tensor] = []
    pool_depths_all: list[torch.Tensor] = []
    pool_parents_all: list[torch.Tensor] = []
    target_argmax_all: list[torch.Tensor] = []
    pool_offset = 0

    for depth in range(num_depths):
        slot = first_slot + depth
        fanout = frontier_tokens.shape[1]
        target_probs, topj_probs, topj_ids = _target_topj(target_sub[:, slot], top_j)
        segment_args = (
            base_sub[:, slot],
            hidden_sub[:, slot],
            frontier_tokens,
            frontier_states,
            topj_ids,
            topj_probs,
        )
        segment_kwargs = {
            "markov_head": markov_head,
            "top_k": top_k,
            "margin": margin,
            "hinge_cap": hinge_cap,
        }
        if grad_checkpoint and torch.is_grad_enabled():
            node_logprobs, flat_ids, rank_hinge, new_states = checkpoint(
                _tree_depth_segment,
                *segment_args,
                **segment_kwargs,
                use_reentrant=False,
            )
        else:
            node_logprobs, flat_ids, rank_hinge, new_states = _tree_depth_segment(
                *segment_args,
                **segment_kwargs,
            )

        depth_valid = eval_sub[:, depth] & selected_valid
        inputs.node_logprobs.append(node_logprobs)
        inputs.rank_hinges.append(rank_hinge)
        inputs.rank_weights.append(
            topj_probs.sum(dim=-1, keepdim=True).expand(-1, fanout)
        )
        inputs.depth_valids.append(depth_valid)

        with torch.no_grad():
            num_candidates = fanout * top_k
            node_mass = target_probs.gather(-1, flat_ids) * (
                frontier_mass.repeat_interleave(top_k, dim=-1)
            )
            inputs.node_masses.append(node_mass)
            inputs.node_valids.append(
                depth_valid.unsqueeze(-1).expand(-1, num_candidates)
            )
            target_argmax_all.append(target_probs.argmax(dim=-1))

            candidate_scores = frontier_scores.unsqueeze(-1) + (
                node_logprobs.detach().view(num_sub, fanout, top_k)
            )
            candidate_scores = candidate_scores.reshape(num_sub, num_candidates)
            pool_tokens_all.append(flat_ids)
            pool_scores_all.append(candidate_scores)
            pool_depths_all.append(
                torch.full(
                    (num_sub, num_candidates),
                    depth,
                    dtype=torch.long,
                    device=base_logits.device,
                )
            )
            pool_parents_all.append(frontier_pool.repeat_interleave(top_k, dim=-1))

            keep = min(top_k, num_candidates)
            selected_scores, selected_idx = candidate_scores.topk(keep, dim=-1)
            selected_draft_ids = flat_ids.gather(-1, selected_idx)
            frontier_tokens = _draft_ids_to_target(selected_draft_ids, d2t)
            frontier_scores = selected_scores
            frontier_mass = node_mass.gather(-1, selected_idx)
            frontier_pool = pool_offset + selected_idx
            if use_rnn:
                if new_states is None:
                    raise RuntimeError("RNN tree replay did not return a state")
                parent_idx = (
                    (selected_idx // top_k)
                    .unsqueeze(-1)
                    .expand(-1, -1, new_states.shape[-1])
                )
                frontier_states = new_states.detach().gather(1, parent_idx)
            pool_offset += num_candidates

    _pack_tree_and_walk_argmax(
        inputs=inputs,
        pool_tokens=pool_tokens_all,
        pool_scores=pool_scores_all,
        pool_depths=pool_depths_all,
        pool_parents=pool_parents_all,
        target_argmax=target_argmax_all,
        max_nodes=int(max_nodes),
    )
    return inputs


@torch.no_grad()
def _pack_tree_and_walk_argmax(
    *,
    inputs: DSparkTreeLossInputs,
    pool_tokens: list[torch.Tensor],
    pool_scores: list[torch.Tensor],
    pool_depths: list[torch.Tensor],
    pool_parents: list[torch.Tensor],
    target_argmax: list[torch.Tensor],
    max_nodes: int,
) -> None:
    """Pack global top-N exactly as serving, then walk the target-argmax chain."""
    scores = torch.cat(pool_scores, dim=-1)
    depths = torch.cat(pool_depths, dim=-1)
    tokens = torch.cat(pool_tokens, dim=-1)
    parents = torch.cat(pool_parents, dim=-1)
    num_sub, num_pool = scores.shape

    if max_nodes > 0:
        num_selected = min(max_nodes, num_pool)
        # Path log-probabilities are non-increasing with depth. Stable sorting
        # by score (descending), with shallower nodes first on ties, is thus
        # prefix closed and matches build_dspark_tree_proposal exactly.
        order = torch.argsort(depths, dim=-1, stable=True)
        depth_order_scores = scores.gather(-1, order)
        score_order = torch.argsort(
            depth_order_scores, dim=-1, descending=True, stable=True
        )
        order = order.gather(-1, score_order)
        packed_idx = order[..., :num_selected]
        packed_mask = torch.zeros_like(depths, dtype=torch.bool)
        packed_mask.scatter_(-1, packed_idx, True)
    else:
        packed_mask = torch.ones_like(depths, dtype=torch.bool)

    argmax_prev = torch.full((num_sub,), -1, dtype=torch.long, device=scores.device)
    alive = torch.ones(num_sub, dtype=torch.bool, device=scores.device)
    pool_offset = 0
    for depth, depth_candidates in enumerate(pool_tokens):
        num_candidates = depth_candidates.shape[-1]
        sl = slice(pool_offset, pool_offset + num_candidates)
        parents_d = parents[..., sl]
        tokens_d = tokens[..., sl]
        packed_d = packed_mask[..., sl]
        inputs.node_packed_masks.append(packed_d if max_nodes > 0 else None)
        match = (
            alive.unsqueeze(-1)
            & (parents_d == argmax_prev.unsqueeze(-1))
            & (tokens_d == target_argmax[depth].unsqueeze(-1))
            & packed_d
        )
        survived = match.any(dim=-1)
        # Sibling tokens are unique, so at most one candidate can match.
        match_idx = match.float().argmax(dim=-1)
        argmax_prev = torch.where(
            survived,
            torch.full_like(argmax_prev, pool_offset) + match_idx,
            argmax_prev,
        )
        alive = alive & survived
        inputs.argmax_survived.append(alive.clone())
        pool_offset += num_candidates


def compute_tree_loss_terms(
    *,
    tree_inputs: DSparkTreeLossInputs,
    loss_decay_gamma: float | None,
) -> dict[str, torch.Tensor]:
    """Return unweighted loss numerators/denominators and per-depth metrics.

    Ranking is deliberately *not* masked by ``node_packed_masks``: it improves
    coverage at every active frontier parent. Survival NLL and coverage metrics
    use only nodes retained by global packing.
    """
    if not tree_inputs.node_logprobs:
        raise ValueError("tree_inputs must contain at least one depth")
    zero = tree_inputs.node_logprobs[0].new_zeros((), dtype=torch.float32)
    nll_num = zero.clone()
    nll_den = zero.clone()
    rank_num = zero.clone()
    rank_den = zero.clone()
    terms: dict[str, torch.Tensor] = {}

    for depth, node_logprobs in enumerate(tree_inputs.node_logprobs):
        node_valid = tree_inputs.node_valids[depth]
        packed_mask = tree_inputs.node_packed_masks[depth]
        if packed_mask is not None:
            node_valid = node_valid & packed_mask
        node_valid_f = node_valid.float()
        node_mass = tree_inputs.node_masses[depth]
        nll_num = nll_num - (node_logprobs * node_mass * node_valid_f).sum()
        nll_den = nll_den + (node_mass * node_valid_f).sum()

        depth_valid_f = tree_inputs.depth_valids[depth].float()
        with torch.no_grad():
            coverage_num = (node_mass * node_valid_f).sum()
            coverage_den = depth_valid_f.sum()
            argmax_num = (
                tree_inputs.argmax_survived[depth].float() * depth_valid_f
            ).sum()
        terms[f"tree_mass_coverage@{depth}_sum"] = coverage_num
        terms[f"tree_mass_coverage@{depth}_total"] = coverage_den
        terms[f"tree_argmax_survival@{depth}_sum"] = argmax_num
        terms[f"tree_argmax_survival@{depth}_total"] = coverage_den.clone()

        depth_weight = depth_valid_f
        if loss_decay_gamma is not None and loss_decay_gamma > 0:
            depth_weight = depth_weight * math.exp(-depth / loss_decay_gamma)
        rank_valid = depth_weight.unsqueeze(-1)
        rank_num = rank_num + (tree_inputs.rank_hinges[depth] * rank_valid).sum()
        rank_den = rank_den + (tree_inputs.rank_weights[depth] * rank_valid).sum()

    terms.update(
        {
            "tree_nll_loss_sum": nll_num,
            "tree_nll_loss_total": nll_den,
            "tree_rank_loss_sum": rank_num,
            "tree_rank_loss_total": rank_den,
        }
    )
    return terms


def normalize_tree_loss(
    numerator: torch.Tensor,
    denominator: torch.Tensor,
) -> torch.Tensor:
    """Use a global mass denominator under DDP/FSDP gradient averaging.

    DDP averages parameter gradients across ranks. Multiplying the backward
    term by world size after dividing by the SUM-reduced global denominator
    yields the intended global mass-weighted objective. ``clamp_min`` keeps a
    zero-mass batch differentiable and exactly zero without a device sync.
    """
    world_size = 1
    global_denominator = denominator.detach().clone()
    if dist.is_available() and dist.is_initialized():
        world_size = dist.get_world_size()
        if world_size > 1:
            dist.all_reduce(global_denominator, op=dist.ReduceOp.SUM)
    return (numerator / global_denominator.clamp_min(1e-6)) * world_size


def zero_tree_loss_terms(reference: torch.Tensor) -> dict[str, torch.Tensor]:
    """Zero sum/total pairs for disabled tree objectives."""
    zero = reference.new_zeros((), dtype=torch.float32)
    return {
        "tree_nll_loss_sum": zero.clone(),
        "tree_nll_loss_total": zero.clone(),
        "tree_rank_loss_sum": zero.clone(),
        "tree_rank_loss_total": zero.clone(),
    }
