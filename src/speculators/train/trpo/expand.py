"""Expand a DSpark-style Markov tree pool from one backbone block."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch

from speculators.tree.pack import PackMode, pack_tree_nodes
from speculators.tree.types import PackedTree


@dataclass
class ExpandedPackedTree:
    """Packed draft tree plus the live expand parents used at each depth."""

    packed: PackedTree
    frontier_parents: list[list[int]]
    # Detached cumulative path logprobs of the kept-k frontier after each depth.
    frontier_path_scores: list[torch.Tensor] = field(default_factory=list)


def _draft_ids_to_target(draft: Any, draft_ids: torch.Tensor) -> torch.Tensor:
    if not getattr(draft, "use_draft_vocab", False) or getattr(draft, "d2t", None) is None:
        return draft_ids
    return (draft_ids + draft.d2t.to(draft_ids.device)).long()


def _frontier_step_logits(
    draft: Any,
    *,
    depth_logits: torch.Tensor,
    depth_hidden: torch.Tensor,
    frontier_target_tokens: torch.Tensor,
    frontier_states: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    markov_head = getattr(draft, "markov_head", None)
    width = int(frontier_target_tokens.numel())
    if markov_head is None:
        return depth_logits.unsqueeze(0).expand(width, -1), None

    step_hidden = depth_hidden.unsqueeze(0).expand(width, -1)
    if getattr(markov_head, "head_type", None) == "rnn":
        previous = markov_head.prev_embeddings(frontier_target_tokens.long())
        previous = previous.to(markov_head.markov_w2.weight.dtype)
        if frontier_states is None:
            frontier_states = previous.new_zeros(width, markov_head.markov_rank)
        else:
            frontier_states = frontier_states.to(previous.dtype)
        recurrent_input = torch.cat(
            [frontier_states, previous, step_hidden.to(previous.dtype)],
            dim=-1,
        )
        gate_raw, candidate_raw, output_raw = markov_head.joint_proj(
            recurrent_input
        ).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        new_states = gate * frontier_states + (1.0 - gate) * torch.tanh(candidate_raw)
        bias = markov_head.markov_w2(torch.tanh(output_raw))
        return depth_logits.unsqueeze(0) + bias, new_states

    bias = markov_head.block_bias(
        prev_token_ids=frontier_target_tokens.reshape(-1, 1),
        hidden_states=step_hidden.unsqueeze(1),
    )[:, 0, :]
    return depth_logits.unsqueeze(0) + bias, None


def expand_and_pack_tree(
    draft: Any,
    *,
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
    max_proposal_tokens: int,
    top_k: int,
    max_nodes: int,
    pack_mode: PackMode = "leaf-up",
) -> ExpandedPackedTree:
    """Build candidate pool then pack. Proposal path is inference-style."""
    if int(top_k) < 2:
        raise ValueError("tree expansion requires top_k >= 2")
    device = block_base_logits.device
    first = int(first_draft_slot)
    stop = first + int(max_proposal_tokens)
    depth_logits = block_base_logits[first:stop, :]
    depth_hidden = block_hidden[first:stop, :]
    if depth_logits.shape[0] != int(max_proposal_tokens):
        raise RuntimeError(
            f"expected {max_proposal_tokens} draft depths, got {depth_logits.shape[0]}"
        )

    vocab_size = int(depth_logits.shape[-1])
    k = min(int(top_k), vocab_size)
    use_rnn = getattr(getattr(draft, "markov_head", None), "head_type", None) == "rnn"

    pool_tokens = torch.empty(0, dtype=torch.long, device=device)
    pool_scores = torch.empty(0, dtype=torch.float32, device=device)
    pool_parents = torch.empty(0, dtype=torch.long, device=device)
    pool_depths = torch.empty(0, dtype=torch.long, device=device)

    frontier_tokens = torch.tensor([anchor_token_id], dtype=torch.long, device=device)
    frontier_scores = torch.zeros(1, dtype=torch.float32, device=device)
    frontier_pool = torch.full((1,), -1, dtype=torch.long, device=device)
    frontier_states = None
    frontier_parents: list[list[int]] = []
    frontier_path_scores: list[torch.Tensor] = []

    if use_rnn and first > 0:
        for reserved_slot in range(first):
            _, frontier_states = _frontier_step_logits(
                draft,
                depth_logits=block_base_logits[reserved_slot, :],
                depth_hidden=block_hidden[reserved_slot, :],
                frontier_target_tokens=frontier_tokens,
                frontier_states=frontier_states,
            )

    with torch.no_grad():
        for depth in range(int(max_proposal_tokens)):
            frontier_parents.append([int(x) for x in frontier_tokens.detach().tolist()])
            width = int(frontier_tokens.numel())
            corrected_logits, new_states = _frontier_step_logits(
                draft,
                depth_logits=depth_logits[depth],
                depth_hidden=depth_hidden[depth],
                frontier_target_tokens=frontier_tokens,
                frontier_states=frontier_states,
            )
            log_probs = torch.log_softmax(corrected_logits.float(), dim=-1)
            top_values, top_draft_ids = log_probs.topk(k, dim=-1)
            top_target_ids = _draft_ids_to_target(draft, top_draft_ids)
            candidate_scores = frontier_scores.unsqueeze(1) + top_values
            num_candidates = width * k
            pool_start = int(pool_tokens.numel())

            pool_parents = torch.cat(
                [pool_parents, frontier_pool.repeat_interleave(k)]
            )
            pool_tokens = torch.cat([pool_tokens, top_target_ids.reshape(-1)])
            pool_scores = torch.cat([pool_scores, candidate_scores.reshape(-1)])
            pool_depths = torch.cat(
                [
                    pool_depths,
                    torch.full(
                        (num_candidates,), depth, dtype=torch.long, device=device
                    ),
                ]
            )

            keep = min(k, num_candidates)
            selected = candidate_scores.reshape(-1).topk(keep).indices
            frontier_tokens = top_target_ids.reshape(-1)[selected]
            frontier_scores = candidate_scores.reshape(-1)[selected]
            frontier_pool = pool_start + selected
            frontier_path_scores.append(frontier_scores.detach())
            if use_rnn and new_states is not None:
                frontier_states = new_states[selected // k]

    packed = pack_tree_nodes(
        pool_tokens=pool_tokens,
        pool_parents=pool_parents,
        pool_depths=pool_depths,
        pool_scores=pool_scores,
        max_nodes=max_nodes,
        top_k=top_k,
        mode=pack_mode,
    )
    return ExpandedPackedTree(
        packed=packed,
        frontier_parents=frontier_parents,
        frontier_path_scores=frontier_path_scores,
    )


def _target_to_draft_id(draft: Any, token_id: int, *, vocab_size: int) -> int | None:
    """Map a target token id onto the draft logit index, or None if missing."""
    tok = int(token_id)
    if getattr(draft, "use_draft_vocab", False) and getattr(draft, "t2d", None) is not None:
        t2d = draft.t2d
        if tok < 0 or tok >= int(t2d.numel()) or not bool(t2d[tok]):
            return None
        d2t = draft.d2t
        matches = (torch.arange(d2t.numel(), device=d2t.device) + d2t) == tok
        if not bool(matches.any()):
            return None
        return int(torch.arange(d2t.numel(), device=d2t.device)[matches][0].item())
    if tok < 0 or tok >= int(vocab_size):
        return None
    return tok


def _logits_for_prev(
    draft: Any,
    *,
    prev_token_id: int,
    depth_logits: torch.Tensor,
    depth_hidden: torch.Tensor,
) -> torch.Tensor:
    """Expansion logits at one parent token (same path as replay / vanilla Markov)."""
    markov_head = getattr(draft, "markov_head", None)
    if markov_head is None:
        return depth_logits
    prev = torch.tensor(
        [[int(prev_token_id)]], dtype=torch.long, device=depth_logits.device
    )
    bias = markov_head.block_bias(
        prev_token_ids=prev,
        hidden_states=depth_hidden.unsqueeze(0).unsqueeze(0),
    )[0, 0]
    return depth_logits + bias


def gold_enter_loss(
    draft: Any,
    *,
    gold_token_ids: list[int],
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Teacher-forced gold CE + rank vs the actual top-k at each gold parent.

    Discrete expand stays ``no_grad``; gradients only flow through gold logits.
    Rank is log(1 + sum_{j in top-k} exp(s_j - s_gold)).
    """
    zero = block_base_logits.sum() * 0.0
    metrics = {"gold_in_topk": 0.0, "gold_enter_depths": 0.0}
    if not gold_token_ids:
        return zero, zero, metrics

    vocab_size = int(block_base_logits.shape[-1])
    k = max(1, min(int(top_k), vocab_size))
    nlls: list[torch.Tensor] = []
    ranks: list[torch.Tensor] = []
    hits = 0
    prev = int(anchor_token_id)
    first = int(first_draft_slot)

    for depth, gold_tok in enumerate(gold_token_ids):
        slot = first + depth
        if slot >= int(block_base_logits.shape[0]):
            break
        logits = _logits_for_prev(
            draft,
            prev_token_id=prev,
            depth_logits=block_base_logits[slot],
            depth_hidden=block_hidden[slot],
        )
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        gold_id = _target_to_draft_id(draft, gold_tok, vocab_size=vocab_size)
        if gold_id is None:
            prev = int(gold_tok)
            continue
        s_gold = log_probs[gold_id]
        nlls.append(-s_gold)
        top_values, top_ids = log_probs.topk(k, dim=-1)
        delta = torch.cat(
            [s_gold.new_zeros(1), (top_values - s_gold).reshape(-1)],
            dim=0,
        )
        ranks.append(torch.logsumexp(delta, dim=0))
        if int(gold_id) in {int(x) for x in top_ids.detach().tolist()}:
            hits += 1
        prev = int(gold_tok)

    if not nlls:
        return zero, zero, metrics
    ce = torch.stack(nlls).mean()
    rank = torch.stack(ranks).mean()
    n = float(len(nlls))
    metrics["gold_in_topk"] = float(hits) / n
    metrics["gold_enter_depths"] = n
    return ce, rank, metrics


def live_coverage_loss(
    draft: Any,
    *,
    frontier_parents: list[list[int]],
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    block_target_logits: torch.Tensor,
    first_draft_slot: int,
    top_k: int,
    top_j: int | None = None,
    margin: float = 1.0,
    hinge_cap: float = 4.0,
    decay_gamma: float = 4.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """TreeSpark coverage hinge on live expand parents (not gold parents).

    At parent ``u`` of depth ``d``, push target top-J tokens across the k-th
    draft logit. Discrete expand stays detached; logits are recomputed with grad.
    """
    zero = block_base_logits.sum() * 0.0
    metrics = {"coverage_parents": 0.0, "coverage_depths": 0.0}
    if not frontier_parents:
        return zero, metrics

    vocab_size = int(block_base_logits.shape[-1])
    k = max(1, min(int(top_k), vocab_size))
    j_count = max(1, min(int(top_j if top_j is not None else top_k), vocab_size))
    first = int(first_draft_slot)
    num = zero
    den = zero
    n_parents = 0
    n_depths = 0

    for depth, parents in enumerate(frontier_parents):
        if not parents:
            continue
        slot = first + depth
        if slot >= int(block_base_logits.shape[0]):
            break
        if slot >= int(block_target_logits.shape[0]):
            break
        target_probs = torch.softmax(block_target_logits[slot].float(), dim=-1)
        top_p, top_ids = target_probs.topk(j_count, dim=-1)
        mass = top_p.sum()
        eta = math.exp(-float(depth) / float(decay_gamma)) if decay_gamma > 0 else 1.0
        n_depths += 1
        for prev in parents:
            logits = _logits_for_prev(
                draft,
                prev_token_id=int(prev),
                depth_logits=block_base_logits[slot],
                depth_hidden=block_hidden[slot],
            ).float()
            boundary = logits.topk(k, dim=-1).values[-1]
            selected = logits[top_ids]
            hinge = (float(margin) - selected + boundary).clamp_min(0.0)
            if hinge_cap > 0:
                hinge = hinge.clamp_max(float(hinge_cap))
            num = num + float(eta) * (hinge * top_p).sum()
            den = den + float(eta) * mass
            n_parents += 1

    metrics["coverage_parents"] = float(n_parents)
    metrics["coverage_depths"] = float(n_depths)
    if n_parents == 0:
        return zero, metrics
    return num / (den + 1e-8), metrics


def replay_node_logprobs(
    draft: Any,
    *,
    tree_tokens: list[int],
    tree_parents: list[int],
    tree_depths: list[int],
    active_indices: list[int],
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
) -> torch.Tensor:
    """Return logπ(token|parent) for ``active_indices`` with grad enabled."""
    if not active_indices:
        return block_base_logits.new_zeros(0)

    vocab_size = int(block_base_logits.shape[-1])
    logps: list[torch.Tensor] = []

    for node_i in active_indices:
        depth = int(tree_depths[node_i])
        slot = int(first_draft_slot) + depth
        parent = tree_parents[node_i]
        prev_tok = (
            int(anchor_token_id) if parent < 0 else int(tree_tokens[parent])
        )
        logits = _logits_for_prev(
            draft,
            prev_token_id=prev_tok,
            depth_logits=block_base_logits[slot],
            depth_hidden=block_hidden[slot],
        )
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        draft_id = _target_to_draft_id(
            draft, int(tree_tokens[node_i]), vocab_size=vocab_size
        )
        if draft_id is None:
            logps.append(log_probs.new_zeros(()))
            continue
        logps.append(log_probs[draft_id])

    return torch.stack(logps)
