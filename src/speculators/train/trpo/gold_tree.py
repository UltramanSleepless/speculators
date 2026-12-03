"""Gold-tree ranking loss: first-miss wide local + conditional path.

Eval-protocol expand stays ``no_grad``. The packed gold prefix is computed first;
only the first miss depth gets a loss. Easy depths are diagnostics only.

    L = mean_{miss} [ w_{d*} (L_local_wide + λ L_path * 1[local in k]) ]
    L_local_wide = log(1 + sum_{j: z_j > z_g} exp(z_j - z_g))
    w_d = exp(-d / γ)
"""

from __future__ import annotations

from typing import Any

import torch

from speculators.models.dspark.metrics import compute_metrics as dspark_compute_metrics
from speculators.models.metrics import LossConfig, resolve_loss_config
from speculators.train.trpo.expand import (
    _logits_for_prev,
    _target_to_draft_id,
    expand_and_pack_tree,
)
from speculators.train.trpo.reward import packed_gold_prefix_len
from speculators.train.trpo.slot import slot_reward
from speculators.train.trpo.step import (
    TRPO_DIAG_DEPTHS,
    _first_draft_slot,
    _gold_tokens_for_anchor,
    _gold_tokens_from_target_logits,
    _proposal_tokens,
    _sample_from_anchor,
    finalize_trpo_metrics,
)
from speculators.tree.pack import PackMode

_DEFAULT_LOSS_CONFIG: LossConfig = resolve_loss_config('{"ce": 0.1, "tv": 0.9}')


def listwise_log1p_sumexp(neg_scores: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """``log(1 + sum_j exp(s_j - s_pos))``; empty negatives → 0."""
    if int(neg_scores.numel()) == 0:
        return pos * 0.0
    delta = neg_scores.reshape(-1).float() - pos.float()
    return torch.logaddexp(pos.new_zeros(()), torch.logsumexp(delta, dim=0))


def local_listwise(
    logits: torch.Tensor,
    gold_id: int,
    k: int,
) -> tuple[torch.Tensor, bool]:
    """Listwise vs current top-k occupants, excluding gold itself.

    ``log(1 + sum_{j in topk \\ {g}} exp(z_j - z_g))``. Gradients lift gold and
    push down every current sibling that is occupying a top-k slot.
    """
    z = logits.float()
    z_gold = z[int(gold_id)]
    kk = max(1, min(int(k), int(z.numel())))
    top_vals, top_ids = z.topk(kk)
    in_topk = bool((top_ids == int(gold_id)).any().item())
    neg = top_vals[top_ids != int(gold_id)]
    return listwise_log1p_sumexp(neg, z_gold), in_topk


def local_listwise_wide(
    logits: torch.Tensor,
    gold_id: int,
    k: int,
) -> tuple[torch.Tensor, bool, int]:
    """Listwise vs every token currently beating gold.

    ``log(1 + sum_{j: z_j > z_g} exp(z_j - z_g))``. Needed when gold rank ≫ k;
    top-k-only negatives cannot leapfrog the wall between k and gold.
    """
    z = logits.float().reshape(-1)
    gid = int(gold_id)
    z_gold = z[gid]
    better = z > z_gold
    rank = int(better.sum().item()) + 1
    in_topk = rank <= max(1, int(k))
    return listwise_log1p_sumexp(z[better], z_gold), in_topk, rank


def gold_logit_rank(logits: torch.Tensor, gold_id: int) -> int:
    """1-indexed rank on logits; ties count as gold winning."""
    z = logits.detach().reshape(-1).float()
    return int((z > z[int(gold_id)]).sum().item()) + 1


def classify_first_miss(
    *,
    parent_in_frontier: bool,
    in_local: bool,
    in_path: bool,
) -> str:
    """Why packed gold prefix stops: parent / local / frontier / pack."""
    if not parent_in_frontier:
        return "parent"
    if not in_local:
        return "local"
    if not in_path:
        return "frontier"
    return "pack"


def path_listwise(
    s_gold: torch.Tensor,
    frontier_scores: torch.Tensor | None,
) -> tuple[torch.Tensor, bool]:
    """Listwise vs detached live-frontier path scores."""
    zero = s_gold * 0.0
    if frontier_scores is None or int(frontier_scores.numel()) == 0:
        return zero, False
    scores = frontier_scores.detach().flatten().float().to(device=s_gold.device)
    in_k = bool((s_gold.detach() >= scores.min()).item())
    return listwise_log1p_sumexp(scores, s_gold), in_k


def sample_trpo_anchors(valid_idx: torch.Tensor, k: int) -> torch.Tensor:
    """Uniform sample of ``k`` valid block indices; not a prefix slice."""
    n = int(valid_idx.numel())
    take = min(int(k), n)
    if take <= 0:
        return valid_idx[:0]
    if take == n:
        return valid_idx
    perm = torch.randperm(n, device=valid_idx.device)[:take]
    return valid_idx[perm]


def _apply_markov_to_blocks(
    draft: Any,
    logits: torch.Tensor,  # [1, A*B, V]
    hidden: torch.Tensor,  # [1, A*B, H]
    input_ids: torch.Tensor,
    anchored_block_indices: torch.Tensor,
    num_blocks: int,
) -> torch.Tensor:
    """Add DSpark Markov bias onto backbone logits (same as DSpark.forward)."""
    markov_head = getattr(draft, "markov_head", None)
    if markov_head is None:
        return logits
    block = int(draft.block_size)
    block_tokens = input_ids[0, anchored_block_indices].view(num_blocks, block)
    if getattr(draft.config, "sample_from_anchor", True):
        prev_token_ids = block_tokens
    else:
        prev_token_ids = torch.cat(
            [block_tokens[:, :1], block_tokens[:, :-1]], dim=1
        )
    hidden_blocks = hidden.view(num_blocks, block, -1)
    prev_emb = markov_head.prev_embeddings(prev_token_ids)
    markov_bias = markov_head.block_bias(
        prev_token_ids=prev_token_ids,
        hidden_states=hidden_blocks,
        prev_emb=prev_emb,
    )
    return (logits.view(num_blocks, block, -1) + markov_bias).view_as(logits)


def _backbone_with_seed(
    model: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    max_anchors: int,
    anchor_seed: int,
):
    device = hidden_states.device
    cpu_state = torch.get_rng_state()
    npu_state = None
    if device.type == "npu" and hasattr(torch, "npu"):
        npu_state = torch.npu.get_rng_state()
    cuda_state = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state()
    try:
        torch.manual_seed(anchor_seed)
        if device.type == "npu" and hasattr(torch, "npu"):
            torch.npu.manual_seed_all(anchor_seed)
        elif device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.manual_seed_all(anchor_seed)
        return model._backbone_forward(  # noqa: SLF001
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
        )
    finally:
        torch.set_rng_state(cpu_state)
        if npu_state is not None:
            torch.npu.set_rng_state(npu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state)


def compute_gold_tree_batch_loss(
    draft: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    max_anchors: int = 256,
    max_trpo_anchors: int = 32,
    tree_top_k: int = 4,
    tree_max_nodes: int = 32,
    tree_pack_mode: PackMode = "leaf-up",
    reward_gamma: float = 4.0,
    dspark_omega: float = 0.0,
    path_lambda: float = 1.0,
    first_miss_alpha: float = 1.0,
    loss_config: LossConfig | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """First-miss wide local + path only if local already in top-k."""
    del kwargs
    omega = float(dspark_omega)
    anchor_seed = int(input_ids.detach().sum().item()) % (2**31 - 1)
    shared = dict(
        hidden_states=hidden_states,
        input_ids=input_ids,
        loss_mask=loss_mask,
        verifier_last_hidden_states=verifier_last_hidden_states,
        document_ids=document_ids,
        position_ids=position_ids,
        max_anchors=max_anchors,
        anchor_seed=anchor_seed,
    )
    hidden, base_logits, targets, aligned_loss_mask, anchored_block_indices = (
        _backbone_with_seed(draft, **shared)
    )

    block = int(draft.block_size)
    num_blocks = int(base_logits.shape[1] // block)
    if omega == 0.0:
        dspark_loss = base_logits.sum() * 0.0
    else:
        policy_logits = _apply_markov_to_blocks(
            draft, base_logits, hidden, input_ids, anchored_block_indices, num_blocks
        )
        dspark_loss, _dspark_metrics = dspark_compute_metrics(
            policy_logits,
            targets,
            None,
            aligned_loss_mask,
            block,
            loss_config=loss_config or _DEFAULT_LOSS_CONFIG,
            gamma=reward_gamma,
            confidence_head_alpha=0.0,
            sample_from_anchor=_sample_from_anchor(draft),
        )

    base_blocks = base_logits.view(num_blocks, block, -1)
    hidden_blocks = hidden.view(num_blocks, block, -1)
    target_blocks = targets.view(num_blocks, block, -1)
    mask_blocks = aligned_loss_mask.view(num_blocks, block)
    anchor_positions = anchored_block_indices.view(num_blocks, block)[:, 0]

    valid = mask_blocks.any(dim=-1)
    valid_idx = torch.nonzero(valid, as_tuple=False).view(-1)
    if valid_idx.numel() == 0:
        loss = base_logits.sum() * 0.0 + omega * dspark_loss
        return loss, finalize_trpo_metrics(
            {
                "trpo_ce": float(dspark_loss.detach().item()),
                "trpo_dspark": float(dspark_loss.detach().item()),
                "trpo_loss": float(loss.detach().item()),
            }
        )

    chosen = sample_trpo_anchors(valid_idx, int(max_trpo_anchors))
    k_anc = int(chosen.numel())
    first_slot = _first_draft_slot(draft)
    prop_len = _proposal_tokens(draft)
    sfa = _sample_from_anchor(draft)
    vocab_size = int(base_logits.shape[-1])
    k_tree = max(1, int(tree_top_k))
    lam = float(path_lambda)
    del first_miss_alpha  # loss is already first-miss only; α would only rescale.

    layer_terms: list[torch.Tensor] = []
    local_raw: list[torch.Tensor] = []
    path_raw: list[torch.Tensor] = []
    n_layers = 0.0
    n_path = 0.0
    prefix_sum = 0.0
    gold_in_sum = 0.0
    path_in_sum = 0.0
    weight_sum = 0.0
    n_trees = 0.0
    rank_sum = 0.0
    rank_n = 0.0
    rank_gt_k = 0.0
    rank_gt_20 = 0.0
    miss_n = 0.0
    miss_depth_sum = 0.0
    miss_rank_sum = 0.0
    miss_rank_n = 0.0
    miss_reason = {"local": 0.0, "frontier": 0.0, "pack": 0.0, "parent": 0.0}
    depth_in_sum = [0.0] * TRPO_DIAG_DEPTHS
    depth_in_n = [0.0] * TRPO_DIAG_DEPTHS
    depth_miss = [0.0] * TRPO_DIAG_DEPTHS
    agree_sum = 0.0

    for bi in chosen.tolist():
        anchor = int(anchor_positions[bi].item())
        data_gold = _gold_tokens_for_anchor(
            input_ids,
            anchor=anchor,
            proposal_tokens=prop_len,
            sample_from_anchor=sfa,
        )
        gold, agree = _gold_tokens_from_target_logits(
            target_blocks[bi],
            first_draft_slot=first_slot,
            proposal_tokens=prop_len,
            draft=draft,
            data_tokens=data_gold,
            slot_mask=mask_blocks[bi],
        )
        if len(gold) < 1:
            continue
        agree_sum += float(agree)
        n_slots = min(len(gold), prop_len, max(0, block - first_slot))
        if n_slots < 1:
            continue
        expanded = expand_and_pack_tree(
            draft,
            anchor_token_id=int(input_ids[0, anchor].item()),
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            first_draft_slot=first_slot,
            max_proposal_tokens=n_slots,
            top_k=k_tree,
            max_nodes=tree_max_nodes,
            pack_mode=tree_pack_mode,
        )
        prefix = int(packed_gold_prefix_len(expanded.packed, gold[:n_slots]))
        prefix_sum += float(prefix)
        first_miss = prefix if prefix < n_slots else None
        n_trees += 1.0
        frontier_parent_sets = [
            {int(x) for x in parents} for parents in expanded.frontier_parents
        ]
        in_local_at: dict[int, bool] = {}
        in_path_at: dict[int, bool] = {}
        parent_front_at: dict[int, bool] = {}
        rank_at: dict[int, int] = {}

        prev_token = int(input_ids[0, anchor].item())
        s_gold = base_blocks[bi, first_slot].sum() * 0.0
        for depth, gold_tok in enumerate(gold[:n_slots]):
            slot = first_slot + depth
            if slot >= block:
                break
            gold_id = _target_to_draft_id(draft, gold_tok, vocab_size=vocab_size)
            if gold_id is None:
                prev_token = int(gold_tok)
                continue
            logits = _logits_for_prev(
                draft,
                prev_token_id=prev_token,
                depth_logits=base_blocks[bi, slot],
                depth_hidden=hidden_blocks[bi, slot],
            )
            is_miss_layer = first_miss is not None and depth == first_miss
            l_local, in_local, rank = local_listwise_wide(logits, gold_id, k_tree)
            log_probs = torch.log_softmax(logits.float(), dim=-1)
            step_s = log_probs[gold_id]
            # Prefix already survived; path grad only through the miss step.
            s_gold = s_gold.detach() + (step_s if is_miss_layer else step_s.detach())
            parent_in_frontier = (
                depth < len(frontier_parent_sets)
                and int(prev_token) in frontier_parent_sets[depth]
            )
            # Parent is in the packed tree at depth d iff d==0 (anchor) or prefix>=d.
            parent_in_tree = depth == 0 or prefix >= depth
            in_path = False
            l_path = step_s * 0.0
            if parent_in_tree:
                frontier = (
                    expanded.frontier_path_scores[depth]
                    if depth < len(expanded.frontier_path_scores)
                    else None
                )
                l_path, in_path = path_listwise(s_gold, frontier)
                n_path += 1.0
                path_in_sum += float(in_path)
            if is_miss_layer:
                w_d = float(slot_reward(depth, reward_gamma))
                path_term = l_path if in_local else l_local * 0.0
                layer_terms.append(w_d * (l_local + lam * path_term))
                local_raw.append(l_local.detach())
                if in_local:
                    path_raw.append(path_term.detach())
                weight_sum += w_d
            n_layers += 1.0
            gold_in_sum += float(in_local)
            rank_sum += float(rank)
            rank_n += 1.0
            rank_gt_k += float(rank > k_tree)
            rank_gt_20 += float(rank > 20)
            in_local_at[depth] = in_local
            in_path_at[depth] = bool(in_path)
            parent_front_at[depth] = parent_in_frontier
            rank_at[depth] = rank
            if depth < TRPO_DIAG_DEPTHS:
                depth_in_sum[depth] += float(in_local)
                depth_in_n[depth] += 1.0
            prev_token = int(gold_tok)

        if first_miss is not None:
            miss_n += 1.0
            miss_depth_sum += float(first_miss)
            if first_miss < TRPO_DIAG_DEPTHS:
                depth_miss[first_miss] += 1.0
            if first_miss in in_local_at:
                reason = classify_first_miss(
                    parent_in_frontier=parent_front_at[first_miss],
                    in_local=in_local_at[first_miss],
                    in_path=in_path_at[first_miss],
                )
                miss_reason[reason] += 1.0
                miss_rank_sum += float(rank_at[first_miss])
                miss_rank_n += 1.0

    if layer_terms:
        l_tree = torch.stack(layer_terms).mean()
        mean_local = float(torch.stack(local_raw).mean().item())
        mean_path = float(torch.stack(path_raw).mean().item()) if path_raw else 0.0
    else:
        l_tree = base_logits.sum() * 0.0
        mean_local = 0.0
        mean_path = 0.0

    loss = l_tree + omega * dspark_loss
    n_anc = float(k_anc)
    dspark_val = float(dspark_loss.detach().item())
    diag = {
        "trpo_gold_rank": rank_sum / rank_n if rank_n else 0.0,
        "trpo_rank_gt_k": rank_gt_k / rank_n if rank_n else 0.0,
        "trpo_rank_gt_20": rank_gt_20 / rank_n if rank_n else 0.0,
        "trpo_miss_frac": miss_n / n_trees if n_trees else 0.0,
        "trpo_miss_depth": miss_depth_sum / miss_n if miss_n else 0.0,
        "trpo_miss_rank": miss_rank_sum / miss_rank_n if miss_rank_n else 0.0,
        "trpo_miss_local": miss_reason["local"] / n_trees if n_trees else 0.0,
        "trpo_miss_frontier": miss_reason["frontier"] / n_trees if n_trees else 0.0,
        "trpo_miss_pack": miss_reason["pack"] / n_trees if n_trees else 0.0,
        "trpo_miss_parent": miss_reason["parent"] / n_trees if n_trees else 0.0,
    }
    for d in range(TRPO_DIAG_DEPTHS):
        diag[f"trpo_d{d}_in_k"] = (
            depth_in_sum[d] / depth_in_n[d] if depth_in_n[d] else 0.0
        )
        diag[f"trpo_d{d}_miss"] = depth_miss[d] / n_trees if n_trees else 0.0
    metrics = finalize_trpo_metrics(
        {
            "trpo_anchors": n_anc,
            "trpo_nodes": n_layers / n_anc if n_anc else 0.0,
            "trpo_gold_nodes": prefix_sum / n_anc if n_anc else 0.0,
            "trpo_mean_reward_gold": (
                weight_sum / float(len(layer_terms)) if layer_terms else 0.0
            ),
            "trpo_pg": mean_local,
            "trpo_ce": dspark_val,
            "trpo_cov": 1.0 - (path_in_sum / n_path) if n_path else 0.0,
            "trpo_rank": mean_path,
            "trpo_gold_in_topk": float(gold_in_sum / n_layers) if n_layers else 0.0,
            "trpo_gold_prefix_packed": prefix_sum / n_anc if n_anc else 0.0,
            "trpo_loss": float(loss.detach().item()),
            "trpo_local": mean_local,
            "trpo_path": mean_path,
            "trpo_dspark": dspark_val,
            "trpo_gold_path_in_k": float(path_in_sum / n_path) if n_path else 0.0,
            "trpo_gold_agree": agree_sum / n_trees if n_trees else 0.0,
            **diag,
        }
    )
    loss = loss + 0.0 * base_logits.float().sum() * 0.0
    return loss, metrics


# Back-compat alias used by train_trpo.py / package exports.
compute_gold_tree_ppo_batch_loss = compute_gold_tree_batch_loss
