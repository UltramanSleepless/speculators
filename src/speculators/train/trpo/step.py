"""One-batch TRPO objective on top of a DSpark/DFlash draft backbone."""

from __future__ import annotations

from typing import Any

import torch

from speculators.train.trpo.advantage import compute_depth_advantages
from speculators.train.trpo.expand import (
    _draft_ids_to_target,
    expand_and_pack_tree,
    gold_enter_loss,
    live_coverage_loss,
    replay_node_logprobs,
)
from speculators.train.trpo.loss import trpo_loss_from_groups
from speculators.train.trpo.reward import (
    compute_node_rewards,
    packed_gold_prefix_len,
    train_tree_from_packed,
)
from speculators.train.trpo.slot import slot_ref_topk_trpo_loss
from speculators.tree.pack import PackMode

# Trainer all-reduces metrics by iterating dict values. Every rank must return
# the same keys in the same order, including empty-anchor / empty-loss batches.
TRPO_DIAG_DEPTHS = 7

TRPO_METRIC_KEYS: tuple[str, ...] = (
    "trpo_anchors",
    "trpo_nodes",
    "trpo_gold_nodes",
    "trpo_mean_reward_gold",
    "trpo_pg",
    "trpo_ce",
    "trpo_cov",
    "trpo_rank",
    "trpo_gold_in_topk",
    "trpo_gold_prefix_packed",
    "trpo_loss",
    "trpo_local",
    "trpo_path",
    "trpo_dspark",
    "trpo_gold_path_in_k",
    "trpo_gold_rank",
    "trpo_rank_gt_k",
    "trpo_rank_gt_20",
    "trpo_miss_frac",
    "trpo_miss_depth",
    "trpo_miss_rank",
    "trpo_miss_local",
    "trpo_miss_frontier",
    "trpo_miss_pack",
    "trpo_miss_parent",
    "trpo_gold_agree",
    *[f"trpo_d{d}_in_k" for d in range(TRPO_DIAG_DEPTHS)],
    *[f"trpo_d{d}_miss" for d in range(TRPO_DIAG_DEPTHS)],
)


def finalize_trpo_metrics(metrics: dict[str, float] | None = None) -> dict[str, float]:
    """Pad/reorder metrics so DDP always reduces a fixed schema."""
    src = metrics or {}
    return {key: float(src.get(key, 0.0)) for key in TRPO_METRIC_KEYS}


def _sample_from_anchor(draft: Any) -> bool:
    return bool(getattr(getattr(draft, "config", None), "sample_from_anchor", False))


def _first_draft_slot(draft: Any) -> int:
    return 0 if _sample_from_anchor(draft) else 1


def _proposal_tokens(draft: Any) -> int:
    block = int(draft.block_size)
    return block if _sample_from_anchor(draft) else max(1, block - 1)


def _gold_tokens_for_anchor(
    input_ids: torch.Tensor,
    *,
    anchor: int,
    proposal_tokens: int,
    sample_from_anchor: bool,
) -> list[int]:
    """Dataset continuation tokens (not origtree gold). Used as agree baseline."""
    # sample_from_anchor=True: slot k predicts token at anchor+k+1
    # sample_from_anchor=False: slot k (k>=1) predicts token at anchor+k
    start = int(anchor) + (1 if sample_from_anchor else 1)
    # For False, first draft slot is 1 predicting anchor+1 — same start.
    seq = input_ids.view(-1)
    out: list[int] = []
    for i in range(int(proposal_tokens)):
        pos = start + i
        if pos >= int(seq.numel()):
            break
        out.append(int(seq[pos].item()))
    return out


def _gold_tokens_from_target_logits(
    block_target_logits: torch.Tensor,
    *,
    first_draft_slot: int,
    proposal_tokens: int,
    draft: Any | None = None,
    data_tokens: list[int] | None = None,
    slot_mask: torch.Tensor | None = None,
    truncate_at_data_disagree: bool = True,
) -> tuple[list[int], float]:
    """Origtree / CE gold: ``argmax(target logits)`` at each draft slot.

    Captured ``targets`` are teacher-forced on the *data* prefix. Depth 0 is
    always the origtree first accept. Later slots match origtree only while
    greedy equals the dataset token (same prefix). After the first disagree,
    later logits are for the wrong prefix, so the spine keeps that greedy
    token (the real next accept) and stops.

    Returns ``(gold_token_ids in verifier vocab, agree_frac vs data_tokens)``.
    """
    n_slots = min(
        int(proposal_tokens),
        max(0, int(block_target_logits.shape[0]) - int(first_draft_slot)),
    )
    greedy: list[int] = []
    for i in range(n_slots):
        slot = int(first_draft_slot) + i
        if slot_mask is not None and float(slot_mask[slot].item()) == 0.0:
            break
        draft_id = int(block_target_logits[slot].argmax().item())
        if draft is not None:
            mapped = _draft_ids_to_target(
                draft,
                torch.tensor(
                    [draft_id],
                    device=block_target_logits.device,
                    dtype=torch.long,
                ),
            )
            tok = int(mapped.reshape(-1)[0].item())
        else:
            tok = draft_id
        greedy.append(tok)

    n_cmp = min(len(greedy), len(data_tokens or ()))
    n_agree = (
        sum(int(greedy[i] == int(data_tokens[i])) for i in range(n_cmp))
        if data_tokens is not None
        else 0
    )
    agree = float(n_agree) / float(n_cmp) if n_cmp else 0.0

    gold = greedy
    if truncate_at_data_disagree and data_tokens is not None:
        gold = []
        for i, tok in enumerate(greedy):
            gold.append(tok)
            if i < len(data_tokens) and tok != int(data_tokens[i]):
                break
    return gold, agree


def compute_trpo_batch_loss(
    draft: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    max_anchors: int = 64,
    max_trpo_anchors: int = 8,
    tree_top_k: int = 4,
    tree_max_nodes: int = 32,
    tree_pack_mode: PackMode = "leaf-up",
    lambda_ce: float = 1.0,
    lambda_pg: float = 0.1,
    lambda_cov: float = 0.1,
    lambda_rank: float = 0.0,
    cov_margin: float = 1.0,
    cov_hinge_cap: float = 4.0,
    cov_top_j: int | None = None,
    reward_gamma: float = 4.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Backbone once, then live coverage + packed-only TRPO over anchors."""
    del kwargs
    hidden, base_logits, targets, aligned_loss_mask, anchored_block_indices = (
        draft._backbone_forward(  # noqa: SLF001
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
        )
    )

    block = int(draft.block_size)
    num_blocks = int(base_logits.shape[1] // block)
    base_blocks = base_logits.view(num_blocks, block, -1)
    hidden_blocks = hidden.view(num_blocks, block, -1)
    target_blocks = targets.view(num_blocks, block, -1)
    mask_blocks = aligned_loss_mask.view(num_blocks, block)

    # Recover anchor positions from block indices (slot 0 of each block).
    anchor_positions = anchored_block_indices.view(num_blocks, block)[:, 0]
    valid = mask_blocks.any(dim=-1)

    valid_idx = torch.nonzero(valid, as_tuple=False).view(-1)
    if valid_idx.numel() == 0:
        zero = base_logits.sum() * 0.0
        return zero, finalize_trpo_metrics()

    k = min(int(max_trpo_anchors), int(valid_idx.numel()))
    # Deterministic subset: first k valid (already sorted by select_anchors).
    chosen = valid_idx[:k]

    first_slot = _first_draft_slot(draft)
    prop_len = _proposal_tokens(draft)
    sfa = _sample_from_anchor(draft)

    losses: list[torch.Tensor] = []
    metrics_acc = finalize_trpo_metrics({"trpo_anchors": float(k)})
    gold_reward_sum = 0.0
    gold_reward_count = 0

    for bi in chosen.tolist():
        anchor = int(anchor_positions[bi].item())
        data_gold = _gold_tokens_for_anchor(
            input_ids,
            anchor=anchor,
            proposal_tokens=prop_len,
            sample_from_anchor=sfa,
        )
        gold, _agree = _gold_tokens_from_target_logits(
            target_blocks[bi],
            first_draft_slot=first_slot,
            proposal_tokens=prop_len,
            draft=draft,
            data_tokens=data_gold,
            slot_mask=mask_blocks[bi],
        )
        if len(gold) < 1:
            continue

        expanded = expand_and_pack_tree(
            draft,
            anchor_token_id=int(input_ids[0, anchor].item()),
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            first_draft_slot=first_slot,
            max_proposal_tokens=min(prop_len, len(gold)),
            top_k=tree_top_k,
            max_nodes=tree_max_nodes,
            pack_mode=tree_pack_mode,
        )
        packed = expanded.packed
        prefix_len = packed_gold_prefix_len(packed, gold)
        tree = train_tree_from_packed(packed, top_k=tree_top_k)
        rewards = compute_node_rewards(tree, gold_token_ids=gold)
        advantages = compute_depth_advantages(tree, rewards)

        active: list[int] = []
        seen: set[int] = set()
        for idxs in tree.depth_topk.values():
            for i in idxs:
                if i not in seen:
                    active.append(i)
                    seen.add(i)
        for i, r in enumerate(rewards):
            if r > 0.0:
                gold_reward_sum += float(r)
                gold_reward_count += 1

        ce, _rank, enter_m = gold_enter_loss(
            draft,
            gold_token_ids=gold,
            anchor_token_id=int(input_ids[0, anchor].item()),
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            first_draft_slot=first_slot,
            top_k=tree_top_k,
        )
        cov, _cov_m = live_coverage_loss(
            draft,
            frontier_parents=expanded.frontier_parents,
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            block_target_logits=target_blocks[bi],
            first_draft_slot=first_slot,
            top_k=tree_top_k,
            top_j=cov_top_j if cov_top_j is not None else tree_top_k,
            margin=cov_margin,
            hinge_cap=cov_hinge_cap,
            decay_gamma=reward_gamma,
        )

        if active:
            adv_t = torch.tensor(
                [advantages[i] for i in active],
                dtype=torch.float32,
                device=base_logits.device,
            )
            logps = replay_node_logprobs(
                draft,
                tree_tokens=tree.tokens,
                tree_parents=tree.parents,
                tree_depths=tree.depths,
                active_indices=active,
                anchor_token_id=int(input_ids[0, anchor].item()),
                block_base_logits=base_blocks[bi],
                block_hidden=hidden_blocks[bi],
                first_draft_slot=first_slot,
            )
        else:
            adv_t = ce.new_zeros(0)
            logps = ce.new_zeros(0)

        loss_i, m_i = trpo_loss_from_groups(
            advantages=adv_t,
            log_probs=logps if logps.numel() else ce,
            gold_nll=ce,
            coverage_loss=cov,
            lambda_ce=lambda_ce,
            lambda_pg=lambda_pg,
            lambda_cov=lambda_cov,
            lambda_rank=lambda_rank,
        )
        losses.append(loss_i)
        metrics_acc["trpo_nodes"] += float(len(active))
        metrics_acc["trpo_gold_nodes"] += float(prefix_len)
        metrics_acc["trpo_gold_in_topk"] += float(enter_m.get("gold_in_topk", 0.0))
        metrics_acc["trpo_gold_prefix_packed"] += float(prefix_len)
        for key in ("trpo_pg", "trpo_ce", "trpo_cov", "trpo_rank"):
            metrics_acc[key] = metrics_acc.get(key, 0.0) + m_i.get(key, 0.0)

    if not losses:
        zero = base_logits.sum() * 0.0
        return zero, finalize_trpo_metrics(metrics_acc)

    loss = torch.stack(losses).mean()
    n = float(len(losses))
    metrics_acc["trpo_loss"] = float(loss.detach().item())
    for key in (
        "trpo_pg",
        "trpo_ce",
        "trpo_cov",
        "trpo_rank",
        "trpo_nodes",
        "trpo_gold_nodes",
        "trpo_gold_in_topk",
        "trpo_gold_prefix_packed",
    ):
        metrics_acc[key] = metrics_acc.get(key, 0.0) / n
    if gold_reward_count:
        metrics_acc["trpo_mean_reward_gold"] = gold_reward_sum / gold_reward_count
    # Keep a tiny graph attachment so unused backbone params stay connected
    # when all advantages are zero (still fine to step).
    loss = loss + 0.0 * base_logits.float().sum() * 0.0
    return loss, finalize_trpo_metrics(metrics_acc)


def compute_slot_ref_batch_loss(
    draft: Any,
    *,
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    verifier_last_hidden_states: torch.Tensor,
    document_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    max_anchors: int = 256,
    max_trpo_anchors: int = 256,
    tree_top_k: int = 4,
    reward_gamma: float = 4.0,
    kl_coef: float = 0.1,
    **kwargs: Any,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Backbone once for policy + frozen ref; slot top-k RL, no tree expand."""
    del kwargs
    ref = getattr(draft, "_trpo_ref_model", None)
    if ref is None:
        raise RuntimeError(
            "slot-ref mode requires draft._trpo_ref_model (frozen reference draft)"
        )

    # select_anchors is stochastic; replay the same RNG for policy and ref so
    # both backbones see identical anchored blocks. Avoid torch.random.fork_rng
    # here: on Ascend it tries CUDA RNG and crashes when CUDA is unavailable.
    device = hidden_states.device
    anchor_seed = int(input_ids.detach().sum().item()) % (2**31 - 1)

    def _backbone_with_seed(model: Any):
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

    hidden, base_logits, targets, aligned_loss_mask, anchored_block_indices = (
        _backbone_with_seed(draft)
    )
    with torch.no_grad():
        ref_hidden, ref_logits, _rt, _rm, ref_block_indices = _backbone_with_seed(ref)

    block = int(draft.block_size)
    num_blocks = int(base_logits.shape[1] // block)
    base_blocks = base_logits.view(num_blocks, block, -1)
    hidden_blocks = hidden.view(num_blocks, block, -1)
    target_blocks = targets.view(num_blocks, block, -1)
    ref_base_blocks = ref_logits.view(num_blocks, block, -1)
    ref_hidden_blocks = ref_hidden.view(num_blocks, block, -1)
    mask_blocks = aligned_loss_mask.view(num_blocks, block)
    anchor_positions = anchored_block_indices.view(num_blocks, block)[:, 0]
    if not torch.equal(anchored_block_indices, ref_block_indices):
        # Extremely unlikely with shared seed; keep training alive.
        zero = base_logits.sum() * 0.0
        return zero, finalize_trpo_metrics({"trpo_anchors": 0.0})

    valid = mask_blocks.any(dim=-1)
    valid_idx = torch.nonzero(valid, as_tuple=False).view(-1)
    if valid_idx.numel() == 0:
        zero = base_logits.sum() * 0.0
        return zero, finalize_trpo_metrics()

    k = min(int(max_trpo_anchors), int(valid_idx.numel()))
    chosen = valid_idx[:k]
    first_slot = _first_draft_slot(draft)
    prop_len = _proposal_tokens(draft)
    sfa = _sample_from_anchor(draft)

    losses: list[torch.Tensor] = []
    metrics_acc = finalize_trpo_metrics({"trpo_anchors": float(k)})
    gold_reward_sum = 0.0
    gold_reward_count = 0

    for bi in chosen.tolist():
        anchor = int(anchor_positions[bi].item())
        data_gold = _gold_tokens_for_anchor(
            input_ids,
            anchor=anchor,
            proposal_tokens=prop_len,
            sample_from_anchor=sfa,
        )
        gold, _agree = _gold_tokens_from_target_logits(
            target_blocks[bi],
            first_draft_slot=first_slot,
            proposal_tokens=prop_len,
            draft=draft,
            data_tokens=data_gold,
            slot_mask=mask_blocks[bi],
        )
        if len(gold) < 1:
            continue

        loss_i, m_i = slot_ref_topk_trpo_loss(
            draft,
            ref,
            gold_token_ids=gold,
            anchor_token_id=int(input_ids[0, anchor].item()),
            block_base_logits=base_blocks[bi],
            block_hidden=hidden_blocks[bi],
            ref_block_base_logits=ref_base_blocks[bi],
            ref_block_hidden=ref_hidden_blocks[bi],
            first_draft_slot=first_slot,
            top_k=tree_top_k,
            reward_gamma=reward_gamma,
            kl_coef=kl_coef,
        )
        losses.append(loss_i)
        metrics_acc["trpo_nodes"] += float(m_i.get("n_slots", 0.0))
        metrics_acc["trpo_gold_nodes"] += float(m_i.get("gold_prefix", 0.0))
        metrics_acc["trpo_gold_in_topk"] += float(m_i.get("gold_in_topk", 0.0))
        metrics_acc["trpo_gold_prefix_packed"] += float(m_i.get("gold_prefix", 0.0))
        metrics_acc["trpo_ce"] += float(m_i.get("ce", 0.0))
        metrics_acc["trpo_rank"] += float(m_i.get("contrast", 0.0))
        metrics_acc["trpo_cov"] += float(m_i.get("kl", 0.0))  # reuse key for KL
        metrics_acc["trpo_pg"] += 0.0
        gold_reward_sum += float(m_i.get("mean_reward_gold", 0.0))
        gold_reward_count += 1

    if not losses:
        zero = base_logits.sum() * 0.0
        return zero, finalize_trpo_metrics(metrics_acc)

    loss = torch.stack(losses).mean()
    n = float(len(losses))
    metrics_acc["trpo_loss"] = float(loss.detach().item())
    for key in (
        "trpo_pg",
        "trpo_ce",
        "trpo_cov",
        "trpo_rank",
        "trpo_nodes",
        "trpo_gold_nodes",
        "trpo_gold_in_topk",
        "trpo_gold_prefix_packed",
    ):
        metrics_acc[key] = metrics_acc.get(key, 0.0) / n
    if gold_reward_count:
        metrics_acc["trpo_mean_reward_gold"] = gold_reward_sum / gold_reward_count
    loss = loss + 0.0 * base_logits.float().sum() * 0.0
    return loss, finalize_trpo_metrics(metrics_acc)
