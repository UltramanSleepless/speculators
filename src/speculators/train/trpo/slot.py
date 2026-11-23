"""Slot-wise top-k TRPO: no tree, teacher-forced gold parents."""

from __future__ import annotations

import math
from typing import Any

import torch

from speculators.train.trpo.expand import _logits_for_prev, _target_to_draft_id


def slot_reward(depth: int, gamma: float) -> float:
    """DSpark ``fixed-exp-decay`` weight: ``exp(-d / gamma)``."""
    return math.exp(-float(depth) / float(gamma))


def deep_slot_reward(depth: int, gamma: float, max_depth: int) -> float:
    """Reverse of ``slot_reward``: deeper gold hits get larger weight.

    ``R_d = exp(-(max_depth - d) / gamma)``. Depth ``max_depth`` is 1.0;
    depth 0 is ``exp(-max_depth / gamma)``. CE still uses ``slot_reward``.
    """
    g = float(gamma) if float(gamma) > 0.0 else 4.0
    last = max(int(max_depth), 0)
    return math.exp(-float(last - int(depth)) / g)


def slot_topk_trpo_loss(
    draft: Any,
    *,
    gold_token_ids: list[int],
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    first_draft_slot: int,
    top_k: int,
    reward_gamma: float = 4.0,
    lambda_ce: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Raise gold, suppress this slot's top-k logits. No tree.

    At depth ``d`` (teacher-forced gold parent):

    - ``R_d = exp(-d / gamma)`` (same schedule as DSpark CE)
    - gold logit gets ``+R_d``
    - other tokens in the slot's top-k get ``-R_d / n_neg`` so total
      negative weight equals the gold weight (not an unweighted sum)
    - if gold is outside top-k the group is 1 positive + k negatives

    ``L = mean_d [ -R_d (logπ(gold) - mean_j logπ(j)) ] + λ_ce * CE``
    """
    zero = block_base_logits.sum() * 0.0
    metrics = {
        "gold_in_topk": 0.0,
        "gold_prefix": 0.0,
        "n_slots": 0.0,
        "n_neg": 0.0,
        "mean_reward_gold": 0.0,
        "ce": 0.0,
        "contrast": 0.0,
    }
    if not gold_token_ids:
        return zero, metrics

    vocab_size = int(block_base_logits.shape[-1])
    k = max(1, min(int(top_k), vocab_size))
    gamma = float(reward_gamma) if float(reward_gamma) > 0.0 else 4.0
    terms: list[torch.Tensor] = []
    nlls: list[torch.Tensor] = []
    hits = 0
    prefix = 0
    prefix_alive = True
    n_neg = 0
    reward_sum = 0.0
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
        prev = int(gold_tok)
        if gold_id is None:
            prefix_alive = False
            continue

        s_gold = log_probs[gold_id]
        top_ids = log_probs.topk(k, dim=-1).indices
        gold_hit = bool((top_ids == int(gold_id)).any().item())
        if gold_hit:
            hits += 1
            if prefix_alive:
                prefix += 1
        else:
            prefix_alive = False

        neg_ids = top_ids[top_ids != int(gold_id)]
        contrast = s_gold
        if neg_ids.numel() > 0:
            contrast = contrast - log_probs[neg_ids].mean()
            n_neg += int(neg_ids.numel())

        reward = slot_reward(depth, gamma)
        reward_sum += reward
        nlls.append(-s_gold)
        terms.append(-reward * contrast)

    if not terms:
        return zero, metrics

    contrast_loss = torch.stack(terms).mean()
    ce = torch.stack(nlls).mean()
    loss = contrast_loss + float(lambda_ce) * ce
    n = float(len(terms))
    metrics["gold_in_topk"] = float(hits) / n
    metrics["gold_prefix"] = float(prefix)
    metrics["n_slots"] = n
    metrics["n_neg"] = float(n_neg) / n
    metrics["mean_reward_gold"] = reward_sum / n
    metrics["ce"] = float(ce.detach().item())
    metrics["contrast"] = float(contrast_loss.detach().item())
    return loss, metrics


def slot_ref_topk_trpo_loss(
    draft: Any,
    ref_draft: Any,
    *,
    gold_token_ids: list[int],
    anchor_token_id: int,
    block_base_logits: torch.Tensor,
    block_hidden: torch.Tensor,
    ref_block_base_logits: torch.Tensor,
    ref_block_hidden: torch.Tensor,
    first_draft_slot: int,
    top_k: int,
    reward_gamma: float = 4.0,
    kl_coef: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Slot top-k RL with a frozen reference draft (no tree).

    At depth ``d`` (teacher-forced gold parent), ``R_d = exp(-d / gamma)``:

    - gold gets ``+R_d``
    - other tokens in the *policy* top-k get ``-R_d / n_neg``
    - scores are log-ratios ``log π - log π_ref`` (reference has no grad)

    ``L = mean_d [ -R_d (ratio(gold) - mean_j ratio(j)) ] + β * mean_d KL(π || π_ref)``
    """
    zero = block_base_logits.sum() * 0.0
    metrics = {
        "gold_in_topk": 0.0,
        "gold_prefix": 0.0,
        "n_slots": 0.0,
        "n_neg": 0.0,
        "mean_reward_gold": 0.0,
        "ce": 0.0,
        "contrast": 0.0,
        "kl": 0.0,
    }
    if not gold_token_ids:
        return zero, metrics

    vocab_size = int(block_base_logits.shape[-1])
    k = max(1, min(int(top_k), vocab_size))
    gamma = float(reward_gamma) if float(reward_gamma) > 0.0 else 4.0
    beta = float(kl_coef)
    terms: list[torch.Tensor] = []
    nlls: list[torch.Tensor] = []
    kls: list[torch.Tensor] = []
    hits = 0
    prefix = 0
    prefix_alive = True
    n_neg = 0
    reward_sum = 0.0
    prev = int(anchor_token_id)
    first = int(first_draft_slot)

    for depth, gold_tok in enumerate(gold_token_ids):
        slot = first + depth
        if slot >= int(block_base_logits.shape[0]):
            break
        if slot >= int(ref_block_base_logits.shape[0]):
            break

        logits = _logits_for_prev(
            draft,
            prev_token_id=prev,
            depth_logits=block_base_logits[slot],
            depth_hidden=block_hidden[slot],
        )
        with torch.no_grad():
            ref_logits = _logits_for_prev(
                ref_draft,
                prev_token_id=prev,
                depth_logits=ref_block_base_logits[slot],
                depth_hidden=ref_block_hidden[slot],
            )
            ref_log_probs = torch.log_softmax(ref_logits.float(), dim=-1)

        log_probs = torch.log_softmax(logits.float(), dim=-1)
        # Detach ref so the ratio never pulls reference parameters.
        log_ratio = log_probs - ref_log_probs.detach()

        gold_id = _target_to_draft_id(draft, gold_tok, vocab_size=vocab_size)
        prev = int(gold_tok)
        if gold_id is None:
            prefix_alive = False
            continue

        s_gold = log_ratio[gold_id]
        top_ids = log_probs.topk(k, dim=-1).indices
        gold_hit = bool((top_ids == int(gold_id)).any().item())
        if gold_hit:
            hits += 1
            if prefix_alive:
                prefix += 1
        else:
            prefix_alive = False

        neg_ids = top_ids[top_ids != int(gold_id)]
        contrast = s_gold
        if neg_ids.numel() > 0:
            contrast = contrast - log_ratio[neg_ids].mean()
            n_neg += int(neg_ids.numel())

        reward = slot_reward(depth, gamma)
        reward_sum += reward
        nlls.append(-log_probs[gold_id])
        terms.append(-reward * contrast)
        # Exact KL(π || π_ref) on this slot's categorical.
        kl = (log_probs.exp() * (log_probs - ref_log_probs.detach())).sum()
        kls.append(kl)

    if not terms:
        return zero, metrics

    contrast_loss = torch.stack(terms).mean()
    ce = torch.stack(nlls).mean()
    kl = torch.stack(kls).mean()
    loss = contrast_loss + beta * kl
    n = float(len(terms))
    metrics["gold_in_topk"] = float(hits) / n
    metrics["gold_prefix"] = float(prefix)
    metrics["n_slots"] = n
    metrics["n_neg"] = float(n_neg) / n
    metrics["mean_reward_gold"] = reward_sum / n
    metrics["ce"] = float(ce.detach().item())
    metrics["contrast"] = float(contrast_loss.detach().item())
    metrics["kl"] = float(kl.detach().item())
    return loss, metrics
