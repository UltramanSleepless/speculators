"""Unit tests for DeepTree pack + TRPO reward/advantage."""

from __future__ import annotations

import math

import pytest
import torch

from speculators.train.trpo.advantage import compute_depth_advantages, normalize_group
from speculators.train.trpo.expand import gold_enter_loss, live_coverage_loss
from speculators.train.trpo.loss import trpo_loss_from_groups
from speculators.train.trpo.reward import (
    compute_node_rewards,
    merge_gold_path,
    packed_gold_prefix_len,
    train_tree_from_packed,
)
from speculators.train.trpo.gold_tree import gold_tree_layer_loss
from speculators.train.trpo.slot import (
    deep_slot_reward,
    slot_ref_topk_trpo_loss,
    slot_reward,
    slot_topk_trpo_loss,
)
from speculators.train.trpo.step import (
    TRPO_METRIC_KEYS,
    compute_trpo_batch_loss,
    finalize_trpo_metrics,
)
from speculators.tree.pack import pack_tree_nodes
from speculators.tree.types import PackedTree


def test_normalize_group_zero_variance():
    assert normalize_group([3.0, 3.0, 3.0]) == [0.0, 0.0, 0.0]
    assert normalize_group([1.0]) == [0.0]


def test_deeptree_prefers_deep_paths():
    # pool: shallow high score vs deep path
    # indices: 0(depth0), 1(depth1 child of 0), 2(depth2 child of 1),
    #          3(depth0 high score sibling)
    pool_tokens = torch.tensor([10, 11, 12, 99])
    pool_parents = torch.tensor([-1, 0, 1, -1])
    pool_depths = torch.tensor([0, 1, 2, 0])
    pool_scores = torch.tensor([-0.5, -1.0, -1.5, -0.1])  # 99 is shallow best
    packed = pack_tree_nodes(
        pool_tokens=pool_tokens,
        pool_parents=pool_parents,
        pool_depths=pool_depths,
        pool_scores=pool_scores,
        max_nodes=3,
        top_k=1,
        mode="leaf-up",
    )
    # depth=2 top-1 is node 2 → path 0,1,2 fills budget; shallow 99 dropped
    assert set(packed.tokens.tolist()) == {10, 11, 12}


def test_packed_tree_has_no_injected_gold():
    packed = PackedTree(
        tokens=torch.tensor([1, 9]),
        parent_indices=torch.tensor([0, 1]),
        depths=torch.tensor([0, 1]),
        path_scores=torch.tensor([-0.1, -1.0]),
        pool_indices=torch.tensor([0, 1]),
    )
    gold = [1, 2, 3]
    tree = train_tree_from_packed(packed, top_k=4)
    assert 2 not in tree.tokens and 3 not in tree.tokens
    assert not any(tree.is_gold)
    assert packed_gold_prefix_len(packed, gold) == 1
    rewards = compute_node_rewards(tree, gold_token_ids=gold)
    assert rewards[tree.tokens.index(9)] == 0.0
    assert rewards[tree.tokens.index(1)] == 1.0


def test_gold_enter_loss_in_and_out_of_topk():
    class _EnterDraft:
        use_draft_vocab = False
        markov_head = None

    draft = _EnterDraft()
    hidden = torch.zeros(3, 4)
    logits = torch.zeros(3, 8, requires_grad=True)
    with torch.no_grad():
        logits[:, 2] = 8.0
    ce, rank, metrics = gold_enter_loss(
        draft,
        gold_token_ids=[2, 2, 2],
        anchor_token_id=0,
        block_base_logits=logits,
        block_hidden=hidden,
        first_draft_slot=0,
        top_k=4,
    )
    assert metrics["gold_in_topk"] == 1.0
    assert float(ce.detach()) < 0.05
    assert ce.requires_grad
    assert rank.requires_grad

    logits2 = torch.zeros(3, 8, requires_grad=True)
    with torch.no_grad():
        logits2[:, :4] = torch.tensor([4.0, 3.0, 2.0, 1.0])
        logits2[:, 7] = -5.0
    ce_miss, rank_miss, metrics_miss = gold_enter_loss(
        draft,
        gold_token_ids=[7, 7, 7],
        anchor_token_id=0,
        block_base_logits=logits2,
        block_hidden=hidden,
        first_draft_slot=0,
        top_k=4,
    )
    assert metrics_miss["gold_in_topk"] == 0.0
    assert float(ce_miss.detach()) > 1.0
    assert float(rank_miss.detach()) > float(rank.detach())


def test_slot_reward_matches_dspark_exp_decay():
    assert slot_reward(0, 4.0) == pytest.approx(1.0)
    assert slot_reward(1, 4.0) == pytest.approx(math.exp(-0.25))
    assert slot_reward(6, 4.0) == pytest.approx(math.exp(-1.5))


def test_deep_slot_reward_is_reverse_of_decay():
    assert deep_slot_reward(6, 4.0, 6) == pytest.approx(1.0)
    assert deep_slot_reward(0, 4.0, 6) == pytest.approx(math.exp(-1.5))
    assert deep_slot_reward(4, 4.0, 6) == pytest.approx(math.exp(-0.5))
    assert deep_slot_reward(6, 4.0, 6) == pytest.approx(slot_reward(0, 4.0))
    assert deep_slot_reward(0, 4.0, 6) == pytest.approx(slot_reward(6, 4.0))


def test_slot_topk_trpo_gold_in_and_out_of_topk():
    class _Draft:
        use_draft_vocab = False
        markov_head = None

    draft = _Draft()
    hidden = torch.zeros(3, 4)
    logits = torch.zeros(3, 8, requires_grad=True)
    with torch.no_grad():
        logits[:, 2] = 8.0
    loss, metrics = slot_topk_trpo_loss(
        draft,
        gold_token_ids=[2, 2, 2],
        anchor_token_id=0,
        block_base_logits=logits,
        block_hidden=hidden,
        first_draft_slot=0,
        top_k=4,
        reward_gamma=4.0,
    )
    assert metrics["gold_in_topk"] == 1.0
    assert metrics["gold_prefix"] == 3.0
    assert metrics["n_neg"] == 3.0
    assert loss.requires_grad

    logits_miss = torch.zeros(3, 8, requires_grad=True)
    with torch.no_grad():
        logits_miss[:, :4] = torch.tensor([4.0, 3.0, 2.0, 1.0])
        logits_miss[:, 7] = -5.0
    loss_miss, metrics_miss = slot_topk_trpo_loss(
        draft,
        gold_token_ids=[7, 7, 7],
        anchor_token_id=0,
        block_base_logits=logits_miss,
        block_hidden=hidden,
        first_draft_slot=0,
        top_k=4,
        reward_gamma=4.0,
    )
    assert metrics_miss["gold_in_topk"] == 0.0
    assert metrics_miss["gold_prefix"] == 0.0
    assert metrics_miss["n_neg"] == 4.0
    assert float(metrics_miss["ce"]) > 1.0
    assert loss_miss.requires_grad


def test_slot_topk_balances_negatives_and_adds_ce():
    class _Draft:
        use_draft_vocab = False
        markov_head = None

    draft = _Draft()
    hidden = torch.zeros(1, 2)
    logits = torch.zeros(1, 5, requires_grad=True)
    with torch.no_grad():
        logits[0, 0] = 2.0
        logits[0, 1] = 1.5
        logits[0, 2] = 1.0
        logits[0, 3] = 0.5
        logits[0, 4] = 0.0
    kwargs = dict(
        gold_token_ids=[0],
        anchor_token_id=1,
        block_base_logits=logits,
        block_hidden=hidden,
        first_draft_slot=0,
        top_k=4,
        reward_gamma=4.0,
    )
    logp = torch.log_softmax(logits[0].float(), dim=-1)
    contrast = -(logp[0] - logp[1:4].mean())
    ce = -logp[0]
    loss0, metrics = slot_topk_trpo_loss(draft, lambda_ce=0.0, **kwargs)
    assert metrics["n_neg"] == 3.0
    assert metrics["gold_in_topk"] == 1.0
    assert float(loss0.detach()) == pytest.approx(float(contrast.detach()), abs=1e-5)
    loss1, _ = slot_topk_trpo_loss(draft, lambda_ce=0.1, **kwargs)
    assert float(loss1.detach()) == pytest.approx(
        float((contrast + 0.1 * ce).detach()), abs=1e-5
    )
    assert loss1.requires_grad


def test_gold_tree_layer_a_and_b():
    log_pi = torch.zeros(5, requires_grad=True)
    with torch.no_grad():
        log_pi.zero_()
        log_pi[0] = 2.0
        log_pi[1] = 1.0
        log_pi[2] = 0.5
    log_pi = torch.log_softmax(log_pi, dim=-1)
    log_ref = torch.log_softmax(torch.zeros(5), dim=-1)
    loss_a, case_a = gold_tree_layer_loss(
        log_pi=log_pi,
        log_ref=log_ref,
        gold_draft_id=0,
        tree_draft_ids=[0, 1, 2],
        reward=1.0,
    )
    assert case_a == "A"
    rho = torch.exp(log_pi - log_ref)
    expected_a = -rho[0] + (rho[1] + rho[2]) / 2
    assert float(loss_a.detach()) == pytest.approx(float(expected_a.detach()), abs=1e-5)
    assert loss_a.requires_grad

    loss_b, case_b = gold_tree_layer_loss(
        log_pi=log_pi,
        log_ref=log_ref,
        gold_draft_id=4,
        tree_draft_ids=[0, 1, 2],
        reward=1.0,
    )
    assert case_b == "B"
    expected_b = -rho[4] + rho[0] + (rho[1] + rho[2]) / 2
    assert float(loss_b.detach()) == pytest.approx(float(expected_b.detach()), abs=1e-5)

    loss_clip, case_clip = gold_tree_layer_loss(
        log_pi=log_pi,
        log_ref=log_ref,
        gold_draft_id=0,
        tree_draft_ids=[0, 1, 2],
        reward=1.0,
        clip_eps=0.5,
    )
    assert case_clip == "A"
    rho_clip = torch.clamp(rho, 0.5, 1.5)
    expected_clip = -rho_clip[0] + (rho_clip[1] + rho_clip[2]) / 2
    assert float(loss_clip.detach()) == pytest.approx(
        float(expected_clip.detach()), abs=1e-5
    )
    assert float(loss_clip.detach()) != pytest.approx(float(expected_a.detach()), abs=1e-5)


def test_slot_ref_uses_log_ratio_and_kl():
    class _Draft:
        use_draft_vocab = False
        markov_head = None

    draft = _Draft()
    ref = _Draft()
    hidden = torch.zeros(1, 2)
    logits = torch.zeros(1, 5, requires_grad=True)
    ref_logits = torch.zeros(1, 5)
    with torch.no_grad():
        logits[0] = torch.tensor([2.0, 1.5, 1.0, 0.5, 0.0])
        ref_logits[0] = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])
    loss, metrics = slot_ref_topk_trpo_loss(
        draft,
        ref,
        gold_token_ids=[0],
        anchor_token_id=1,
        block_base_logits=logits,
        block_hidden=hidden,
        ref_block_base_logits=ref_logits,
        ref_block_hidden=hidden,
        first_draft_slot=0,
        top_k=4,
        reward_gamma=4.0,
        kl_coef=0.1,
    )
    assert metrics["gold_in_topk"] == 1.0
    assert metrics["n_neg"] == 3.0
    assert metrics["kl"] > 0.0
    assert loss.requires_grad
    loss.backward()
    assert logits.grad is not None


def test_trpo_loss_ce_cov_and_pg():
    adv = torch.tensor([1.0, -1.0])
    logp = torch.tensor([-0.2, -2.0], requires_grad=True)
    ce = torch.tensor(1.5, requires_grad=True)
    cov = torch.tensor(0.8, requires_grad=True)
    loss, metrics = trpo_loss_from_groups(
        advantages=adv,
        log_probs=logp,
        gold_nll=ce,
        coverage_loss=cov,
        lambda_ce=1.0,
        lambda_pg=0.1,
        lambda_cov=0.1,
        lambda_rank=0.0,
    )
    pg = metrics["trpo_pg"]
    assert abs(metrics["trpo_loss"] - (1.5 + 0.1 * 0.8 + 0.1 * pg)) < 1e-5
    assert metrics["trpo_cov"] == pytest.approx(0.8)
    assert loss.requires_grad


def test_live_coverage_hinge_on_live_parents():
    class _Draft:
        use_draft_vocab = False
        markov_head = None

    draft = _Draft()
    hidden = torch.zeros(2, 6)
    logits = torch.zeros(2, 6, requires_grad=True)
    targets = torch.zeros(2, 6)
    with torch.no_grad():
        logits[0, :4] = torch.tensor([5.0, 4.0, 3.0, 2.0])
        logits[0, 5] = -8.0
        targets[0, 5] = 10.0
    cov_miss, metrics = live_coverage_loss(
        draft,
        frontier_parents=[[0]],
        block_base_logits=logits,
        block_hidden=hidden,
        block_target_logits=targets,
        first_draft_slot=0,
        top_k=4,
        top_j=4,
        margin=1.0,
        hinge_cap=4.0,
        decay_gamma=4.0,
    )
    assert metrics["coverage_parents"] == 1.0
    assert float(cov_miss.detach()) > 0.5
    assert cov_miss.requires_grad

    logits_hit = logits.detach().clone().requires_grad_(True)
    with torch.no_grad():
        logits_hit[0, 5] = 8.0
    cov_hit, _ = live_coverage_loss(
        draft,
        frontier_parents=[[0]],
        block_base_logits=logits_hit,
        block_hidden=hidden,
        block_target_logits=targets,
        first_draft_slot=0,
        top_k=4,
        top_j=4,
        margin=1.0,
        hinge_cap=4.0,
        decay_gamma=4.0,
    )
    assert float(cov_hit.detach()) < float(cov_miss.detach())


def test_gold_merge_and_rewards():
    packed = PackedTree(
        tokens=torch.tensor([1, 9]),  # wrong branch at depth1
        parent_indices=torch.tensor([0, 1]),  # 0=anchor, 1=first node
        depths=torch.tensor([0, 1]),
        path_scores=torch.tensor([-0.1, -1.0]),
        pool_indices=torch.tensor([0, 1]),
    )
    gold = [1, 2, 3]
    tree = merge_gold_path(packed, gold_token_ids=gold, top_k=4)
    # depth0 token 1 exists; gold extends 2,3
    assert 2 in tree.tokens and 3 in tree.tokens
    rewards = compute_node_rewards(tree, gold_token_ids=gold)
    advantages = compute_depth_advantages(tree, rewards)
    # wrong node 9 should have R=0; gold nodes positive R
    wrong = tree.tokens.index(9)
    assert rewards[wrong] == 0.0
    gold_idx = [i for i, g in enumerate(tree.is_gold) if g]
    assert gold_idx
    assert all(rewards[i] > 0 for i in gold_idx)
    assert len(advantages) == len(tree.tokens)


def test_finalize_trpo_metrics_frozen_schema():
    empty = finalize_trpo_metrics()
    partial = finalize_trpo_metrics({"trpo_loss": 1.5, "trpo_anchors": 4.0})
    assert tuple(empty) == TRPO_METRIC_KEYS
    assert tuple(partial) == TRPO_METRIC_KEYS
    assert empty == dict.fromkeys(TRPO_METRIC_KEYS, 0.0)
    assert partial["trpo_loss"] == 1.5
    assert partial["trpo_pg"] == 0.0
    assert "trpo_rank" in empty
    assert "trpo_cov" in empty
    assert "trpo_gold_in_topk" in empty
    assert "trpo_gold_prefix_packed" in empty


class _DummyDraft:
    block_size = 4
    use_draft_vocab = False
    markov_head = None
    config = type("Cfg", (), {"sample_from_anchor": False})()

    def __init__(self, aligned_loss_mask: torch.Tensor, seq_len: int = 8):
        self._mask = aligned_loss_mask
        self._seq_len = seq_len

    def _backbone_forward(self, *_args, **_kwargs):
        block = self.block_size
        num_blocks = 2
        tokens = num_blocks * block
        hidden = torch.zeros(1, tokens, 3)
        logits = torch.zeros(1, tokens, 5, requires_grad=True)
        targets = torch.zeros(1, tokens, 5)
        indices = torch.arange(tokens)
        return hidden, logits, targets, self._mask, indices


def _trpo_inputs(seq_len: int, loss_mask: torch.Tensor):
    return {
        "hidden_states": torch.zeros(1, seq_len, 3),
        "input_ids": torch.arange(seq_len).unsqueeze(0),
        "loss_mask": loss_mask,
        "verifier_last_hidden_states": torch.zeros(1, seq_len, 3),
        "document_ids": torch.zeros(1, seq_len, dtype=torch.long),
    }


def test_trpo_empty_valid_idx_uses_full_metric_schema():
    mask = torch.zeros(1, 8)
    draft = _DummyDraft(mask)
    _loss, metrics = compute_trpo_batch_loss(draft, **_trpo_inputs(8, mask))
    assert tuple(metrics) == TRPO_METRIC_KEYS
    assert metrics["trpo_anchors"] == 0.0
    assert metrics["trpo_loss"] == 0.0


def test_trpo_empty_losses_uses_full_metric_schema():
    # Slot 1 of block 0 is valid so anchors exist, but input_ids is too short
    # for a gold continuation → no trees / empty losses path.
    mask = torch.zeros(1, 8)
    mask[0, 1] = 1
    draft = _DummyDraft(mask)
    inputs = _trpo_inputs(1, torch.ones(1, 1))
    _loss, metrics = compute_trpo_batch_loss(draft, **inputs)
    assert tuple(metrics) == TRPO_METRIC_KEYS
    assert metrics["trpo_anchors"] > 0.0
    assert metrics["trpo_loss"] == 0.0
    assert metrics["trpo_pg"] == 0.0
    assert metrics["trpo_ce"] == 0.0
    assert metrics["trpo_cov"] == 0.0
    assert metrics["trpo_rank"] == 0.0
    assert metrics["trpo_gold_in_topk"] == 0.0
    assert metrics["trpo_gold_prefix_packed"] == 0.0


def test_trpo_batch_loss_reports_enter_metrics():
    mask = torch.ones(1, 8)
    draft = _DummyDraft(mask)
    loss, metrics = compute_trpo_batch_loss(
        draft,
        **_trpo_inputs(8, mask),
        tree_top_k=4,
        tree_max_nodes=8,
        lambda_ce=1.0,
        lambda_pg=0.1,
    )
    assert tuple(metrics) == TRPO_METRIC_KEYS
    assert loss.requires_grad
    assert metrics["trpo_anchors"] > 0.0
    assert 0.0 <= metrics["trpo_gold_in_topk"] <= 1.0
    assert metrics["trpo_ce"] > 0.0
    assert metrics["trpo_cov"] >= 0.0
