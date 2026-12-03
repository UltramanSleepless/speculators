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
from speculators.train.trpo.gold_tree import (
    classify_first_miss,
    gold_logit_rank,
    local_listwise,
    local_listwise_wide,
    path_listwise,
    sample_trpo_anchors,
)
from speculators.train.trpo.slot import (
    deep_slot_reward,
    slot_ref_topk_trpo_loss,
    slot_reward,
    slot_topk_trpo_loss,
)
from speculators.train.trpo.step import (
    TRPO_METRIC_KEYS,
    _gold_tokens_from_target_logits,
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


def test_gold_tree_local_and_path_listwise():
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -3.0], requires_grad=True)
    loss_miss, in_k = local_listwise(logits, gold_id=4, k=3)
    assert not in_k
    z_g = logits[4]
    top = torch.tensor([2.0, 1.0, 0.5])
    expected = torch.log1p(torch.exp(top - z_g).sum())
    assert float(loss_miss.detach()) == pytest.approx(float(expected.detach()), abs=1e-5)
    loss_miss.backward()
    assert logits.grad is not None
    # All three current top-k competitors get positive grad (loss grows with z_j).
    assert float(logits.grad[0]) > 0
    assert float(logits.grad[1]) > 0
    assert float(logits.grad[2]) > 0
    assert float(logits.grad[4]) < 0

    logits_hit = torch.tensor([2.0, 1.0, 0.5, 0.0, -1.0], requires_grad=True)
    loss_hit, in_hit = local_listwise(logits_hit, gold_id=0, k=3)
    assert in_hit
    # Competitors are the other current top-k slots, not gold itself.
    expected_hit = torch.log1p(
        torch.exp(torch.tensor([1.0, 0.5]) - logits_hit[0]).sum()
    )
    assert float(loss_hit.detach()) == pytest.approx(
        float(expected_hit.detach()), abs=1e-5
    )
    loss_hit.backward()
    assert logits_hit.grad is not None
    assert float(logits_hit.grad[0]) < 0
    assert float(logits_hit.grad[1]) > 0
    assert float(logits_hit.grad[2]) > 0
    assert float(logits_hit.grad[3]) == pytest.approx(0.0, abs=1e-6)

    s_gold = torch.tensor(-1.5, requires_grad=True)
    frontier = torch.tensor([-0.2, -0.5, -0.8, -1.2])
    loss_path, in_path = path_listwise(s_gold, frontier)
    # Live frontier is already kept-k; in iff S_g >= min(frontier).
    assert not in_path
    expected_path = torch.log1p(torch.exp(frontier - s_gold).sum())
    assert float(loss_path.detach()) == pytest.approx(
        float(expected_path.detach()), abs=1e-5
    )
    assert loss_path.requires_grad

    s_edge = torch.tensor(-1.0, requires_grad=True)
    loss_edge, in_edge = path_listwise(s_edge, frontier)
    assert in_edge
    assert float(loss_edge.detach()) > 0.0

    s_win = torch.tensor(-0.1, requires_grad=True)
    loss_win, in_win = path_listwise(s_win, frontier)
    assert in_win
    assert float(loss_win.detach()) > 0.0


def test_local_listwise_wide_beats_all_higher_logits():
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -3.0], requires_grad=True)
    loss, in_k, rank = local_listwise_wide(logits, gold_id=4, k=3)
    assert not in_k
    assert rank == 5
    expected = torch.log1p(torch.exp(logits[:4] - logits[4]).sum())
    assert float(loss.detach()) == pytest.approx(float(expected.detach()), abs=1e-5)
    loss.backward()
    assert logits.grad is not None
    assert all(float(logits.grad[i]) > 0 for i in range(4))
    assert float(logits.grad[4]) < 0

    hit = torch.tensor([4.0, 1.0, 0.5, 0.0, -1.0], requires_grad=True)
    loss_hit, in_hit, rank_hit = local_listwise_wide(hit, gold_id=0, k=3)
    assert in_hit
    assert rank_hit == 1
    assert float(loss_hit.detach()) == pytest.approx(0.0, abs=1e-5)


def test_gold_logit_rank_and_first_miss_reason():
    logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -3.0])
    assert gold_logit_rank(logits, 0) == 1
    assert gold_logit_rank(logits, 1) == 2
    assert gold_logit_rank(logits, 4) == 5
    assert classify_first_miss(
        parent_in_frontier=False, in_local=True, in_path=True
    ) == "parent"
    assert classify_first_miss(
        parent_in_frontier=True, in_local=False, in_path=True
    ) == "local"
    assert classify_first_miss(
        parent_in_frontier=True, in_local=True, in_path=False
    ) == "frontier"
    assert classify_first_miss(
        parent_in_frontier=True, in_local=True, in_path=True
    ) == "pack"


def test_sample_trpo_anchors_is_not_a_prefix_slice():
    valid = torch.arange(200)
    torch.manual_seed(0)
    chosen = sample_trpo_anchors(valid, 128)
    assert chosen.numel() == 128
    assert chosen.unique().numel() == 128
    prefix = torch.arange(128)
    assert not torch.equal(chosen.sort().values, prefix)
    full = sample_trpo_anchors(valid[:50], 128)
    assert torch.equal(full, valid[:50])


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
    assert "trpo_gold_rank" in empty
    assert "trpo_miss_local" in empty
    assert "trpo_gold_agree" in empty
    assert "trpo_d0_in_k" in empty
    assert "trpo_d6_miss" in empty


def test_gold_from_target_argmax_truncates_at_data_disagree():
    logits = torch.zeros(4, 5)
    logits[1, 2] = 9.0  # slot 1 → token 2
    logits[2, 4] = 9.0  # slot 2 → token 4 ≠ data
    logits[3, 1] = 9.0  # would be token 1, dropped after disagree
    gold, agree = _gold_tokens_from_target_logits(
        logits,
        first_draft_slot=1,
        proposal_tokens=3,
        data_tokens=[2, 9, 1],
    )
    assert gold == [2, 4]
    assert agree == pytest.approx(2 / 3)


def test_gold_from_target_argmax_keeps_full_spine_when_data_matches():
    logits = torch.zeros(4, 5)
    logits[1, 1] = 5.0
    logits[2, 2] = 5.0
    logits[3, 3] = 5.0
    gold, agree = _gold_tokens_from_target_logits(
        logits,
        first_draft_slot=1,
        proposal_tokens=3,
        data_tokens=[1, 2, 3],
    )
    assert gold == [1, 2, 3]
    assert agree == pytest.approx(1.0)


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
    # Short input_ids: dataset gold is empty, but teacher-argmax gold still
    # exists on the aligned target logits. Schema must stay complete.
    mask = torch.zeros(1, 8)
    mask[0, 1] = 1
    draft = _DummyDraft(mask)
    inputs = _trpo_inputs(1, torch.ones(1, 1))
    _loss, metrics = compute_trpo_batch_loss(draft, **inputs)
    assert tuple(metrics) == TRPO_METRIC_KEYS
    assert metrics["trpo_anchors"] > 0.0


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
