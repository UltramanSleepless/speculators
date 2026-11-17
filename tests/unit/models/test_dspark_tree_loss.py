"""Numerical, topology, and gradient tests for DSpark tree training."""

import math
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Qwen3Config

from speculators import SpeculatorsConfig, VerifierConfig
from speculators.models.dspark.config import DSparkSpeculatorConfig
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.dspark.model_definitions import MarkovHead
from speculators.models.dspark.tree_loss import (
    DSparkTreeLossInputs,
    _pack_tree_and_walk_argmax,
    build_tree_loss_inputs,
    compute_tree_loss_terms,
    normalize_tree_loss,
)
from speculators.proposals import GreedyTokenProposalConfig


def _manual_tree() -> DSparkTreeLossInputs:
    return DSparkTreeLossInputs(
        node_logprobs=[
            torch.tensor([[math.log(0.5), math.log(0.25)]]),
            torch.tensor([[math.log(0.8)]]),
        ],
        node_masses=[torch.tensor([[0.4, 0.3]]), torch.tensor([[0.2]])],
        node_valids=[
            torch.ones(1, 2, dtype=torch.bool),
            torch.ones(1, 1, dtype=torch.bool),
        ],
        rank_hinges=[torch.tensor([[2.0, 4.0]]), torch.tensor([[1.0]])],
        rank_weights=[torch.tensor([[0.5, 0.5]]), torch.tensor([[0.25]])],
        depth_valids=[torch.ones(1, dtype=torch.bool) for _ in range(2)],
        node_packed_masks=[
            torch.tensor([[True, False]]),
            torch.tensor([[True]]),
        ],
        argmax_survived=[torch.ones(1, dtype=torch.bool) for _ in range(2)],
    )


def _build(
    head_type: str,
    *,
    grad_checkpoint: bool = False,
):
    torch.manual_seed(7)
    head = MarkovHead(
        verifier_vocab_size=8,
        draft_vocab_size=5,
        markov_rank=3,
        hidden_size=4,
        head_type=head_type,
    )
    base = torch.randn(1, 3, 5, requires_grad=True)
    hidden = torch.randn(1, 3, 4, requires_grad=True)
    target = torch.randn(1, 3, 5)
    tree = build_tree_loss_inputs(
        markov_head=head,
        base_logits=base,
        hidden_states=hidden,
        aligned_target_logits=target,
        anchor_token_ids=torch.tensor([2]),
        eval_mask=torch.ones(1, 3, dtype=torch.bool),
        anchor_valid=torch.ones(1, dtype=torch.bool),
        top_k=2,
        top_j=2,
        num_anchors_sub=1,
        max_nodes=3,
        grad_checkpoint=grad_checkpoint,
    )
    assert tree is not None
    return head, base, hidden, tree


def _combined_tree_loss(tree: DSparkTreeLossInputs) -> torch.Tensor:
    terms = compute_tree_loss_terms(tree_inputs=tree, loss_decay_gamma=4.0)
    nll = normalize_tree_loss(terms["tree_nll_loss_sum"], terms["tree_nll_loss_total"])
    rank = normalize_tree_loss(
        terms["tree_rank_loss_sum"], terms["tree_rank_loss_total"]
    )
    return nll + 0.3 * rank


def test_tree_losses_match_hand_computation():
    terms = compute_tree_loss_terms(tree_inputs=_manual_tree(), loss_decay_gamma=2.0)
    expected_nll_num = -0.4 * math.log(0.5) - 0.2 * math.log(0.8)
    decay = math.exp(-0.5)
    # rank_hinges already contain p_T weighting; rank_weights only normalize.
    expected_rank_num = 6.0 + decay
    expected_rank_den = 1.0 + 0.25 * decay

    assert terms["tree_nll_loss_sum"].item() == pytest.approx(expected_nll_num)
    assert terms["tree_nll_loss_total"].item() == pytest.approx(0.6)
    assert terms["tree_rank_loss_sum"].item() == pytest.approx(expected_rank_num)
    assert terms["tree_rank_loss_total"].item() == pytest.approx(expected_rank_den)
    assert terms["tree_mass_coverage@0_sum"].item() == pytest.approx(0.4)
    assert terms["tree_mass_coverage@0_total"].item() == 1.0
    assert all(torch.is_tensor(value) for value in terms.values())


def test_packing_masks_survival_but_not_ranking():
    tree = _manual_tree()
    baseline = compute_tree_loss_terms(tree_inputs=tree, loss_decay_gamma=4.0)
    tree.node_packed_masks = [
        torch.zeros(1, 2, dtype=torch.bool),
        torch.zeros(1, 1, dtype=torch.bool),
    ]
    packed_out = compute_tree_loss_terms(tree_inputs=tree, loss_decay_gamma=4.0)

    assert packed_out["tree_nll_loss_sum"].item() == 0.0
    assert packed_out["tree_nll_loss_total"].item() == 0.0
    assert torch.equal(packed_out["tree_rank_loss_sum"], baseline["tree_rank_loss_sum"])
    assert torch.equal(
        packed_out["tree_rank_loss_total"], baseline["tree_rank_loss_total"]
    )
    zero = normalize_tree_loss(
        packed_out["tree_nll_loss_sum"], packed_out["tree_nll_loss_total"]
    )
    assert zero.item() == 0.0


def test_builder_replays_target_path_mass_and_argmax_walk():
    base = torch.tensor([[[2.0, 1.0, 0.0], [0.0, 2.0, 1.0]]])
    target_probs = torch.tensor([[[0.2, 0.5, 0.3], [0.6, 0.3, 0.1]]])
    tree = build_tree_loss_inputs(
        markov_head=None,
        base_logits=base,
        hidden_states=torch.zeros(1, 2, 3),
        aligned_target_logits=target_probs.log(),
        anchor_token_ids=torch.tensor([4]),
        eval_mask=torch.ones(1, 2, dtype=torch.bool),
        anchor_valid=torch.ones(1, dtype=torch.bool),
        top_k=2,
        top_j=2,
        num_anchors_sub=1,
        max_nodes=0,
        grad_checkpoint=False,
    )
    assert tree is not None
    assert torch.allclose(tree.node_masses[0], torch.tensor([[0.2, 0.5]]))
    assert torch.allclose(tree.node_masses[1], torch.tensor([[0.06, 0.02, 0.15, 0.05]]))
    assert tree.argmax_survived[0].item()
    assert not tree.argmax_survived[1].item()
    assert tree.node_packed_masks == [None, None]
    assert all(not mass.requires_grad for mass in tree.node_masses)


@pytest.mark.parametrize("head_type", ["vanilla", "gated", "rnn"])
def test_tree_loss_backpropagates_to_base_and_markov_head(head_type):
    head, base, hidden, tree = _build(head_type)
    _combined_tree_loss(tree).backward()

    assert base.grad is not None
    assert torch.isfinite(base.grad).all()
    assert base.grad.abs().sum() > 0
    for parameter in head.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    if head_type in ("gated", "rnn"):
        assert hidden.grad is not None
        assert torch.isfinite(hidden.grad).all()
    assert all(log_probs.requires_grad for log_probs in tree.node_logprobs)
    assert all(not mass.requires_grad for mass in tree.node_masses)


def test_global_packing_is_prefix_closed_and_shallow_first_on_ties():
    inputs = DSparkTreeLossInputs()
    tokens = [
        torch.tensor([[10, 11]]),
        torch.tensor([[20, 21, 22, 23]]),
        torch.tensor([[30, 31, 32, 33]]),
    ]
    scores = [torch.zeros(1, 2), torch.zeros(1, 4), torch.zeros(1, 4)]
    depths = [
        torch.zeros(1, 2, dtype=torch.long),
        torch.ones(1, 4, dtype=torch.long),
        torch.full((1, 4), 2, dtype=torch.long),
    ]
    parents = [
        torch.tensor([[-1, -1]]),
        torch.tensor([[0, 0, 1, 1]]),
        torch.tensor([[2, 2, 3, 3]]),
    ]
    _pack_tree_and_walk_argmax(
        inputs=inputs,
        pool_tokens=tokens,
        pool_scores=scores,
        pool_depths=depths,
        pool_parents=parents,
        target_argmax=[torch.zeros(1, dtype=torch.long) for _ in range(3)],
        max_nodes=7,
    )

    assert inputs.node_packed_masks[0].tolist() == [[True, True]]
    assert inputs.node_packed_masks[1].tolist() == [[True, True, True, True]]
    assert inputs.node_packed_masks[2].tolist() == [[True, False, False, False]]
    flat_packed = torch.cat(inputs.node_packed_masks, dim=-1)[0]
    flat_parents = torch.cat(parents, dim=-1)[0]
    for node_idx in torch.nonzero(flat_packed, as_tuple=False).flatten():
        parent_idx = flat_parents[node_idx]
        if parent_idx >= 0:
            assert flat_packed[parent_idx]


def test_draft_ids_are_mapped_before_markov_embedding():
    head = MarkovHead(
        verifier_vocab_size=20,
        draft_vocab_size=5,
        markov_rank=2,
        hidden_size=3,
    )
    with torch.no_grad():
        head.markov_w2.weight.zero_()
    embedding_inputs = []
    head.markov_w1.register_forward_hook(
        lambda _module, args, _output: embedding_inputs.append(args[0].detach().clone())
    )
    base = torch.zeros(1, 2, 5)
    base[..., 0] = 1.0
    tree = build_tree_loss_inputs(
        markov_head=head,
        base_logits=base,
        hidden_states=torch.zeros(1, 2, 3),
        aligned_target_logits=torch.zeros(1, 2, 5),
        anchor_token_ids=torch.tensor([7]),
        eval_mask=torch.ones(1, 2, dtype=torch.bool),
        anchor_valid=torch.ones(1, dtype=torch.bool),
        d2t=torch.tensor([10, 11, 12, 13, 14]),
        top_k=1,
        num_anchors_sub=1,
        max_nodes=0,
        grad_checkpoint=False,
    )
    assert tree is not None
    assert len(embedding_inputs) == 2
    assert embedding_inputs[0].item() == 7
    assert embedding_inputs[1].item() == 10


def test_reserved_slot_replays_rnn_and_mask_prefix_starts_after_it():
    torch.manual_seed(11)
    head = MarkovHead(
        verifier_vocab_size=12,
        draft_vocab_size=4,
        markov_rank=3,
        hidden_size=2,
        head_type="rnn",
    )
    hidden = torch.randn(1, 3, 2)
    anchor = torch.tensor([5])
    with torch.no_grad():
        _, expected_state = head.step_bias(
            prev_token_ids=anchor.view(1, 1),
            hidden_states=hidden[:, 0].unsqueeze(1),
        )
    joint_inputs = []
    head.joint_proj.register_forward_hook(
        lambda _module, args, _output: joint_inputs.append(args[0].detach().clone())
    )
    tree = build_tree_loss_inputs(
        markov_head=head,
        base_logits=torch.zeros(1, 3, 4),
        hidden_states=hidden,
        aligned_target_logits=torch.zeros(1, 3, 4),
        anchor_token_ids=anchor,
        eval_mask=torch.tensor([[False, True, False]]),
        anchor_valid=torch.ones(1, dtype=torch.bool),
        sample_from_anchor=False,
        top_k=1,
        num_anchors_sub=1,
        max_nodes=0,
        grad_checkpoint=False,
    )
    assert tree is not None
    assert len(tree.node_logprobs) == 2
    assert tree.depth_valids[0].item()
    assert not tree.depth_valids[1].item()
    expected_emb = head.markov_w1(anchor).view(1, 1, -1)
    expected_input = torch.cat(
        [expected_state, expected_emb, hidden[:, 1].unsqueeze(1)], dim=-1
    )
    assert torch.allclose(joint_inputs[1], expected_input)


def test_empty_anchors_and_zero_denominator_are_safe():
    base = torch.randn(2, 2, 4, requires_grad=True)
    tree = build_tree_loss_inputs(
        markov_head=None,
        base_logits=base,
        hidden_states=torch.zeros(2, 2, 3),
        aligned_target_logits=torch.randn(2, 2, 4),
        anchor_token_ids=torch.tensor([1, 2]),
        eval_mask=torch.ones(2, 2, dtype=torch.bool),
        anchor_valid=torch.zeros(2, dtype=torch.bool),
        top_k=2,
        num_anchors_sub=2,
        grad_checkpoint=False,
    )
    assert tree is not None
    terms = compute_tree_loss_terms(tree_inputs=tree, loss_decay_gamma=4.0)
    loss = _combined_tree_loss(tree)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(base.grad, torch.zeros_like(base))
    for name in ("tree_nll_loss", "tree_rank_loss"):
        assert terms[f"{name}_total"].item() == 0.0
        assert torch.is_tensor(terms[f"{name}_sum"])

    assert (
        build_tree_loss_inputs(
            markov_head=None,
            base_logits=base.detach(),
            hidden_states=torch.zeros(2, 2, 3),
            aligned_target_logits=torch.randn(2, 2, 4),
            anchor_token_ids=torch.tensor([1, 2]),
            eval_mask=torch.ones(2, 2, dtype=torch.bool),
            anchor_valid=torch.ones(2, dtype=torch.bool),
            num_anchors_sub=0,
        )
        is None
    )


def test_gradient_checkpoint_exactly_matches_with_shared_inputs():
    head, base, hidden, eager_tree = _build("gated", grad_checkpoint=False)
    target = torch.randn(1, 3, 5)

    def run(enabled):
        torch.manual_seed(123)
        tree = build_tree_loss_inputs(
            markov_head=head,
            base_logits=base,
            hidden_states=hidden,
            aligned_target_logits=target,
            anchor_token_ids=torch.tensor([2]),
            eval_mask=torch.ones(1, 3, dtype=torch.bool),
            anchor_valid=torch.ones(1, dtype=torch.bool),
            top_k=2,
            top_j=2,
            num_anchors_sub=1,
            max_nodes=3,
            grad_checkpoint=enabled,
        )
        assert tree is not None
        loss = _combined_tree_loss(tree)
        grads = torch.autograd.grad(loss, (base, hidden, *head.parameters()))
        return tree, loss, grads

    eager_tree, eager_loss, eager_grads = run(False)
    checkpoint_tree, checkpoint_loss, checkpoint_grads = run(True)
    assert torch.allclose(eager_loss, checkpoint_loss, atol=1e-6, rtol=1e-6)
    for eager, actual in zip(
        eager_tree.node_logprobs, checkpoint_tree.node_logprobs, strict=True
    ):
        assert torch.allclose(eager, actual, atol=1e-6, rtol=1e-6)
    for eager, actual in zip(eager_grads, checkpoint_grads, strict=True):
        assert torch.allclose(eager, actual, atol=1e-5, rtol=1e-5)


def test_distributed_denominator_scaling(monkeypatch):
    numerator = torch.tensor(6.0, requires_grad=True)
    denominator = torch.tensor(3.0)
    monkeypatch.setattr("torch.distributed.is_available", lambda: True)
    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.get_world_size", lambda: 2)

    def sum_two(tensor, op):
        tensor.mul_(2.0)

    monkeypatch.setattr("torch.distributed.all_reduce", sum_two)
    loss = normalize_tree_loss(numerator, denominator)
    assert loss.item() == 2.0
    assert denominator.item() == 3.0


def test_forward_integrates_tree_loss_and_eval_skips_replay(monkeypatch):
    model = DSparkDraftModel.__new__(DSparkDraftModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        sample_from_anchor=True,
        confidence_head_with_markov=False,
        tree_loss_top_k=2,
        tree_loss_num_anchors=1,
        tree_loss_max_nodes=3,
        tree_rank_margin=1.0,
        tree_rank_hinge_cap=4.0,
        tree_rank_top_j=0,
        tree_loss_grad_checkpoint=False,
    )
    model.block_size = 2
    model.markov_head = MarkovHead(
        verifier_vocab_size=16,
        draft_vocab_size=5,
        markov_rank=3,
        hidden_size=4,
        head_type="gated",
    )
    model.confidence_head = None
    model.use_draft_vocab = False
    model.d2t = None

    hidden = torch.randn(1, 4, 4)
    base = torch.randn(1, 4, 5)
    target = torch.randn(1, 4, 5)
    mask = torch.ones(1, 4)
    indices = torch.arange(4)
    anchor_valid = torch.ones(2, dtype=torch.bool)

    def backbone(_self, *_args, **_kwargs):
        return hidden, base, target, mask, indices, anchor_valid

    model._backbone_forward = MethodType(backbone, model)
    model.train()
    _, loss, metrics = model(
        hidden_states=torch.randn(1, 4, 4),
        input_ids=torch.tensor([[2, 3, 4, 5]]),
        loss_mask=mask,
        verifier_last_hidden_states=torch.randn(1, 4, 4),
        document_ids=torch.zeros(1, 4, dtype=torch.long),
        max_anchors=2,
        tree_survival_alpha=0.2,
        tree_rank_alpha=0.1,
    )
    assert "tree_mass_coverage@0_sum" in metrics
    assert metrics["tree_nll_loss_total"] > 0
    assert all(torch.is_tensor(value) for value in metrics.values())
    loss.backward()

    def fail_if_replayed(**_kwargs):
        raise AssertionError("tree replay must not run in eval or when disabled")

    monkeypatch.setattr(
        "speculators.models.dspark.core.build_tree_loss_inputs", fail_if_replayed
    )
    model.eval()
    with torch.no_grad():
        _, _, eval_metrics = model(
            hidden_states=torch.randn(1, 4, 4),
            input_ids=torch.tensor([[2, 3, 4, 5]]),
            loss_mask=mask,
            verifier_last_hidden_states=torch.randn(1, 4, 4),
            document_ids=torch.zeros(1, 4, dtype=torch.long),
            max_anchors=2,
            tree_survival_alpha=1.0,
        )
    assert eval_metrics["tree_nll_loss_total"] == 0
    assert "tree_mass_coverage@0_sum" not in eval_metrics

    model.train()
    _, _, disabled_metrics = model(
        hidden_states=torch.randn(1, 4, 4),
        input_ids=torch.tensor([[2, 3, 4, 5]]),
        loss_mask=mask,
        verifier_last_hidden_states=torch.randn(1, 4, 4),
        document_ids=torch.zeros(1, 4, dtype=torch.long),
        max_anchors=2,
    )
    assert disabled_metrics["tree_rank_loss_total"] == 0


def test_tree_config_defaults_preserve_legacy_behavior():
    config = DSparkSpeculatorConfig(draft_vocab_size=8, block_size=2)
    assert config.tree_loss_num_anchors == 0
    assert config.tree_loss_top_k == 4
    assert config.tree_loss_max_nodes == 32
    assert config.tree_rank_top_j == 0
    assert config.tree_loss_grad_checkpoint


def test_training_args_and_checkpoint_roundtrip_preserve_tree_settings(tmp_path):
    transformer_config = Qwen3Config(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        layer_types=["full_attention"],
    )
    base_kwargs = {
        "transformer_layer_config": transformer_config,
        "aux_hidden_state_layer_ids": [0],
        "draft_vocab_size": 5,
        "block_size": 2,
        "sample_from_anchor": True,
        "speculators_config": SpeculatorsConfig(
            algorithm="dspark",
            proposal_methods=[GreedyTokenProposalConfig(speculative_tokens=1)],
            default_proposal_method="greedy",
            verifier=VerifierConfig(name_or_path=None, architectures=[]),
        ),
    }
    with (
        patch.object(
            DSparkDraftModel,
            "_build_base_config_kwargs",
            return_value=base_kwargs,
        ),
        patch.object(DSparkDraftModel, "load_verifier_weights"),
    ):
        model = DSparkDraftModel.from_training_args(
            verifier_config=transformer_config,
            tree_loss_top_k=3,
            tree_loss_num_anchors=12,
            tree_loss_max_nodes=24,
            tree_rank_margin=0.75,
            tree_rank_hinge_cap=2.0,
            tree_rank_top_j=2,
            tree_loss_grad_checkpoint=False,
        )
    assert model.config.tree_loss_top_k == 3
    assert model.config.tree_loss_num_anchors == 12
    assert model.config.tree_loss_max_nodes == 24
    assert model.config.tree_rank_margin == 0.75
    assert model.config.tree_rank_hinge_cap == 2.0
    assert model.config.tree_rank_top_j == 2
    assert not model.config.tree_loss_grad_checkpoint

    model.config.save_pretrained(tmp_path)
    restored = DSparkSpeculatorConfig.from_pretrained(tmp_path)
    assert restored.tree_loss_top_k == 3
    assert restored.tree_loss_num_anchors == 12
    assert restored.tree_loss_max_nodes == 24
    assert restored.tree_rank_margin == 0.75
    assert restored.tree_rank_hinge_cap == 2.0
    assert restored.tree_rank_top_j == 2
    assert not restored.tree_loss_grad_checkpoint
