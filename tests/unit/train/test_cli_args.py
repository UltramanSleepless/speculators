"""Tests for CLI arguments."""

from types import SimpleNamespace

import pytest

from scripts.train import _apply_dspark_tree_config_overrides, parse_args
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dspark.core import DSparkDraftModel
from speculators.models.eagle3.core import Eagle3DraftModel
from speculators.models.metrics import ce_loss, kl_div_loss, tv_loss_fused_or_eager
from speculators.models.peagle.core import PEagleDraftModel


def _parse(monkeypatch, extra: list[str]):
    monkeypatch.setattr(
        "sys.argv", ["train.py", "--verifier-name-or-path", "dummy"] + extra
    )
    return parse_args()


def test_vllm_endpoint_default(monkeypatch):
    args = _parse(monkeypatch, [])
    assert args.vllm_endpoint == ["http://localhost:8000/v1"]


def test_vllm_endpoint_accepts_one_or_multiple_values(monkeypatch):
    args = _parse(
        monkeypatch,
        [
            "--vllm-endpoint",
            "http://host-a:8000/v1",
            "http://host-b:8000/v1",
        ],
    )
    assert args.vllm_endpoint == [
        "http://host-a:8000/v1",
        "http://host-b:8000/v1",
    ]


def test_vllm_endpoint_option_can_be_repeated(monkeypatch):
    args = _parse(
        monkeypatch,
        [
            "--vllm-endpoint",
            "http://host-a:8000/v1",
            "--vllm-endpoint",
            "http://host-b:8000/v1",
        ],
    )
    assert args.vllm_endpoint == [
        "http://host-a:8000/v1",
        "http://host-b:8000/v1",
    ]


# ---------------------------------------------------------------------------
# Ensure CLI args flow correctly through vars(args) into get_trainer_kwargs
# ---------------------------------------------------------------------------


def test_dflash_default_uses_kl(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = DFlashDraftModel.get_trainer_kwargs(**vars(args))
    assert "kl_div" in train_kw["loss_config"]
    assert train_kw["loss_config"]["kl_div"][0] is kl_div_loss
    assert "kl_div" in val_kw["loss_config"]
    assert train_kw["gamma"] == 4.0
    assert val_kw["gamma"] == 4.0


def test_dflash_explicit_ce(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", "ce"])
    train_kw, val_kw = DFlashDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is ce_loss
    assert "ce" in val_kw["loss_config"]
    assert train_kw["gamma"] == 4.0
    assert val_kw["gamma"] == 4.0


def test_dflash_explicit_decay_gamma(monkeypatch):
    args = _parse(monkeypatch, ["--dflash-decay-gamma", "7.0"])
    train_kw, val_kw = DFlashDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["gamma"] == 7.0
    assert val_kw["gamma"] == 7.0


def test_dflash_decay_gamma_falls_back_when_omitted():
    train_kw, val_kw = DFlashDraftModel.get_trainer_kwargs(loss_fn="kl_div")
    assert train_kw["gamma"] == 4.0
    assert val_kw["gamma"] == 4.0


def test_dflash_compound_loss(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", '{"ce": 0.1, "tv": 0.9}'])
    train_kw, val_kw = DFlashDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert "tv" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][1] == 0.1
    assert train_kw["loss_config"]["tv"][1] == 0.9
    assert "ce" in val_kw["loss_config"]
    assert "tv" in val_kw["loss_config"]


def test_eagle3_default_uses_kl(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = Eagle3DraftModel.get_trainer_kwargs(**vars(args))
    assert "kl_div" in train_kw["loss_config"]
    assert train_kw["loss_config"]["kl_div"][0] is kl_div_loss
    assert "kl_div" in val_kw["loss_config"]


def test_eagle3_explicit_ce(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", "ce"])
    train_kw, val_kw = Eagle3DraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is ce_loss
    assert "ce" in val_kw["loss_config"]


def test_peagle_default_uses_kl(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = PEagleDraftModel.get_trainer_kwargs(**vars(args))
    assert "kl_div" in train_kw["loss_config"]
    assert train_kw["loss_config"]["kl_div"][0] is kl_div_loss
    assert "kl_div" in val_kw["loss_config"]


def test_peagle_explicit_ce(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", "ce"])
    train_kw, val_kw = PEagleDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is ce_loss
    assert "ce" in val_kw["loss_config"]


def test_dspark_default_uses_kl(monkeypatch):
    args = _parse(monkeypatch, [])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "kl_div" in train_kw["loss_config"]
    assert train_kw["loss_config"]["kl_div"][0] is kl_div_loss
    assert "kl_div" in val_kw["loss_config"]
    assert train_kw["confidence_head_alpha"] == 1.0
    assert val_kw["confidence_head_alpha"] == 1.0


def test_dspark_compound_loss(monkeypatch):
    args = _parse(monkeypatch, ["--loss-fn", '{"ce": 0.1, "tv": 0.9}'])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "ce" in train_kw["loss_config"]
    assert train_kw["loss_config"]["ce"][0] is ce_loss
    assert train_kw["loss_config"]["ce"][1] == 0.1
    assert "tv" in train_kw["loss_config"]
    assert train_kw["loss_config"]["tv"][0] is tv_loss_fused_or_eager
    assert train_kw["loss_config"]["tv"][1] == 0.9
    assert "ce" in val_kw["loss_config"]
    assert "tv" in val_kw["loss_config"]


def test_dspark_confidence_head_alpha(monkeypatch):
    args = _parse(monkeypatch, ["--confidence-head-alpha", "0.5"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["confidence_head_alpha"] == 0.5
    assert val_kw["confidence_head_alpha"] == 0.5


def test_dspark_tree_loss_defaults_disabled(monkeypatch):
    args = _parse(monkeypatch, ["--speculator-type", "dspark"])
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert train_kw["tree_survival_alpha"] == 0.0
    assert train_kw["tree_rank_alpha"] == 0.0
    assert val_kw["tree_survival_alpha"] == 0.0
    assert val_kw["tree_rank_alpha"] == 0.0
    assert args._dspark_tree_config_overrides == set()
    assert "tree_loss_top_k" not in train_kw


def test_dspark_tree_loss_cli_flow(monkeypatch):
    args = _parse(
        monkeypatch,
        [
            "--speculator-type",
            "dspark",
            "--tree-survival-alpha",
            "0.25",
            "--tree-rank-alpha",
            "0.5",
            "--tree-loss-num-anchors",
            "16",
            "--tree-loss-top-k",
            "3",
            "--tree-loss-max-nodes",
            "24",
            "--tree-rank-margin",
            "0.75",
            "--tree-rank-hinge-cap",
            "2.0",
            "--tree-rank-top-j",
            "2",
            "--no-tree-loss-grad-checkpoint",
        ],
    )
    train_kw, val_kw = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    for call_kwargs in (train_kw, val_kw):
        assert call_kwargs["tree_survival_alpha"] == 0.25
        assert call_kwargs["tree_rank_alpha"] == 0.5
        assert call_kwargs["tree_loss_num_anchors"] == 16
        assert call_kwargs["tree_loss_top_k"] == 3
        assert call_kwargs["tree_loss_max_nodes"] == 24
        assert call_kwargs["tree_rank_margin"] == 0.75
        assert call_kwargs["tree_rank_hinge_cap"] == 2.0
        assert call_kwargs["tree_rank_top_j"] == 2
        assert call_kwargs["tree_loss_grad_checkpoint"] is False


def test_dspark_tree_loss_requires_anchor_subsampling(monkeypatch):
    with pytest.raises(SystemExit):
        _parse(
            monkeypatch,
            ["--speculator-type", "dspark", "--tree-survival-alpha", "0.1"],
        )


def test_dspark_pretrained_can_use_saved_anchor_count(monkeypatch):
    args = _parse(
        monkeypatch,
        [
            "--speculator-type",
            "dspark",
            "--from-pretrained",
            "dummy-checkpoint",
            "--tree-survival-alpha",
            "0.1",
        ],
    )
    train_kw, _ = DSparkDraftModel.get_trainer_kwargs(**vars(args))
    assert "tree_loss_num_anchors" not in train_kw


def test_dspark_checkpoint_only_receives_explicit_tree_overrides():
    config = SimpleNamespace(tree_loss_top_k=4, tree_loss_num_anchors=12)
    args = SimpleNamespace(
        speculator_type="dspark",
        tree_loss_top_k=7,
        _dspark_tree_config_overrides={"tree_loss_top_k"},
    )
    _apply_dspark_tree_config_overrides(config, args)
    assert config.tree_loss_top_k == 7
    assert config.tree_loss_num_anchors == 12


# ---------------------------------------------------------------------------
# Per-speculator-type defaults for draft_arch, norm_before_fc, norm_output
# ---------------------------------------------------------------------------


def test_eagle3_defaults_to_llama_arch(monkeypatch):
    args = _parse(monkeypatch, [])
    assert args.draft_arch == "llama"


def test_eagle3_defaults_norm_before_fc_true(monkeypatch):
    args = _parse(monkeypatch, [])
    assert args.norm_before_fc is True


def test_eagle3_defaults_norm_output_true(monkeypatch):
    args = _parse(monkeypatch, [])
    assert args.norm_output is True


def test_dflash_defaults_to_qwen3_arch(monkeypatch):
    args = _parse(monkeypatch, ["--speculator-type", "dflash"])
    assert args.draft_arch == "qwen3"


def test_dflash_defaults_norm_before_fc_false(monkeypatch):
    args = _parse(monkeypatch, ["--speculator-type", "dflash"])
    assert args.norm_before_fc is False


def test_dflash_defaults_norm_output_false(monkeypatch):
    args = _parse(monkeypatch, ["--speculator-type", "dflash"])
    assert args.norm_output is False


def test_no_norm_before_fc_flag(monkeypatch):
    args = _parse(monkeypatch, ["--no-norm-before-fc"])
    assert args.norm_before_fc is False


def test_no_norm_output_flag(monkeypatch):
    args = _parse(monkeypatch, ["--no-norm-output"])
    assert args.norm_output is False
