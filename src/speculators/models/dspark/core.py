from typing import ClassVar

import torch
from transformers import PretrainedConfig

from speculators.model import SpeculatorModel
from speculators.models.dflash.core import DFlashDraftModel
from speculators.models.dspark.config import DSparkSpeculatorConfig
from speculators.models.dspark.metrics import compute_metrics
from speculators.models.dspark.model_definitions import ConfidenceHead, MarkovHead
from speculators.models.dspark.tree_loss import build_tree_loss_inputs
from speculators.models.metrics import LossConfig, kl_div_loss, resolve_loss_config
from speculators.models.utils import conditional_torch_compile

_DEFAULT_LOSS_CONFIG: LossConfig = {"kl_div": (kl_div_loss, 1.0)}

__all__ = [
    "DSparkDraftModel",
]


@SpeculatorModel.register("dspark")
class DSparkDraftModel(DFlashDraftModel):
    """DFlash backbone plus a Markov logit-bias head and a confidence head.

    After the base draft logits are produced, the Markov head biases position
    ``k`` using the previous block token and the confidence head predicts each
    position's acceptance probability. Everything else is inherited from DFlash.
    """

    config_class: ClassVar[type[DSparkSpeculatorConfig]] = DSparkSpeculatorConfig  # type: ignore[misc,assignment]

    def __init__(self, config: DSparkSpeculatorConfig) -> None:
        super().__init__(config=config)

        hidden_size = config.transformer_layer_config.hidden_size

        self.markov_head: MarkovHead | None = None
        if config.markov_rank > 0:
            self.markov_head = MarkovHead(
                verifier_vocab_size=self.verifier_vocab_size,
                draft_vocab_size=self.draft_vocab_size,
                markov_rank=config.markov_rank,
                hidden_size=hidden_size,
                head_type=config.markov_head_type,
            )

        self.confidence_head: ConfidenceHead | None = None
        if config.enable_confidence_head:
            if config.confidence_head_with_markov and self.markov_head is None:
                raise ValueError(
                    "confidence_head_with_markov=True requires markov_rank > 0."
                )
            input_dim = hidden_size + (
                config.markov_rank if config.confidence_head_with_markov else 0
            )
            self.confidence_head = ConfidenceHead(input_dim)

    @classmethod
    def from_training_args(
        cls,
        verifier_config: "PretrainedConfig",
        t2d: torch.Tensor | None = None,
        d2t: torch.Tensor | None = None,
        **kwargs,
    ) -> "DSparkDraftModel":
        """Create a DSpark model from training arguments (mirrors DFlash)."""
        enable_confidence_head_arg = kwargs.get("enable_confidence_head")
        confidence_head_with_markov_arg = kwargs.get("confidence_head_with_markov")
        config = DSparkSpeculatorConfig(
            **cls._build_base_config_kwargs("dspark", verifier_config, **kwargs),
            markov_rank=kwargs.get("markov_rank", 256),
            markov_head_type=kwargs.get("markov_head_type", "vanilla"),
            enable_confidence_head=(
                True
                if enable_confidence_head_arg is None
                else enable_confidence_head_arg
            ),
            confidence_head_with_markov=(
                True
                if confidence_head_with_markov_arg is None
                else confidence_head_with_markov_arg
            ),
            tree_loss_top_k=kwargs.get("tree_loss_top_k", 4),
            tree_loss_num_anchors=kwargs.get("tree_loss_num_anchors", 0),
            tree_loss_max_nodes=kwargs.get("tree_loss_max_nodes", 32),
            tree_rank_margin=kwargs.get("tree_rank_margin", 1.0),
            tree_rank_hinge_cap=kwargs.get("tree_rank_hinge_cap", 4.0),
            tree_rank_top_j=kwargs.get("tree_rank_top_j", 0),
            tree_loss_grad_checkpoint=kwargs.get("tree_loss_grad_checkpoint", True),
        )

        model = cls(config=config)
        model.load_vocab_mappings(t2d, d2t)
        model.load_verifier_weights()
        return model

    @staticmethod
    def get_trainer_kwargs(**kwargs) -> tuple[dict, dict]:
        """Resolve loss arguments, preserving checkpoint tree settings by default."""
        loss_config = resolve_loss_config(kwargs["loss_fn"])
        gamma = kwargs.get("dflash_decay_gamma", 4.0)
        max_anchors = kwargs.get("max_anchors", 3072)
        confidence_head_alpha = kwargs.get("confidence_head_alpha", 1.0)
        per_position_loss_weight = kwargs.get(
            "per_position_loss_weight", "fixed-exp-decay"
        )
        dpace_alpha = kwargs.get("dpace_alpha", 0.5)
        shared = {
            "loss_config": loss_config,
            "gamma": gamma,
            "max_anchors": max_anchors,
            "confidence_head_alpha": confidence_head_alpha,
            "per_position_loss_weight": per_position_loss_weight,
            "dpace_alpha": dpace_alpha,
            "tree_survival_alpha": kwargs.get("tree_survival_alpha", 0.0),
            "tree_rank_alpha": kwargs.get("tree_rank_alpha", 0.0),
        }
        # parse_args records explicitly supplied tree settings. New models save
        # all of them in config; pretrained models only receive real CLI
        # overrides instead of being silently reset by argparse defaults.
        explicit = kwargs.get("_dspark_tree_config_overrides", set())
        for name in (
            "tree_loss_top_k",
            "tree_loss_num_anchors",
            "tree_loss_max_nodes",
            "tree_rank_margin",
            "tree_rank_hinge_cap",
            "tree_rank_top_j",
            "tree_loss_grad_checkpoint",
        ):
            if name in explicit:
                shared[name] = kwargs[name]
        return dict(shared), dict(shared)

    @conditional_torch_compile
    def forward(
        self,
        hidden_states: torch.Tensor,  # [1, total_seq_len, num_hidden*hidden_size]
        input_ids: torch.Tensor,  # [1, total_seq_len]
        loss_mask: torch.Tensor,  # [1, total_seq_len]
        verifier_last_hidden_states: torch.Tensor,  # [1, total_seq_len, hidden_size]
        document_ids: torch.Tensor,  # [1, total_seq_len]
        position_ids: torch.Tensor | None = None,  # [1, total_seq_len]
        loss_config: LossConfig | None = None,
        gamma: float = 4.0,
        max_anchors: int = 3072,
        confidence_head_alpha: float = 1.0,
        per_position_loss_weight: str = "fixed-exp-decay",
        dpace_alpha: float = 0.5,
        tree_survival_alpha: float = 0.0,
        tree_rank_alpha: float = 0.0,
        tree_loss_top_k: int | None = None,
        tree_loss_num_anchors: int | None = None,
        tree_loss_max_nodes: int | None = None,
        tree_rank_margin: float | None = None,
        tree_rank_hinge_cap: float | None = None,
        tree_rank_top_j: int | None = None,
        tree_loss_grad_checkpoint: bool | None = None,
        **kwargs,
    ):
        (
            hidden,
            logits,
            targets,
            aligned_loss_mask,
            anchored_block_indices,
            anchor_valid,
        ) = self._backbone_forward(
            hidden_states,
            input_ids,
            loss_mask,
            verifier_last_hidden_states,
            document_ids,
            position_ids,
            max_anchors=max_anchors,
            **kwargs,
        )

        # DSpark: add the Markov logit bias and predict per-position confidence.
        num_blocks = max_anchors
        block = self.block_size
        mask_tokens_size = num_blocks * block
        # Ground-truth block tokens (verifier vocab); position 0 is the anchor.
        block_tokens = input_ids[0, anchored_block_indices].view(num_blocks, block)
        if self.config.sample_from_anchor:
            # With sample_from_anchor=True (DSpark default), slot k predicts
            # token p+k+1 and the inference Markov chain conditions slot k's
            # bias on the token at the previous position p+k.
            prev_token_ids = block_tokens
        else:
            # With sample_from_anchor=False (Dflash default), slot k predicts
            # token p+k, so the previous token within the block is
            # block_tokens[:, k-1] (shifted).
            prev_token_ids = torch.cat(
                [block_tokens[:, :1], block_tokens[:, :-1]], dim=1
            )  # [num_blocks, block]
        hidden_blocks = hidden.view(num_blocks, block, -1)
        base_logits = logits.view(num_blocks, block, -1)

        confidence_logits = None
        prev_emb = None
        if self.markov_head is not None:
            prev_emb = self.markov_head.prev_embeddings(prev_token_ids)
            markov_bias = self.markov_head.block_bias(
                prev_token_ids=prev_token_ids,
                hidden_states=hidden_blocks,
                prev_emb=prev_emb,
            )
            logits = (base_logits + markov_bias).view(1, mask_tokens_size, -1)

        if self.confidence_head is not None:
            # confidence_head_with_markov requires markov_rank > 0 (enforced in
            # __init__), so prev_emb is always set when the flag is on.
            if self.config.confidence_head_with_markov and prev_emb is not None:
                conf_features = torch.cat(
                    [hidden_blocks, prev_emb.to(hidden_blocks.dtype)], dim=-1
                )
            else:
                conf_features = hidden_blocks
            confidence_logits = self.confidence_head(conf_features).reshape(
                1, mask_tokens_size
            )

        tree_inputs = None
        if self.training and (tree_survival_alpha > 0 or tree_rank_alpha > 0):
            top_k = (
                self.config.tree_loss_top_k
                if tree_loss_top_k is None
                else tree_loss_top_k
            )
            num_tree_anchors = (
                self.config.tree_loss_num_anchors
                if tree_loss_num_anchors is None
                else tree_loss_num_anchors
            )
            if num_tree_anchors <= 0:
                raise ValueError(
                    "Tree losses require tree_loss_num_anchors > 0; pass "
                    "--tree-loss-num-anchors or save it in the draft config."
                )
            tree_inputs = build_tree_loss_inputs(
                markov_head=self.markov_head,
                base_logits=base_logits,
                hidden_states=hidden_blocks,
                aligned_target_logits=targets.view(num_blocks, block, -1),
                anchor_token_ids=block_tokens[:, 0],
                eval_mask=aligned_loss_mask.view(num_blocks, block),
                anchor_valid=anchor_valid,
                d2t=self.d2t if self.use_draft_vocab else None,
                sample_from_anchor=self.config.sample_from_anchor,
                top_k=top_k,
                top_j=(
                    self.config.tree_rank_top_j
                    if tree_rank_top_j is None
                    else tree_rank_top_j
                ),
                margin=(
                    self.config.tree_rank_margin
                    if tree_rank_margin is None
                    else tree_rank_margin
                ),
                num_anchors_sub=num_tree_anchors,
                max_nodes=(
                    self.config.tree_loss_max_nodes
                    if tree_loss_max_nodes is None
                    else tree_loss_max_nodes
                ),
                hinge_cap=(
                    self.config.tree_rank_hinge_cap
                    if tree_rank_hinge_cap is None
                    else tree_rank_hinge_cap
                ),
                grad_checkpoint=(
                    self.config.tree_loss_grad_checkpoint
                    if tree_loss_grad_checkpoint is None
                    else tree_loss_grad_checkpoint
                ),
            )

        loss, metrics = compute_metrics(
            logits,
            targets,
            confidence_logits,
            aligned_loss_mask,
            self.block_size,
            loss_config=loss_config or _DEFAULT_LOSS_CONFIG,
            gamma=gamma,
            confidence_head_alpha=confidence_head_alpha,
            per_position_loss_weight=per_position_loss_weight,
            dpace_alpha=dpace_alpha,
            sample_from_anchor=self.config.sample_from_anchor,
            tree_inputs=tree_inputs,
            tree_survival_alpha=(
                tree_survival_alpha if tree_inputs is not None else 0.0
            ),
            tree_rank_alpha=tree_rank_alpha if tree_inputs is not None else 0.0,
        )
        return None, loss, metrics
