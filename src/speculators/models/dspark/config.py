from typing import Literal

from pydantic import Field

from speculators import SpeculatorModelConfig
from speculators.models.dflash.config import DFlashSpeculatorConfig

__all__ = [
    "DSparkSpeculatorConfig",
]


@SpeculatorModelConfig.register("dspark")
class DSparkSpeculatorConfig(DFlashSpeculatorConfig):
    """DFlash config plus a Markov logit-bias head and a confidence head.

    The Markov head lets each draft position condition on previously sampled
    tokens within the block; the confidence head predicts the per-position
    acceptance probability. All DFlash fields are inherited unchanged.
    """

    speculators_model_type: Literal["dspark"] = "dspark"  # type: ignore[assignment]
    architectures: list[str] = Field(
        default_factory=lambda: ["DSparkSpeculator"],
        description="Model architectures that can load these weights",
    )

    sample_from_anchor: bool = Field(
        default=True,
        description=(
            "Whether to sample from the anchor position. "
            "False: anchor is the bonus token, only mask tokens predict "
            "(block_size-1 speculative tokens). "
            "True: sample from anchor and all mask positions "
            "(block_size speculative tokens). "
            "Default True matches DeepSeek/DeepSpec convention."
        ),
    )

    # Sequential (Markov) head.
    markov_rank: int = Field(
        default=256,
        description=(
            "Low-rank dimension of the Markov logit-bias factorization B = W1 @ W2. "
            "Set to 0 to disable the sequential head (pure DFlash drafting)."
        ),
    )
    markov_head_type: Literal["vanilla", "gated", "rnn"] = Field(
        default="vanilla",
        description=(
            "Sequential head variant: 'vanilla' (first-order Markov bias), 'gated' "
            "(hidden-gated bias), or 'rnn' (recurrent state over the block)."
        ),
    )

    # Confidence head.
    enable_confidence_head: bool = Field(
        default=True,
        description="Whether to attach the per-position acceptance-probability head.",
    )
    confidence_head_with_markov: bool = Field(
        default=True,
        description=(
            "Concatenate the Markov previous-token embedding with the backbone "
            "hidden state as the confidence-head input."
        ),
    )

    # Tree replay settings are model configuration so checkpoints are
    # self-describing. Loss weights remain run-specific training arguments.
    tree_loss_top_k: int = Field(
        default=4,
        ge=1,
        description="Branching factor and frontier-width cap for tree training.",
    )
    tree_loss_num_anchors: int = Field(
        default=0,
        ge=0,
        description="Anchors subsampled per step for tree replay; 0 disables it.",
    )
    tree_loss_max_nodes: int = Field(
        default=32,
        ge=0,
        description="Global packed-tree node budget; 0 disables packing.",
    )
    tree_rank_margin: float = Field(
        default=1.0,
        ge=0.0,
        description="Margin of the target-mass ranking hinge, in logit units.",
    )
    tree_rank_hinge_cap: float = Field(
        default=4.0,
        ge=0.0,
        description="Maximum per-token ranking hinge; 0 disables the cap.",
    )
    tree_rank_top_j: int = Field(
        default=0,
        ge=0,
        description="Target tokens used by ranking; 0 resolves to tree_loss_top_k.",
    )
    tree_loss_grad_checkpoint: bool = Field(
        default=True,
        description="Recompute each tree depth's vocabulary slab during backward.",
    )
