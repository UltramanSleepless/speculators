"""Tree-Relative Policy Optimization (OPPG V2) training utilities."""

from speculators.train.trpo.expand import gold_enter_loss, live_coverage_loss
from speculators.train.trpo.loss import trpo_loss_from_groups
from speculators.train.trpo.reward import (
    compute_node_rewards,
    merge_gold_path,
    packed_gold_prefix_len,
    train_tree_from_packed,
)
from speculators.train.trpo.gold_tree import (
    compute_gold_tree_ppo_batch_loss,
    gold_tree_layer_loss,
)
from speculators.train.trpo.slot import slot_ref_topk_trpo_loss, slot_topk_trpo_loss
from speculators.train.trpo.step import (
    TRPO_METRIC_KEYS,
    compute_slot_ref_batch_loss,
    compute_trpo_batch_loss,
    finalize_trpo_metrics,
)

__all__ = [
    "TRPO_METRIC_KEYS",
    "compute_gold_tree_ppo_batch_loss",
    "compute_node_rewards",
    "compute_slot_ref_batch_loss",
    "compute_trpo_batch_loss",
    "finalize_trpo_metrics",
    "gold_enter_loss",
    "gold_tree_layer_loss",
    "live_coverage_loss",
    "merge_gold_path",
    "packed_gold_prefix_len",
    "slot_ref_topk_trpo_loss",
    "slot_topk_trpo_loss",
    "train_tree_from_packed",
    "trpo_loss_from_groups",
]
