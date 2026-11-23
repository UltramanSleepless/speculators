#!/usr/bin/env python3
"""Offline DSpark evaluation with DeepTree (leaf-up) packing.

This is a separate entry point. It does not change
``scripts/evaluate/dspark_offline_eval.py`` or its defaults.

Expansion (backbone + Markov top-k) is reused from the original evaluator.
Only the pool-to-packed step uses ``speculators.tree.pack`` with ``leaf-up``.

Defaults (overridable on the CLI):
  --tree-top-k 4
  --tree-max-nodes 16
  --temperature 0
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path

_THIS = Path(__file__).resolve()
_BASE_PATH = _THIS.with_name("dspark_offline_eval.py")


def _load_base():
    spec = importlib.util.spec_from_file_location("dspark_offline_eval", _BASE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


base = _load_base()
logger = logging.getLogger("dspark_deeptree_eval")


def build_dspark_tree_proposal(
    draft,
    *,
    anchor_token_ids,
    hidden_states,
    base_logits,
    first_draft_slot: int,
    max_proposal_tokens: int,
    top_k: int,
    max_nodes: int,
):
    """Same expansion as the original evaluator; DeepTree leaf-up packing."""
    from speculators.tree.pack import pack_tree_nodes  # noqa: PLC0415

    torch = base.torch
    if torch is None:
        raise RuntimeError("torch is not initialized; call through base.run()")
    if int(top_k) < 2:
        raise ValueError("Tree proposals require --tree-top-k >= 2")
    if int(max_nodes) < 1:
        raise ValueError("--tree-max-nodes must be >= 1")
    if int(max_proposal_tokens) < 1:
        raise ValueError("Tree proposals require at least one draft depth")
    if base_logits is None:
        raise RuntimeError("Tree proposals require DSpark base logits")

    device = hidden_states.device
    first = int(first_draft_slot)
    stop = first + int(max_proposal_tokens)
    depth_logits = base_logits[0, first:stop, :]
    depth_hidden = hidden_states[0, first:stop, :]
    if depth_logits.shape[0] != int(max_proposal_tokens):
        raise RuntimeError("DSpark backbone did not return every requested tree depth")

    vocab_size = int(depth_logits.shape[-1])
    k = min(int(top_k), vocab_size)
    use_rnn = getattr(getattr(draft, "markov_head", None), "head_type", None) == "rnn"

    pool_tokens = torch.empty(0, dtype=torch.long, device=device)
    pool_scores = torch.empty(0, dtype=torch.float32, device=device)
    pool_parents = torch.empty(0, dtype=torch.long, device=device)
    pool_depths = torch.empty(0, dtype=torch.long, device=device)

    frontier_tokens = anchor_token_ids.reshape(-1).long()
    frontier_scores = torch.zeros(1, dtype=torch.float32, device=device)
    frontier_pool = torch.full((1,), -1, dtype=torch.long, device=device)
    frontier_states = None

    if use_rnn and first > 0:
        for reserved_slot in range(first):
            _, frontier_states = base._tree_frontier_step_logits(
                draft,
                depth_logits=base_logits[0, reserved_slot, :],
                depth_hidden=hidden_states[0, reserved_slot, :],
                frontier_target_tokens=frontier_tokens,
                frontier_states=frontier_states,
            )

    for depth in range(int(max_proposal_tokens)):
        width = int(frontier_tokens.numel())
        corrected_logits, new_states = base._tree_frontier_step_logits(
            draft,
            depth_logits=depth_logits[depth],
            depth_hidden=depth_hidden[depth],
            frontier_target_tokens=frontier_tokens,
            frontier_states=frontier_states,
        )
        log_probs = torch.log_softmax(corrected_logits.float(), dim=-1)
        top_values, top_draft_ids = log_probs.topk(k, dim=-1)
        top_target_ids = base._draft_ids_to_target_tensor(draft, top_draft_ids)
        candidate_scores = frontier_scores.unsqueeze(1) + top_values
        num_candidates = width * k
        pool_start = int(pool_tokens.numel())

        pool_parents = torch.cat(
            [pool_parents, frontier_pool.repeat_interleave(k)]
        )
        pool_tokens = torch.cat([pool_tokens, top_target_ids.reshape(-1)])
        pool_scores = torch.cat([pool_scores, candidate_scores.reshape(-1)])
        pool_depths = torch.cat(
            [
                pool_depths,
                torch.full((num_candidates,), depth, dtype=torch.long, device=device),
            ]
        )

        keep = min(k, num_candidates)
        selected = candidate_scores.reshape(-1).topk(keep).indices
        frontier_tokens = top_target_ids.reshape(-1)[selected]
        frontier_scores = candidate_scores.reshape(-1)[selected]
        frontier_pool = pool_start + selected
        if use_rnn:
            frontier_states = new_states[selected // k]

    packed = pack_tree_nodes(
        pool_tokens=pool_tokens,
        pool_parents=pool_parents,
        pool_depths=pool_depths,
        pool_scores=pool_scores,
        max_nodes=max_nodes,
        top_k=top_k,
        mode="leaf-up",
    )
    tree = base.DSparkTree(
        tokens=packed.tokens,
        parent_indices=packed.parent_indices,
        depths=packed.depths,
    )
    verify_input_ids = torch.cat(
        [anchor_token_ids.reshape(1, 1).long(), tree.tokens.unsqueeze(0)],
        dim=1,
    )
    return base.DraftProposal(
        draft_token_count=int(packed.tokens.numel()),
        verify_input_ids=verify_input_ids,
        draft_probs=None,
        tree=tree,
    )


_orig_worker_command = base._worker_command


def _worker_command(*args, **kwargs):
    cmd = _orig_worker_command(*args, **kwargs)
    cmd[1] = str(_THIS)
    return cmd


def _ensure_defaults() -> None:
    if "--tree-top-k" not in sys.argv:
        sys.argv.extend(["--tree-top-k", "4"])
    if "--tree-max-nodes" not in sys.argv:
        sys.argv.extend(["--tree-max-nodes", "16"])
    if "--temperature" not in sys.argv:
        sys.argv.extend(["--temperature", "0"])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    _ensure_defaults()
    base.build_dspark_tree_proposal = build_dspark_tree_proposal
    base._worker_command = _worker_command
    logger.info(
        "DeepTree eval | pack=leaf-up | original evaluator=%s",
        _BASE_PATH,
    )
    base.main()


if __name__ == "__main__":
    main()
