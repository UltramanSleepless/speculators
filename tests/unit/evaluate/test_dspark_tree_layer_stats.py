import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def _load_stats_module():
    path = (
        Path(__file__).parents[3]
        / "scripts"
        / "evaluate"
        / "dspark_tree_layer_stats.py"
    )
    spec = importlib.util.spec_from_file_location("dspark_tree_layer_stats", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.base.torch = torch
    return module


def test_layer_stats_match_origtree_pack_and_report_local_q():
    module = _load_stats_module()
    draft = SimpleNamespace(markov_head=None, use_draft_vocab=False, d2t=None)
    logits = torch.tensor(
        [
            [
                [0.0, 4.0, 3.0, 1.0],
                [0.0, 3.0, 4.0, 1.0],
                [0.0, 4.0, 3.0, 1.0],
            ]
        ]
    )
    stats_out = {}
    proposal = module.base.build_dspark_tree_proposal(
        draft,
        anchor_token_ids=torch.tensor([9]),
        hidden_states=torch.zeros(1, 3, 2),
        base_logits=logits,
        first_draft_slot=0,
        max_proposal_tokens=3,
        top_k=2,
        max_nodes=5,
        stats_out=stats_out,
    )
    snap = module.snapshot_from_tree_stats(stats_out)
    assert proposal.draft_token_count == 5
    assert snap["num_packed"] == 5
    # origtree pool: k + (D-1)k^2 = 2 + 2*4 = 10
    assert snap["pool_count"] == [2, 4, 4]
    assert sum(snap["packed_count"]) == 5
    # Shallow-first global top-5 by S fills depth 0 completely.
    assert snap["packed_count"][0] == 2
    depth0_q = snap["per_depth"][0]["local_q"]
    logp = torch.log_softmax(logits[0, 0].float(), dim=-1)
    expected_max = float(torch.exp(logp.max()))
    assert abs(float(depth0_q.max()) - expected_max) < 1e-5
    collector = module.LayerStatsCollector()
    collector.add(stats_out)
    summary = collector.summarize()
    assert summary["num_trees"] == 1
    assert summary["layers"][0]["packed_nodes_mean"] == 2
    assert summary["layers"][0]["local_q_all_nodes"]["max"] > 0.5


def test_summarize_empty_array():
    module = _load_stats_module()
    empty = module._summarize(np.array([], dtype=np.float64))
    assert empty["n"] == 0
    assert empty["mean"] is None
