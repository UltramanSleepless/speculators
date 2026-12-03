#!/usr/bin/env python3
"""Per-depth draft-tree probability and pack-budget diagnostics.

Builds the same TreeSpark origtree as ``dspark_offline_eval.py``, then reports
for each depth:

* local parent-conditioned probability q (max / mean / median / percentiles)
* cumulative path score S = sum log q, and path probability exp(S)
* how a global top-N pack budget (default 32) is allocated across depths

Run through the existing offline evaluator so every proposal during decoding
is counted, not only the first tree after the prompt.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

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
logger = logging.getLogger("dspark_tree_layer_stats")


def _to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value, dtype=np.float64)


def _summarize(values: np.ndarray) -> dict[str, float | int | None]:
    if values.size == 0:
        return {
            "n": 0,
            "min": None,
            "p10": None,
            "p25": None,
            "median": None,
            "mean": None,
            "p75": None,
            "p90": None,
            "max": None,
            "std": None,
        }
    return {
        "n": int(values.size),
        "min": float(np.min(values)),
        "p10": float(np.percentile(values, 10)),
        "p25": float(np.percentile(values, 25)),
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p75": float(np.percentile(values, 75)),
        "p90": float(np.percentile(values, 90)),
        "max": float(np.max(values)),
        "std": float(np.std(values)),
    }


def snapshot_from_tree_stats(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert one tree-builder dump into per-depth numpy arrays."""
    depths = _to_numpy(raw["pool_depths"]).astype(np.int64)
    scores = _to_numpy(raw["pool_scores"])
    local_logq = _to_numpy(raw["pool_local_logq"])
    packed_index = _to_numpy(raw["packed_index"]).astype(np.int64)
    num_packed = int(raw["num_packed"])
    max_depth = int(depths.max()) + 1 if depths.size else 0

    packed_mask = np.zeros(depths.shape[0], dtype=bool)
    if packed_index.size:
        packed_mask[packed_index] = True

    per_depth: dict[int, dict[str, np.ndarray]] = {}
    pool_count: list[int] = []
    packed_count: list[int] = []
    for depth in range(max_depth):
        mask = depths == depth
        packed = mask & packed_mask
        local_q = np.exp(np.clip(local_logq[mask], -50.0, 0.0))
        path_prob = np.exp(np.clip(scores[mask], -80.0, 0.0))
        per_depth[depth] = {
            "local_q": local_q,
            "local_logq": local_logq[mask],
            "path_score": scores[mask],
            "path_prob": path_prob,
            "packed_local_q": local_q[packed[mask]] if mask.any() else np.array([]),
            "packed_path_score": scores[mask][packed[mask]]
            if mask.any()
            else np.array([]),
        }
        pool_count.append(int(mask.sum()))
        packed_count.append(int(packed.sum()))

    return {
        "max_depth": max_depth,
        "num_packed": num_packed,
        "pool_count": pool_count,
        "packed_count": packed_count,
        "per_depth": per_depth,
    }


class LayerStatsCollector:
    def __init__(self) -> None:
        self.num_trees = 0
        self.budget = 0
        self.pool_counts: dict[int, list[int]] = defaultdict(list)
        self.packed_counts: dict[int, list[int]] = defaultdict(list)
        self.local_q: dict[int, list[np.ndarray]] = defaultdict(list)
        self.path_score: dict[int, list[np.ndarray]] = defaultdict(list)
        self.path_prob: dict[int, list[np.ndarray]] = defaultdict(list)
        self.tree_local_q_max: dict[int, list[float]] = defaultdict(list)
        self.tree_local_q_mean: dict[int, list[float]] = defaultdict(list)
        self.tree_local_q_median: dict[int, list[float]] = defaultdict(list)
        self.tree_path_score_max: dict[int, list[float]] = defaultdict(list)
        self.tree_path_score_mean: dict[int, list[float]] = defaultdict(list)

    def add(self, raw: dict[str, Any]) -> None:
        snap = snapshot_from_tree_stats(raw)
        self.num_trees += 1
        self.budget = max(self.budget, int(snap["num_packed"]))
        for depth, arrays in snap["per_depth"].items():
            local_q = arrays["local_q"]
            path_score = arrays["path_score"]
            self.pool_counts[depth].append(int(snap["pool_count"][depth]))
            self.packed_counts[depth].append(int(snap["packed_count"][depth]))
            if local_q.size == 0:
                continue
            self.local_q[depth].append(local_q)
            self.path_score[depth].append(path_score)
            self.path_prob[depth].append(arrays["path_prob"])
            self.tree_local_q_max[depth].append(float(local_q.max()))
            self.tree_local_q_mean[depth].append(float(local_q.mean()))
            self.tree_local_q_median[depth].append(float(np.median(local_q)))
            self.tree_path_score_max[depth].append(float(path_score.max()))
            self.tree_path_score_mean[depth].append(float(path_score.mean()))

    def _concat(self, store: dict[int, list[np.ndarray]], depth: int) -> np.ndarray:
        chunks = store.get(depth) or []
        if not chunks:
            return np.array([], dtype=np.float64)
        return np.concatenate(chunks)

    def depths(self) -> list[int]:
        keys = set(self.pool_counts) | set(self.packed_counts) | set(self.local_q)
        return sorted(keys)

    def summarize(self) -> dict[str, Any]:
        budget = int(self.budget) or 32
        layers = []
        for depth in self.depths():
            packed = np.asarray(self.packed_counts.get(depth, []), dtype=np.float64)
            pool = np.asarray(self.pool_counts.get(depth, []), dtype=np.float64)
            local_q = self._concat(self.local_q, depth)
            path_score = self._concat(self.path_score, depth)
            path_prob = self._concat(self.path_prob, depth)
            layers.append(
                {
                    "depth": depth,
                    "pool_nodes_mean": float(pool.mean()) if pool.size else 0.0,
                    "packed_nodes_mean": float(packed.mean()) if packed.size else 0.0,
                    "packed_nodes_std": float(packed.std()) if packed.size else 0.0,
                    "packed_share_of_budget": (
                        float(packed.mean()) / budget if packed.size and budget else 0.0
                    ),
                    "trees_with_packed_node": (
                        float((packed > 0).mean()) if packed.size else 0.0
                    ),
                    "local_q_all_nodes": _summarize(local_q),
                    "local_q_tree_max_mean": (
                        float(np.mean(self.tree_local_q_max[depth]))
                        if self.tree_local_q_max[depth]
                        else None
                    ),
                    "local_q_tree_mean_mean": (
                        float(np.mean(self.tree_local_q_mean[depth]))
                        if self.tree_local_q_mean[depth]
                        else None
                    ),
                    "local_q_tree_median_mean": (
                        float(np.mean(self.tree_local_q_median[depth]))
                        if self.tree_local_q_median[depth]
                        else None
                    ),
                    "path_score_all_nodes": _summarize(path_score),
                    "path_score_tree_max_mean": (
                        float(np.mean(self.tree_path_score_max[depth]))
                        if self.tree_path_score_max[depth]
                        else None
                    ),
                    "path_score_tree_mean_mean": (
                        float(np.mean(self.tree_path_score_mean[depth]))
                        if self.tree_path_score_mean[depth]
                        else None
                    ),
                    "path_prob_all_nodes": _summarize(path_prob),
                }
            )
        packed_means = [row["packed_nodes_mean"] for row in layers]
        return {
            "num_trees": self.num_trees,
            "pack_budget": budget,
            "packed_nodes_per_tree_mean": float(sum(packed_means)),
            "layers": layers,
        }


def _fmt(value: float | int | None, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(float(value)):
        return "nan"
    return f"{float(value):.{digits}f}"


def render_tables(summary: dict[str, Any]) -> str:
    budget = int(summary["pack_budget"])
    lines = [
        f"trees={summary['num_trees']}  pack_budget={budget}  "
        f"packed_nodes/tree={_fmt(summary['packed_nodes_per_tree_mean'], 2)}",
        "",
        "Local q (parent-conditioned probability of each tree node)",
        "depth  n_nodes  max     mean    median  p10     p90     "
        "tree_max  tree_mean  tree_median",
    ]
    for row in summary["layers"]:
        q = row["local_q_all_nodes"]
        lines.append(
            f"{row['depth']:<5}  {q['n']:<7}  "
            f"{_fmt(q['max'])}  {_fmt(q['mean'])}  {_fmt(q['median'])}  "
            f"{_fmt(q['p10'])}  {_fmt(q['p90'])}  "
            f"{_fmt(row['local_q_tree_max_mean'])}  "
            f"{_fmt(row['local_q_tree_mean_mean'])}  "
            f"{_fmt(row['local_q_tree_median_mean'])}"
        )
    lines.extend(
        [
            "",
            "Path score S = sum log q  (higher / less negative = shallower or more likely)",
            "depth  n_nodes  max      mean     median   p10      p90      tree_max",
        ]
    )
    for row in summary["layers"]:
        s = row["path_score_all_nodes"]
        lines.append(
            f"{row['depth']:<5}  {s['n']:<7}  "
            f"{_fmt(s['max'])}  {_fmt(s['mean'])}  {_fmt(s['median'])}  "
            f"{_fmt(s['p10'])}  {_fmt(s['p90'])}  "
            f"{_fmt(row['path_score_tree_max_mean'])}"
        )
    lines.extend(
        [
            "",
            f"Pack budget {budget} by depth  (origtree global top-N by S, shallow-first)",
            "depth  pool/tree  packed/tree  share_of_N  trees_with_any",
        ]
    )
    for row in summary["layers"]:
        lines.append(
            f"{row['depth']:<5}  {_fmt(row['pool_nodes_mean'], 2):<9}  "
            f"{_fmt(row['packed_nodes_mean'], 2):<11}  "
            f"{_fmt(100.0 * row['packed_share_of_budget'], 1):>6}%     "
            f"{_fmt(100.0 * row['trees_with_packed_node'], 1)}%"
        )
    return "\n".join(lines) + "\n"


def write_outputs(output_dir: Path, summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = render_tables(summary)
    (output_dir / "layer_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "layer_stats.txt").write_text(tables, encoding="utf-8")

    budget_path = output_dir / "packed_budget_by_depth.csv"
    with budget_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "depth",
                "pool_nodes_mean",
                "packed_nodes_mean",
                "packed_share_of_budget",
                "trees_with_packed_node",
            ],
        )
        writer.writeheader()
        for row in summary["layers"]:
            writer.writerow(
                {
                    "depth": row["depth"],
                    "pool_nodes_mean": row["pool_nodes_mean"],
                    "packed_nodes_mean": row["packed_nodes_mean"],
                    "packed_share_of_budget": row["packed_share_of_budget"],
                    "trees_with_packed_node": row["trees_with_packed_node"],
                }
            )

    q_path = output_dir / "local_q_by_depth.csv"
    with q_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "depth",
                "n",
                "min",
                "p10",
                "p25",
                "median",
                "mean",
                "p75",
                "p90",
                "max",
                "std",
                "tree_max_mean",
                "tree_mean_mean",
                "tree_median_mean",
            ],
        )
        writer.writeheader()
        for row in summary["layers"]:
            payload = dict(row["local_q_all_nodes"])
            payload["depth"] = row["depth"]
            payload["tree_max_mean"] = row["local_q_tree_max_mean"]
            payload["tree_mean_mean"] = row["local_q_tree_mean_mean"]
            payload["tree_median_mean"] = row["local_q_tree_median_mean"]
            writer.writerow(payload)

    logger.info("Wrote layer stats to %s\n%s", output_dir, tables)


def _install_collector(collector: LayerStatsCollector) -> None:
    original = base.build_dspark_tree_proposal

    def _build_with_stats(*args, **kwargs):
        stats_out: dict[str, Any] = {}
        kwargs["stats_out"] = stats_out
        proposal = original(*args, **kwargs)
        if stats_out:
            collector.add(stats_out)
        return proposal

    base.build_dspark_tree_proposal = _build_with_stats


_orig_run = base.run
_orig_worker_command = base._worker_command


def _worker_command(*args, **kwargs):
    cmd = _orig_worker_command(*args, **kwargs)
    cmd[1] = str(_THIS)
    return cmd


def run(args) -> None:
    collector = LayerStatsCollector()
    _install_collector(collector)
    _orig_run(args)
    summary = collector.summarize()
    write_outputs(Path(args.output_dir) / "layer_stats", summary)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    base._worker_command = _worker_command
    base.run = run
    logger.info("Tree layer-stats eval | original evaluator=%s", _BASE_PATH)
    base.main()


if __name__ == "__main__":
    main()
