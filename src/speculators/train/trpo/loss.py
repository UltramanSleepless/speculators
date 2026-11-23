"""TRPO loss combination helpers."""

from __future__ import annotations

import torch


def trpo_loss_from_groups(
    *,
    advantages: torch.Tensor,
    log_probs: torch.Tensor,
    gold_nll: torch.Tensor | None = None,
    gold_log_probs: torch.Tensor | None = None,
    rank_loss: torch.Tensor | None = None,
    coverage_loss: torch.Tensor | None = None,
    lambda_ce: float = 1.0,
    lambda_pg: float = 0.1,
    lambda_rank: float = 0.0,
    lambda_cov: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """L = λ_ce * NLL(gold) + λ_cov * coverage + λ_pg * (-mean(A logπ))."""
    metrics: dict[str, float] = {}
    if advantages.numel() == 0:
        pg = log_probs.new_zeros(())
    else:
        pg = -(advantages * log_probs).mean()
    metrics["trpo_pg"] = float(pg.detach().item())

    if gold_nll is not None:
        ce = gold_nll
    elif gold_log_probs is None or gold_log_probs.numel() == 0:
        ce = log_probs.new_zeros(())
    else:
        ce = -gold_log_probs.mean()
    metrics["trpo_ce"] = float(ce.detach().item())

    if rank_loss is None:
        rank = log_probs.new_zeros(())
    else:
        rank = rank_loss
    if coverage_loss is None:
        cov = log_probs.new_zeros(())
    else:
        cov = coverage_loss
    metrics["trpo_rank"] = float(rank.detach().item())
    metrics["trpo_cov"] = float(cov.detach().item())
    metrics["trpo_lambda_ce"] = float(lambda_ce)
    metrics["trpo_lambda_pg"] = float(lambda_pg)
    metrics["trpo_lambda_cov"] = float(lambda_cov)

    loss = (
        float(lambda_ce) * ce
        + float(lambda_cov) * cov
        + float(lambda_rank) * rank
        + float(lambda_pg) * pg
    )
    metrics["trpo_loss"] = float(loss.detach().item())
    return loss, metrics
