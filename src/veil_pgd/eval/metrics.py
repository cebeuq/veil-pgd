"""Aggregate evaluation metrics over a set of protected images."""

from __future__ import annotations

from dataclasses import dataclass, field
from statistics import mean


@dataclass
class EvalSummary:
    n: int
    poison_success_rate: dict[float, float] = field(default_factory=dict)  # tau -> rate
    mean_distance: float = 0.0
    stealth_pass_rate: float = 0.0
    per_model_success: dict[str, float] = field(default_factory=dict)


def success_rate(distances: list[float], tau: float) -> float:
    if not distances:
        return 0.0
    return sum(1 for d in distances if d >= tau) / len(distances)


def summarize(distances: list[float], stealth_passes: list[bool]) -> EvalSummary:
    return EvalSummary(
        n=len(distances),
        poison_success_rate={t: success_rate(distances, t) for t in (0.3, 0.5, 0.7)},
        mean_distance=mean(distances) if distances else 0.0,
        stealth_pass_rate=(sum(stealth_passes) / len(stealth_passes)) if stealth_passes else 0.0,
    )
