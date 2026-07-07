"""Assemble the scalar fitness the optimizer maximizes.

fitness = distance_to_truth * reachability - lambda * stealth_penalty

- distance_to_truth: aggregated 1 - cos(pred, truth) across models.
- reachability: keeps the optimizer from chasing unreachable absurd decoys.
- stealth_penalty: soft during search; a hard gate is applied at selection time.
"""

from __future__ import annotations

from veil_pgd.types import StealthReport


def stealth_penalty(report: StealthReport | None, thresholds) -> float:
    """Normalized sum of threshold violations; 0 when all pass."""
    if report is None:
        return 0.0
    p = 0.0
    if report.psnr < thresholds.psnr_min:
        p += (thresholds.psnr_min - report.psnr) / thresholds.psnr_min
    if report.ssim < thresholds.ssim_min:
        p += (thresholds.ssim_min - report.ssim)
    if report.delta_e_p95 > thresholds.delta_e_p95_max:
        p += (report.delta_e_p95 - thresholds.delta_e_p95_max) / thresholds.delta_e_p95_max
    if report.lpips == report.lpips and report.lpips > thresholds.lpips_max:  # not NaN
        p += (report.lpips - thresholds.lpips_max) / max(thresholds.lpips_max, 1e-6)
    return p


def combined_fitness(
    distance_to_truth: float,
    reachability: float,
    stealth: StealthReport | None,
    thresholds,
    lam: float = 1.0,
) -> float:
    return distance_to_truth * max(0.0, reachability) - lam * stealth_penalty(stealth, thresholds)
