"""Seed-level paired summaries for controller comparisons.

High-frequency control samples are never treated as independent statistical
replicates.  Each input value represents one complete seeded episode.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class PairedEstimate:
    n_pairs: int
    reference_mean: float
    candidate_mean: float
    mean_difference: float
    interval_lower: float
    interval_upper: float
    confidence_level: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_pairs": self.n_pairs,
            "reference_mean": self.reference_mean,
            "candidate_mean": self.candidate_mean,
            "mean_difference": self.mean_difference,
            "interval_lower": self.interval_lower,
            "interval_upper": self.interval_upper,
            "confidence_level": self.confidence_level,
        }


def paired_bootstrap_estimate(
    reference: Sequence[float],
    candidate: Sequence[float],
    *,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
    seed: int = 20260730,
) -> PairedEstimate:
    reference_values = np.asarray(reference, dtype=np.float64)
    candidate_values = np.asarray(candidate, dtype=np.float64)
    if (
        reference_values.ndim != 1
        or candidate_values.shape != reference_values.shape
        or reference_values.size < 2
        or not np.all(np.isfinite(reference_values))
        or not np.all(np.isfinite(candidate_values))
    ):
        raise ValueError(
            "paired inputs must be finite one-dimensional arrays of equal "
            "shape with at least two episode pairs"
        )
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    if resamples <= 0:
        raise ValueError("resamples must be positive")

    differences = candidate_values - reference_values
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0,
        differences.size,
        size=(resamples, differences.size),
    )
    bootstrap_means = differences[indices].mean(axis=1)
    alpha = 1.0 - confidence_level
    lower, upper = np.quantile(
        bootstrap_means,
        [alpha / 2.0, 1.0 - alpha / 2.0],
    )
    return PairedEstimate(
        n_pairs=int(differences.size),
        reference_mean=float(np.mean(reference_values)),
        candidate_mean=float(np.mean(candidate_values)),
        mean_difference=float(np.mean(differences)),
        interval_lower=float(lower),
        interval_upper=float(upper),
        confidence_level=float(confidence_level),
    )


def paired_controller_summary(
    reference_by_seed: Mapping[int, Mapping[str, float]],
    candidate_by_seed: Mapping[int, Mapping[str, float]],
    *,
    tracking_noninferiority_margin: float | None = None,
    confidence_level: float = 0.95,
    resamples: int = 10_000,
    seed: int = 20260730,
) -> dict[str, object]:
    """Compare controllers using matched complete episodes.

    A tracking non-inferiority decision is emitted only when a margin has been
    registered before analysis.  With no margin, the report contains estimates
    and a Pareto description but no pass/fail claim.
    """

    common_seeds = sorted(set(reference_by_seed) & set(candidate_by_seed))
    if len(common_seeds) < 2:
        raise ValueError("at least two matched episode seeds are required")
    if set(reference_by_seed) != set(candidate_by_seed):
        raise ValueError("reference and candidate must contain identical seeds")
    if (
        tracking_noninferiority_margin is not None
        and tracking_noninferiority_margin < 0.0
    ):
        raise ValueError("tracking non-inferiority margin must be non-negative")

    metric_names = (
        "discounted_total_reward",
        "mean_error_m",
        "time_in_tolerance_fraction",
        "mean_robot_force_n",
        "robot_force_impulse_n_s",
        "positive_robot_work_j",
        "action_saturation_fraction",
        "longest_action_saturation_seconds",
    )
    estimates: dict[str, dict[str, float | int]] = {}
    for metric_index, metric_name in enumerate(metric_names):
        reference = [
            float(reference_by_seed[item][metric_name]) for item in common_seeds
        ]
        candidate = [
            float(candidate_by_seed[item][metric_name]) for item in common_seeds
        ]
        estimates[metric_name] = paired_bootstrap_estimate(
            reference,
            candidate,
            confidence_level=confidence_level,
            resamples=resamples,
            seed=seed + metric_index,
        ).to_dict()

    tracking_estimate = estimates["time_in_tolerance_fraction"]
    force_estimate = estimates["mean_robot_force_n"]
    if tracking_noninferiority_margin is None:
        noninferiority: dict[str, object] = {
            "status": "not_evaluated",
            "reason": "no preregistered tracking margin was supplied",
        }
    else:
        noninferiority = {
            "status": "evaluated",
            "margin": tracking_noninferiority_margin,
            "criterion": (
                "lower confidence bound of candidate-minus-reference "
                "time-in-tolerance difference >= -margin"
            ),
            "passes": (
                float(tracking_estimate["interval_lower"])
                >= -tracking_noninferiority_margin
            ),
        }

    return {
        "statistical_unit": "complete seeded episode",
        "paired_seeds": common_seeds,
        "estimates": estimates,
        "tracking_noninferiority": noninferiority,
        "mean_pareto_direction": {
            "tracking_not_lower": (
                float(tracking_estimate["mean_difference"]) >= 0.0
            ),
            "robot_force_not_higher": (
                float(force_estimate["mean_difference"]) <= 0.0
            ),
        },
    }
