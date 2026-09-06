"""Offline separation of Critic fitting error and observable-history aliasing."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import diagnose_k30_false_feasible_cause_v10 as prior  # noqa: E402
import train_k30_task_first_discrete_closed_loop_pilot_v10 as k30  # noqa: E402
import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402


SOURCE_REPORT = prior.SOURCE_REPORT
SOURCE_CHECKPOINT = prior.SOURCE_CHECKPOINT
CAUSE_REPORT = prior.REPORT
CONTRACT = ROOT / "docs" / "V10_K30_FALSE_FEASIBLE_ALIASING_DIAGNOSTIC_CONTRACT.md"
LEDGER = ROOT / "docs" / "V10_K30_FALSE_FEASIBLE_ALIASING_DIAGNOSTIC_DECISION_LEDGER.md"
REPORT = ROOT / "reports" / "E1_K30_FALSE_FEASIBLE_ALIASING_DIAGNOSTIC.json"
TOLERANCE_M = 0.020
NEIGHBOUR_COUNTS = (5, 10, 20)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_corr(actual: np.ndarray, predicted: np.ndarray) -> float | None:
    if len(actual) < 2 or np.std(actual) == 0.0 or np.std(predicted) == 0.0:
        return None
    return float(np.corrcoef(actual, predicted)[0, 1])


def _validation_histories(
    source: dict[str, Any], learner: Any, failed_keys: set[tuple[int, int]]
) -> dict[tuple[int, int], dict[str, Any]]:
    result: dict[tuple[int, int], dict[str, Any]] = {}
    for episode_index, episode in enumerate(source["validation"]["learned"]["episodes"]):
        trace = episode["decision_trace"]
        history = OrderedHistory(13, len(base.RESIDUAL_GRID), base.HISTORY_STEPS)
        history.append(np.asarray(trace[0]["start_observation"], dtype=np.float32), None)
        for row in trace:
            key = (episode_index, int(row["decision_index"]))
            if key in failed_keys:
                action_index = int(row["requested_action_index"])
                result[key] = {
                    "feature": prior._history_features(history),
                    "action_index": action_index,
                    "critic_prediction": prior._tracking_prediction(
                        learner, history, action_index
                    ),
                }
            history.append(
                np.asarray(row["next_observation"], dtype=np.float32),
                int(row["requested_action_index"]),
            )
    return result


def _neighbours(
    query: dict[str, Any], training: list[dict[str, Any]], empirical_median: float
) -> dict[str, Any]:
    features = np.asarray([item["feature"] for item in training], dtype=np.float64)
    actions = np.asarray([item["action_index"] for item in training], dtype=np.int64)
    distances = np.sqrt(np.mean((features - query["feature"]) ** 2, axis=1))
    candidates = np.flatnonzero(actions == query["action_index"])
    ordered = candidates[np.argsort(distances[candidates], kind="stable")]
    result: dict[str, Any] = {"same_action_count": int(len(candidates)), "by_k": {}}
    for k in NEIGHBOUR_COUNTS:
        chosen = ordered[: min(k, len(ordered))]
        labels = np.asarray([training[i]["label"] for i in chosen], dtype=np.float64)
        predictions = np.asarray(
            [training[i]["prediction"] for i in chosen], dtype=np.float64
        )
        local_mean = float(np.mean(labels))
        critic_mean = float(np.mean(predictions))
        result["by_k"][str(k)] = {
            "distance_rms": distances[chosen].astype(float).tolist(),
            "observed_violation_fraction": labels.astype(float).tolist(),
            "critic_prediction": predictions.astype(float).tolist(),
            "observed_mean": local_mean,
            "observed_std": float(np.std(labels)),
            "observed_fraction_above_0_5": float(np.mean(labels > 0.5)),
            "critic_mean": critic_mean,
            "critic_absolute_error_to_empirical_median": abs(
                critic_mean - empirical_median
            ),
            "neighbour_mean_absolute_error_to_empirical_median": abs(
                local_mean - empirical_median
            ),
        }
    return result


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"refusing to overwrite {REPORT}")
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    cause = json.loads(CAUSE_REPORT.read_text(encoding="utf-8"))
    config = k30._temporary_k30_config()
    learner, checkpoint = prior._load_learner(config)
    training = prior._make_training_histories(checkpoint, learner)
    failed_keys = {
        (int(item["episode_index"]), int(item["decision_index"]))
        for item in cause["checkpoint_results"]
    }
    if len(failed_keys) != 9:
        raise RuntimeError("cause report does not contain exactly 9 checkpoints")
    validation = _validation_histories(source, learner, failed_keys)
    if set(validation) != failed_keys:
        raise RuntimeError("failed validation histories could not be reconstructed")

    labels = np.asarray([item["label"] for item in training], dtype=np.float64)
    predictions = np.asarray([item["prediction"] for item in training], dtype=np.float64)
    if not np.isfinite(labels).all() or not np.isfinite(predictions).all():
        raise RuntimeError("non-finite stored training values")
    per_action: list[dict[str, Any]] = []
    for action_index, delta_k in enumerate(base.RESIDUAL_GRID):
        mask = np.asarray([item["action_index"] == action_index for item in training])
        actual = labels[mask]
        predicted = predictions[mask]
        per_action.append(
            {
                "action_index": action_index,
                "delta_k": float(delta_k),
                "count": int(np.sum(mask)),
                "observed_mean": float(np.mean(actual)),
                "prediction_mean": float(np.mean(predicted)),
                "mean_absolute_error": float(np.mean(np.abs(predicted - actual))),
                "root_mean_squared_error": float(np.sqrt(np.mean((predicted - actual) ** 2))),
                "correlation": _safe_corr(actual, predicted),
            }
        )

    details = []
    for key in sorted(failed_keys):
        checkpoint_row = next(
            item for item in cause["checkpoint_results"]
            if (item["episode_index"], item["decision_index"]) == key
        )
        empirical_median = float(checkpoint_row["fraction_quantiles"]["q50"])
        query = validation[key]
        details.append(
            {
                "episode_index": key[0],
                "decision_index": key[1],
                "action_index": query["action_index"],
                "delta_k": float(base.RESIDUAL_GRID[query["action_index"]]),
                "frozen_critic_prediction": query["critic_prediction"],
                "empirical_repeated_median": empirical_median,
                "critic_absolute_error": abs(query["critic_prediction"] - empirical_median),
                "neighbours": _neighbours(query, training, empirical_median),
            }
        )

    k20_critic_better = sum(
        item["neighbours"]["by_k"]["20"]["critic_absolute_error_to_empirical_median"]
        < item["neighbours"]["by_k"]["20"]["neighbour_mean_absolute_error_to_empirical_median"]
        for item in details
    )
    k20_neighbour_better = sum(
        item["neighbours"]["by_k"]["20"]["critic_absolute_error_to_empirical_median"]
        > item["neighbours"]["by_k"]["20"]["neighbour_mean_absolute_error_to_empirical_median"]
        for item in details
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "offline Critic underfitting versus observable-history aliasing diagnostic",
        "learner_updates": 0,
        "training_transition_count": len(training),
        "training_overall": {
            "observed_mean": float(np.mean(labels)),
            "prediction_mean": float(np.mean(predictions)),
            "mean_absolute_error": float(np.mean(np.abs(predictions - labels))),
            "root_mean_squared_error": float(np.sqrt(np.mean((predictions - labels) ** 2))),
            "correlation": _safe_corr(labels, predictions),
        },
        "training_by_action": per_action,
        "failed_checkpoint_count": len(details),
        "failed_checkpoints": details,
        "comparison_summary": {
            "k20_critic_closer_to_repeated_median_count": int(k20_critic_better),
            "k20_neighbour_mean_closer_to_repeated_median_count": int(k20_neighbour_better),
            "interpretation": (
                "Descriptive only: low local outcome spread with large Critic error "
                "supports Critic fitting/extrapolation failure; high local spread "
                "supports observable-history aliasing. Mixed evidence remains "
                "inconclusive and does not authorize a mechanism change."
            ),
        },
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (SOURCE_REPORT, SOURCE_CHECKPOINT, CAUSE_REPORT, CONTRACT, LEDGER, Path(__file__))
        },
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    report = run()
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "training_overall": report["training_overall"],
                "comparison_summary": report["comparison_summary"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
