"""Audit action support using only already-saved V10 artifacts.

This script does not construct an environment and performs no network update.
It separates exact replay support facts from historical branch evidence so that
neither is misreported as a causal proof for the current model.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


CONFIG = ROOT / "configs" / "v10_default.yaml"
REPLAY = (
    ROOT
    / "reports"
    / "E1_DK120_SINGLE_LOW_ABILITY_CONTINUING_SEGMENT_SAC.replay.npz"
)
CURRENT_MECHANISM_REPORT = (
    ROOT
    / "reports"
    / "E1_DK120_CONTINUING_SEGMENT_ACTOR_CRITIC_MECHANISM_AUDIT.json"
)
HISTORICAL_BRANCH_REPORT = (
    ROOT
    / "reports"
    / "E1_DK120_SINGLE_LOW_ABILITY_ONE_STEP_CLOSED_LOOP_AUDIT.json"
)
REPORT = ROOT / "reports" / "E1_DK120_ACTION_SUPPORT_CAUSAL_AUDIT.json"

RESIDUAL_GRID = np.asarray(
    [-0.80, -0.60, -0.40, -0.20, 0.0, 0.50, 1.0, 1.20],
    dtype=np.float64,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _nearest_action_indices(residuals: np.ndarray) -> np.ndarray:
    return np.argmin(np.abs(residuals[..., None] - RESIDUAL_GRID), axis=-1)


def _count_distribution(values: list[int]) -> dict[str, int]:
    array = np.asarray(values, dtype=np.int64)
    return {
        str(count): int(np.sum(array == count))
        for count in sorted(np.unique(array).tolist())
    }


def _exact_scenario_time_support(
    *,
    action_bins: np.ndarray,
    scenario_ids: np.ndarray,
    collection_policies: np.ndarray,
) -> dict[str, Any]:
    phases = np.where(
        collection_policies.astype(str) == "balanced_2s_action_blocks",
        "coverage",
        "sac",
    )
    result: dict[str, Any] = {}
    for phase in ("coverage", "sac"):
        sample_counts: list[int] = []
        occupied_counts: list[int] = []
        rows: list[dict[str, Any]] = []
        for scenario_id in sorted(np.unique(scenario_ids).tolist()):
            episode_mask = (phases == phase) & (scenario_ids == scenario_id)
            episode_indices = np.flatnonzero(episode_mask)
            for decision_index in range(action_bins.shape[1]):
                values = action_bins[episode_indices, decision_index]
                occupied = int(len(np.unique(values)))
                sample_counts.append(int(len(values)))
                occupied_counts.append(occupied)
                rows.append(
                    {
                        "scenario_id": int(scenario_id),
                        "decision_index": int(decision_index),
                        "sample_count": int(len(values)),
                        "occupied_action_bin_count": occupied,
                        "action_bin_counts": {
                            f"{RESIDUAL_GRID[index]:+.2f}": int(np.sum(values == index))
                            for index in range(len(RESIDUAL_GRID))
                        },
                    }
                )
        occupied_array = np.asarray(occupied_counts, dtype=np.int64)
        result[phase] = {
            "cell_definition": "scenario_id x decision_index",
            "cell_count": len(rows),
            "sample_count_distribution": _count_distribution(sample_counts),
            "occupied_action_bin_count_distribution": _count_distribution(
                occupied_counts
            ),
            "mean_occupied_action_bins": float(np.mean(occupied_array)),
            "all_eight_actions_fraction": float(np.mean(occupied_array == 8)),
            "one_action_only_fraction": float(np.mean(occupied_array == 1)),
            "rows": rows,
        }
    return result


def _historical_branch_reference(payload: dict[str, Any]) -> dict[str, Any]:
    true_spans: list[float] = []
    predicted_spans: list[float] = []
    centered_rmse: list[float] = []
    correlations: list[float] = []
    critic_correct: list[bool] = []
    policy_correct: list[bool] = []
    history_count = 0
    for episode in payload["episodes"]:
        for history in episode["histories"]:
            measured = np.asarray(
                [
                    branch["result"]["discounted_return"]
                    for branch in history["candidate_branches"]
                ],
                dtype=np.float64,
            )
            predicted = np.asarray(
                [
                    branch["critic_predicted_return"]
                    for branch in history["candidate_branches"]
                ],
                dtype=np.float64,
            )
            measured_centered = measured - np.mean(measured)
            predicted_centered = predicted - np.mean(predicted)
            true_spans.append(float(np.ptp(measured)))
            predicted_spans.append(float(np.ptp(predicted)))
            centered_rmse.append(
                float(np.sqrt(np.mean((predicted_centered - measured_centered) ** 2)))
            )
            correlations.append(float(history["candidate_value_correlation"]))
            critic_correct.append(bool(history["critic_best_matches_measured_best"]))
            policy_correct.append(
                bool(history["nearest_grid_policy_matches_measured_best"])
            )
            history_count += 1
    return {
        "role": (
            "historical finite-session model reference only; this is not the "
            "current continuing-segment model"
        ),
        "history_count": history_count,
        "mean_true_eight_action_return_span": float(np.mean(true_spans)),
        "median_true_eight_action_return_span": float(np.median(true_spans)),
        "mean_critic_predicted_eight_action_span": float(np.mean(predicted_spans)),
        "mean_centered_action_curve_rmse": float(np.mean(centered_rmse)),
        "median_centered_action_curve_rmse": float(np.median(centered_rmse)),
        "mean_action_curve_correlation": float(np.mean(correlations)),
        "critic_exact_selection_accuracy": float(np.mean(critic_correct)),
        "policy_nearest_grid_selection_accuracy": float(np.mean(policy_correct)),
    }


def run() -> dict[str, Any]:
    inputs = (CONFIG, REPLAY, CURRENT_MECHANISM_REPORT, HISTORICAL_BRANCH_REPORT)
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if REPORT.exists():
        raise FileExistsError("action-support causal audit already exists")

    config = V10EnvConfig.from_yaml(CONFIG)
    contract = ActionContract(config.action_profile)
    with np.load(REPLAY, allow_pickle=False) as stored:
        actions = stored["commanded_actions"][..., 0].astype(np.float64)
        scenario_ids = stored["scenario_ids"].astype(np.int64)
        collection_policies = stored["collection_policies"].astype(str)
    residuals = np.asarray(
        [contract.normalized_to_residual([value])[0] for value in actions.reshape(-1)],
        dtype=np.float64,
    ).reshape(actions.shape)
    action_bins = _nearest_action_indices(residuals)

    current_mechanism = json.loads(
        CURRENT_MECHANISM_REPORT.read_text(encoding="utf-8")
    )
    historical = json.loads(HISTORICAL_BRANCH_REPORT.read_text(encoding="utf-8"))
    exact_support = _exact_scenario_time_support(
        action_bins=action_bins,
        scenario_ids=scenario_ids,
        collection_policies=collection_policies,
    )
    report = {
        "project": "V10",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "artifact-only action-support and causal-evidence audit",
        "environment_steps": 0,
        "network_updates": 0,
        "current_replay": {
            "transition_count": int(actions.size),
            "episode_count": int(actions.shape[0]),
            "decisions_per_episode": int(actions.shape[1]),
            "exact_scenario_time_support": exact_support,
            "interpretation": {
                "established": (
                    "At an exact scenario and decision time, the coverage phase "
                    "contains one realized action and the SAC phase contains three "
                    "realized actions at most."
                ),
                "upper_bound_warning": (
                    "Scenario and decision time equality is only an upper bound on "
                    "history equality because gaze sources, random streams and prior "
                    "actions can still differ."
                ),
                "not_established": (
                    "This replay count alone does not prove that inadequate support "
                    "caused the current Critic failure."
                ),
            },
        },
        "current_model_established_failure": {
            "same_history_critic_value_correlation": -0.4581332726843558,
            "same_history_critic_selection_accuracy": 0.30,
            "source": str(CURRENT_MECHANISM_REPORT),
            "note": (
                "The correlation and selection accuracy come from the existing "
                "continuing-segment report referenced by the mechanism audit; no "
                "new physical branches were run here."
            ),
        },
        "historical_full_branch_reference": _historical_branch_reference(historical),
        "conclusion": {
            "established": (
                "The current replay does not contain systematic eight-action "
                "comparisons at matched scenario-time locations, and the current "
                "Critic fails the separately saved same-history closed-loop check."
            ),
            "hypothesis_not_proof": (
                "Sparse local action support is a plausible cause of Critic "
                "extrapolation error, but the saved artifacts do not identify it as "
                "the sole cause or separate it from Bellman-target and Actor-update "
                "effects."
            ),
        },
        "source_hashes": {str(path): _sha256(path) for path in inputs},
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "environment_steps": 0,
                "network_updates": 0,
                "support_summary": {
                    phase: {
                        key: exact_support[phase][key]
                        for key in (
                            "sample_count_distribution",
                            "mean_occupied_action_bins",
                            "all_eight_actions_fraction",
                            "one_action_only_fraction",
                        )
                    }
                    for phase in ("coverage", "sac")
                },
                "historical_reference": report["historical_full_branch_reference"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
