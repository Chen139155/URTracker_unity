"""Evaluate the exactly recovered two-epoch Actor on held-out sessions."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_balanced_two_epoch_policy_history_v10 as corrected_audit  # noqa: E402
import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
import train_balanced_complete_episode_recurrent_sac_v10 as balanced_sac  # noqa: E402
import train_balanced_two_epoch_reduced_entropy_sac_v10 as historical_run  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import PatientResponseBranch  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_TWO_EPOCH_HELDOUT_ACTOR_DIAGNOSTIC_CONTRACT.md"
PRIOR_REPORT = (
    ROOT
    / "reports"
    / "E1_BALANCED_TWO_EPOCH_POLICY_HISTORY_CORRECTED_AUDIT.json"
)
REPORT = ROOT / "reports" / "E1_BALANCED_TWO_EPOCH_HELDOUT_ACTOR_DIAGNOSTIC.json"
CONFIG = ROOT / "configs" / "v10_default.yaml"


def _prior_integrity(prior: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for raw_path, expected in prior["source_hashes"].items():
        path = Path(raw_path)
        actual = corrected_audit._sha256(path) if path.exists() else None
        rows.append(
            {
                "path": str(path),
                "expected_sha256": expected,
                "actual_sha256": actual,
                "exact": actual == expected,
            }
        )
    return {
        "source_rows": rows,
        "all_source_hashes_exact": all(row["exact"] for row in rows),
        "prior_report_sha256": corrected_audit._sha256(PRIOR_REPORT),
        "prior_reproduction_passed": bool(prior["reproduction_passed"]),
    }


def _actor_patient_actions(
    episodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows = []
    for ability in pilot.ABILITIES:
        for branch in pilot.BRANCHES:
            selected = [
                row
                for row in episodes
                if np.isclose(row["ability"], ability)
                and row["response_branch"] == branch
            ]
            actions = np.asarray(
                [row["mean_executed_residual"] for row in selected],
                dtype=np.float64,
            )
            rows.append(
                {
                    "patient_type": f"ability_{ability:.2f}__{branch}",
                    "episode_count": len(selected),
                    "mean_executed_residual": float(np.mean(actions)),
                    "minimum_episode_mean_residual": float(np.min(actions)),
                    "maximum_episode_mean_residual": float(np.max(actions)),
                }
            )
    all_actions = np.asarray(
        [row["mean_executed_residual"] for row in episodes], dtype=np.float64
    )
    return rows, {
        "episode_mean_residual_minimum": float(np.min(all_actions)),
        "episode_mean_residual_maximum": float(np.max(all_actions)),
        "episode_mean_residual_span": float(np.ptp(all_actions)),
        "episode_mean_residual_mean": float(np.mean(all_actions)),
    }


def run(config_path: Path) -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError(f"held-out Actor report already exists: {REPORT}")
    torch.set_num_threads(1)
    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    prior_integrity = _prior_integrity(prior)
    if not (
        prior_integrity["all_source_hashes_exact"]
        and prior_integrity["prior_reproduction_passed"]
    ):
        raise RuntimeError("prior corrected audit integrity failed")

    historical = json.loads(
        corrected_audit.HISTORICAL_REPORT.read_text(encoding="utf-8")
    )
    source_integrity = corrected_audit._verify_historical_sources(historical)
    epoch1_arrays = dict(np.load(corrected_audit.EPOCH1_DATASET, allow_pickle=False))
    dataset_integrity = corrected_audit._dataset_integrity(epoch1_arrays)
    if not (
        source_integrity["all_source_hashes_exact"]
        and source_integrity["epoch1_hash_exact"]
        and dataset_integrity["all_required_shapes_exact"]
        and dataset_integrity["all_numeric_arrays_finite"]
    ):
        raise RuntimeError("recovery input integrity failed")

    learner, recovery = corrected_audit._recover(
        config, epoch1_arrays, historical
    )
    expected_state_hash = prior["recovery"]["recovered_learner_state_sha256"]
    recovery_exact = bool(
        not recovery["recovery_stopped_after_phase0"]
        and recovery["epoch1_action_replay"]["all_actions_bitwise_exact"]
        and recovery["historical_reproduction"]["all_scalars_exact"]
        and recovery["historical_reproduction"]["all_sampling_exact"]
        and recovery["recovered_learner_state_sha256"] == expected_state_hash
    )
    if not recovery_exact:
        raise RuntimeError("learner recovery did not match the corrected audit")

    learned = pilot._evaluate(
        config,
        learner,
        name="balanced_two_epoch_heldout_actor_diagnostic",
        selector_factory=lambda _env: pilot._LearnedSelector(learner),
    )
    baseline = json.loads(
        historical_run.HISTORICAL_PILOT.read_text(encoding="utf-8")
    )
    fixed_results = baseline["evaluation"]["fixed_residuals"]
    rule = baseline["evaluation"]["rule"]
    provenance_exact = all(
        pilot._provenance(result["episodes"])
        == pilot._provenance(learned["episodes"])
        for result in (*fixed_results, rule)
    )
    patient_metrics = balanced_sac._heldout_patient_metrics(
        learned, fixed_results
    )
    persistent_rows = [
        row
        for row in learned["episodes"]
        if row["response_branch"] == PatientResponseBranch.PERSISTENT_LOW.value
    ]
    patient_actions, action_summary = _actor_patient_actions(learned["episodes"])
    gates = {
        "exact_recovery": recovery_exact,
        "heldout_policy_provenance_exact": provenance_exact,
        "heldout_policy_complete_finite_without_limits": (
            learned["summary"]["episode_count"] == 18
            and learned["summary"]["numerical_failure_count"] == 0
            and learned["summary"]["robot_force_limit_count"] == 0
        ),
        "persistent_patients_never_recover": not any(
            row["response_triggered"] for row in persistent_rows
        ),
        "learned_mean_patient_gap_below_shared_fixed": (
            patient_metrics["learned_equal_weight_mean_patient_gap"]
            < patient_metrics["shared_fixed_equal_weight_mean_patient_gap"]
        ),
        "learned_worst_patient_gap_not_above_shared_fixed": (
            patient_metrics["learned_worst_patient_gap"]
            <= patient_metrics["shared_fixed_worst_patient_gap"]
        ),
    }
    source_paths = (
        config_path,
        CONTRACT,
        PRIOR_REPORT,
        corrected_audit.HISTORICAL_REPORT,
        corrected_audit.EPOCH1_DATASET,
        balanced_sac.PHASE0_REPORT,
        balanced_sac.PHASE0_DATASET,
        balanced_sac.PHASE0_STATE,
        Path(__file__),
    )
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "held-out deterministic Actor diagnosis after exact recovery",
        "contract": str(CONTRACT.resolve()),
        "prior_integrity": prior_integrity,
        "recovery_exact": recovery_exact,
        "recovered_learner_state_sha256": recovery[
            "recovered_learner_state_sha256"
        ],
        "learned_evaluation": learned,
        "reused_historical_rule": rule,
        "reused_historical_fixed_residuals": fixed_results,
        "policy_provenance_exact": provenance_exact,
        "patient_specific_metrics": patient_metrics,
        "patient_action_rows": patient_actions,
        "action_summary": action_summary,
        "gates": gates,
        "all_diagnostic_gates_passed": bool(all(gates.values())),
        "model_retained": False,
        "next_stage_authorized": False,
        "source_hashes": {
            str(path.resolve()): corrected_audit._sha256(path)
            for path in source_paths
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return report


def preflight(config_path: Path) -> dict[str, Any]:
    config = V10EnvConfig.from_yaml(config_path)
    prior = json.loads(PRIOR_REPORT.read_text(encoding="utf-8"))
    integrity = _prior_integrity(prior)
    return {
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_profile": config.observation_profile,
        "prior_source_hashes_exact": integrity["all_source_hashes_exact"],
        "prior_reproduction_passed": integrity["prior_reproduction_passed"],
        "report_absent": not REPORT.exists(),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    result = preflight(args.config) if args.preflight else run(args.config)
    if args.preflight:
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0 if all(
            value
            for key, value in result.items()
            if key.endswith(("exact", "passed", "absent"))
        ) else 1
    metrics = result["patient_specific_metrics"]
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "all_diagnostic_gates_passed": result[
                    "all_diagnostic_gates_passed"
                ],
                "learned_mean_patient_gap": metrics[
                    "learned_equal_weight_mean_patient_gap"
                ],
                "shared_fixed_mean_patient_gap": metrics[
                    "shared_fixed_equal_weight_mean_patient_gap"
                ],
                "learned_worst_patient_gap": metrics[
                    "learned_worst_patient_gap"
                ],
                "shared_fixed_worst_patient_gap": metrics[
                    "shared_fixed_worst_patient_gap"
                ],
                "failed_gates": [
                    name for name, value in result["gates"].items() if not value
                ],
            },
            indent=2,
            ensure_ascii=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
