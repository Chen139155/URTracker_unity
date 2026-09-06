"""Collect the frozen 72-episode Phase 0 coverage set without learning."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_action_conditioned_small_recurrent_sac_v10 as pilot  # noqa: E402
from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_candidates.action_conditioned_patient import (  # noqa: E402
    PatientResponseBranch,
)
from v10_candidates.action_conditioned_training import (  # noqa: E402
    make_action_conditioned_complete_session_env,
)
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_BALANCED_COMPLETE_EPISODE_RECURRENT_SAC_DESIGN.md"
SAMPLER_REPORT = ROOT / "reports" / "E1_BALANCED_EPISODE_WINDOW_SAMPLER_AUDIT.json"
REPORT = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.json"
DATASET = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.npz"
INITIAL_STATE = ROOT / "reports" / "E1_BALANCED_COMPLETE_EPISODE_PHASE0.initial_state.pt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(config_path: Path) -> dict:
    for path in (REPORT, DATASET, INITIAL_STATE):
        if path.exists():
            raise FileExistsError(f"Phase 0 artifact already exists: {path}")
    sampler_report = json.loads(SAMPLER_REPORT.read_text(encoding="utf-8"))
    if not sampler_report["phase0_collection_authorized"]:
        raise RuntimeError("balanced sampler audit did not authorize Phase 0")

    started = time.perf_counter()
    config = V10EnvConfig.from_yaml(config_path)
    scenarios = pilot._training_scenarios()
    env = make_action_conditioned_complete_session_env(
        config,
        scheduler_seed=pilot.TRAIN_SCHEDULER_SEED,
        scenarios=scenarios,
        allowed_gaze_trials=pilot.TRAINING_GAZE_TRIALS,
    )
    learner = Stage1SACLearner(
        "recurrent",
        int(env.observation_space.shape[0]),
        int(env.action_space.shape[0]),
        seed=pilot.TRAIN_SEED,
        macro_gamma=env.macro_discount_gamma,
    )
    actor_before = pilot._parameter_snapshot(learner.actor)
    critics_before = pilot._parameter_snapshot(learner.critics)
    targets_before = pilot._parameter_snapshot(learner.target_critics)
    rows = []
    episode_arrays: list[dict[str, np.ndarray]] = []
    try:
        for episode_index in range(len(scenarios)):
            arrays, row = pilot._collect_training_episode(
                env, learner, episode_index=episode_index
            )
            rows.append(row)
            episode_arrays.append(arrays)
    finally:
        env.close()

    dataset_payload = {
        name: np.stack([arrays[name] for arrays in episode_arrays])
        for name in (
            "observations",
            "commanded_actions",
            "executed_actions",
            "rewards",
            "reward_components",
            "terminated",
            "truncated",
        )
    }
    dataset_payload.update(
        {
            "session_ids": np.asarray(
                [f"train-{index}" for index in range(len(rows))]
            ),
            "scenario_group_ids": np.asarray(
                [f"group-{row['scenario_group_id']}" for row in rows]
            ),
            "abilities": np.asarray([row["ability"] for row in rows]),
            "response_branches": np.asarray(
                [row["response_branch"] for row in rows]
            ),
            "task_group_ids": np.asarray(
                [row["scenario_group_id"] for row in rows], dtype=np.int64
            ),
        }
    )
    np.savez_compressed(DATASET, **dataset_payload)
    torch.save(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "observation_contract": OBSERVATION_CONTRACT_VERSION,
            "action_contract": ACTION_CONTRACT_VERSION,
            "learner": learner.state_dict(),
            "torch_rng_state_after_collection": torch.get_rng_state(),
            "network_updates": learner.update_count,
        },
        INITIAL_STATE,
    )

    rewards = dataset_payload["rewards"].astype(np.float64).reshape(-1)
    reward_mean = float(np.mean(rewards))
    reward_std = float(np.std(rewards))
    response_counts = {
        f"{ability:.2f}": int(
            sum(
                row["response_triggered"]
                for row in rows
                if row["ability"] == ability
                and row["response_branch"]
                == PatientResponseBranch.CHALLENGE_RESPONSIVE.value
            )
        )
        for ability in pilot.ABILITIES
    }
    persistent_count = int(
        sum(
            row["response_triggered"]
            for row in rows
            if row["response_branch"]
            == PatientResponseBranch.PERSISTENT_LOW.value
        )
    )
    stable_count = int(
        sum(
            row["response_triggered"]
            for row in rows
            if row["response_branch"] == PatientResponseBranch.STABLE.value
        )
    )
    action_coverage = {}
    for ability in pilot.ABILITIES:
        selected = np.concatenate(
            [
                arrays["commanded_actions"].reshape(-1)
                for arrays, row in zip(episode_arrays, rows, strict=True)
                if row["ability"] == ability
            ]
        )
        action_coverage[f"{ability:.2f}"] = {
            "sample_count": int(len(selected)),
            "minimum": float(np.min(selected)),
            "maximum": float(np.max(selected)),
            "mean": float(np.mean(selected)),
            "standard_deviation": float(np.std(selected)),
            "negative_count": int(np.sum(selected < 0.0)),
            "positive_count": int(np.sum(selected > 0.0)),
        }

    pairing = pilot._training_group_audit(rows)
    gates = {
        "configuration_identity": (
            CONFIGURATION_REVISION == "V10-R20260806-02"
            and OBSERVATION_CONTRACT_VERSION
            == "1.0-immediate-task-frame-observable"
        ),
        "sampler_audit_passed": bool(sampler_report["all_gates_passed"]),
        "all_72_complete_sessions_present": (
            len(rows) == 72
            and all(row["decision_count"] == 50 for row in rows)
            and all(row["physical_step_count"] == config.max_steps for row in rows)
        ),
        "all_nine_cases_in_each_task_group": bool(
            pairing["all_nine_case_groups_exact"]
        ),
        "all_sessions_finite_without_numerical_failure": all(
            row["finite"] and not row["numerical_failure"] for row in rows
        ),
        "zero_robot_force_limits": all(
            row["robot_force_limit_count"] == 0 for row in rows
        ),
        "responsive_recovery_present_for_every_ability": all(
            count >= 1 for count in response_counts.values()
        ),
        "persistent_and_stable_never_recover": (
            persistent_count == 0 and stable_count == 0
        ),
        "both_action_directions_present_for_every_ability": all(
            item["negative_count"] > 0 and item["positive_count"] > 0
            for item in action_coverage.values()
        ),
        "reward_scale_finite_and_nonzero": (
            np.isfinite(reward_mean)
            and np.isfinite(reward_std)
            and reward_std > 0.0
            and len(rewards) == 3600
        ),
        "zero_network_updates_and_exact_parameter_identity": (
            learner.update_count == 0
            and pilot._maximum_parameter_change(actor_before, learner.actor) == 0.0
            and pilot._maximum_parameter_change(critics_before, learner.critics)
            == 0.0
            and pilot._maximum_parameter_change(
                targets_before, learner.target_critics
            )
            == 0.0
        ),
    }
    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "runtime_seconds": float(time.perf_counter() - started),
        "scope": "balanced complete-episode Phase 0 frozen collection",
        "contract": str(CONTRACT.resolve()),
        "dataset": str(DATASET.resolve()),
        "initial_state": str(INITIAL_STATE.resolve()),
        "network_updates": learner.update_count,
        "episode_count": len(rows),
        "decision_count": int(sum(row["decision_count"] for row in rows)),
        "physical_step_count": int(
            sum(row["physical_step_count"] for row in rows)
        ),
        "frozen_raw_reward_sample_count": int(len(rewards)),
        "frozen_raw_reward_mean": reward_mean,
        "frozen_raw_reward_std": reward_std,
        "responsive_recovery_counts_by_ability": response_counts,
        "persistent_recovery_count": persistent_count,
        "stable_recovery_count": stable_count,
        "action_coverage_by_ability": action_coverage,
        "pairing": pairing,
        "episodes": rows,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "joint_training_authorized": bool(all(gates.values())),
        "artifact_hashes": {
            str(DATASET.resolve()): _sha256(DATASET),
            str(INITIAL_STATE.resolve()): _sha256(INITIAL_STATE),
        },
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                CONTRACT,
                SAMPLER_REPORT,
                ROOT / "src" / "v10_candidates" / "action_conditioned_patient.py",
                ROOT / "src" / "v10_candidates" / "action_conditioned_training.py",
                ROOT / "src" / "v10_candidates" / "balanced_recurrent_replay.py",
                ROOT / "src" / "v10_candidates" / "stage1_sac.py",
                ROOT / "scripts" / "train_action_conditioned_small_recurrent_sac_v10.py",
                Path(__file__),
            )
        },
    }
    REPORT.write_text(
        json.dumps(report, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "dataset": str(DATASET),
                "initial_state": str(INITIAL_STATE),
                "all_gates_passed": report["all_gates_passed"],
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "responsive_recovery_counts_by_ability": response_counts,
                "gates": gates,
            },
            indent=2,
        )
    )
    return report


def main() -> int:
    config_path = (ROOT / "configs" / "v10_default.yaml").resolve()
    report = run(config_path)
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
