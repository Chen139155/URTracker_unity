"""Frozen complete-session validation for the diverse matched-history policy."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_diverse_matched_history_branch_sac_v10 as diverse  # noqa: E402
import train_single_low_ability_continuing_segment_sac_v10 as current  # noqa: E402
from v10_candidates.stage1_sac import Stage1SACLearner  # noqa: E402
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


REPORT = ROOT / "reports" / "E1_DK120_DIVERSE_MATCHED_POLICY_COMPLETE_VALIDATION.json"


def _hash_state(state: dict[str, Any]) -> str:
    return diverse.matched._tensor_state_sha256(state)


def run() -> dict[str, Any]:
    required = (diverse.MODEL, diverse.REPORT, current.REPORT)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"required artifacts are missing: {missing}")
    if REPORT.exists():
        raise FileExistsError("complete validation report already exists")
    config = V10EnvConfig.from_yaml(diverse.matched.CONFIG)
    source = json.loads(current.REPORT.read_text(encoding="utf-8"))
    payload = torch.load(diverse.MODEL, map_location="cpu", weights_only=False)
    state = payload["learner"]
    probe = current._make_env(
        config,
        scheduler_seed=current.VALIDATION_SEED,
        scenarios=diverse.matched.finite.prior._validation_scenarios(),
        allowed_gaze_trials=current.VALIDATION_GAZE_SOURCES,
    )
    observation_dim = int(probe.observation_space.shape[0])
    action_dim = int(probe.action_space.shape[0])
    probe.close()
    learner = Stage1SACLearner(
        "recurrent",
        observation_dim,
        action_dim,
        seed=diverse.matched.TRAIN_SEED,
        macro_gamma=config.reward_discount_gamma_per_decision,
        critic_head_activation=state["critic_head_activation"],
        critic_value_mean=state["critic_value_mean"],
        critic_value_scale=state["critic_value_scale"],
    )
    learner.actor.load_state_dict(state["actor"])
    learner.critics.load_state_dict(state["critics"])
    learner.target_critics.load_state_dict(state["target_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    learner.update_count = int(state["update_count"])
    before_hash = _hash_state(learner.state_dict())
    candidate = current._evaluate(config, learner)
    after_hash = _hash_state(learner.state_dict())
    baseline = source["trained_validation"]
    paired_return_changes = [
        float(new["episode_return"] - old["episode_return"])
        for new, old in zip(candidate["episodes"], baseline["episodes"], strict=True)
    ]
    gates = {
        "both_complete_session_returns_improved": all(
            value > 0.0 for value in paired_return_changes
        ),
        "mean_return_improved": candidate["summary"]["mean_return"]
        > baseline["summary"]["mean_return"],
        "mean_robot_force_reduced": candidate["summary"]["mean_robot_force_n"]
        < baseline["summary"]["mean_robot_force_n"],
        "mean_tracking_within_20mm": candidate["summary"]["mean_tracking_error_m"]
        <= 0.020,
        "zero_robot_force_limits": all(
            episode["robot_force_limit_count"] == 0
            for episode in candidate["episodes"]
        ),
        "zero_network_updates": before_hash == after_hash,
    }
    assert_patient_specific_primary_gates(gates)
    report = {
        "project": "V10",
        "configuration_revision": current.CONFIGURATION_REVISION,
        "observation_contract": current.OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract": current.ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "frozen two-session complete validation of diverse matched policy",
        "network_updates": 0,
        "random_seeds": {
            "policy_training_seed": diverse.matched.TRAIN_SEED,
            "validation_scheduler_seed": current.VALIDATION_SEED,
            "validation_gaze_sources": sorted(current.VALIDATION_GAZE_SOURCES),
        },
        "baseline": baseline,
        "candidate": candidate,
        "paired_return_changes": paired_return_changes,
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "source_model_hash_before": before_hash,
        "source_model_hash_after": after_hash,
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "report": str(REPORT),
                "baseline_summary": baseline["summary"],
                "candidate_summary": candidate["summary"],
                "paired_return_changes": paired_return_changes,
                "gates": gates,
                "all_gates_passed": report["all_gates_passed"],
            },
            indent=2,
        )
    )
    return report


if __name__ == "__main__":
    run()
