"""Train continuous SAC on complete behavior-tree patient sessions."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys

import torch
from stable_baselines3 import SAC


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    CONFIGURATION_REVISION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_policy.complete_session_sac import (
    CompleteSessionSACConfig,
    build_complete_session_sac,
    complete_session_training_scenarios,
    complete_session_validation_scenarios,
    evaluate_complete_session_controller,
    fixed_action_factory,
    learned_action_factory,
    paired_return_comparison,
    rule_action_factory,
)
from v10_policy.model_metadata import ModelMetadata


REPORT = ROOT / "reports" / "E1_COMPLETE_BEHAVIOR_TREE_SAC.json"
MODEL_BASE = ROOT / "reports" / "E1_COMPLETE_BEHAVIOR_TREE_SAC.model"
METADATA = ROOT / "reports" / "E1_COMPLETE_BEHAVIOR_TREE_SAC.metadata.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(
    config_path: Path,
    *,
    total_timesteps: int,
    verbose: int,
    evaluate_saved_model: bool = False,
) -> int:
    torch.set_num_threads(1)
    env_config = V10EnvConfig.from_yaml(config_path)
    training_config = CompleteSessionSACConfig(total_timesteps=total_timesteps)
    if evaluate_saved_model:
        if not MODEL_BASE.is_file():
            raise FileNotFoundError(f"saved SAC model not found: {MODEL_BASE}")
        model = SAC.load(str(MODEL_BASE), device="cpu")
    else:
        model, training_env = build_complete_session_sac(
            env_config,
            training_config,
            verbose=verbose,
        )
        try:
            model.learn(
                total_timesteps=training_config.total_timesteps,
                progress_bar=False,
            )
        finally:
            training_env.close()
        model.save(str(MODEL_BASE))

    validation_scenarios = complete_session_validation_scenarios()
    evaluation_seed = 2026080513
    learned = evaluate_complete_session_controller(
        env_config,
        name="learned_continuous_sac",
        action_factory=learned_action_factory(model),
        scheduler_seed=evaluation_seed,
        scenarios=validation_scenarios,
    )
    fixed = evaluate_complete_session_controller(
        env_config,
        name="fixed_impedance",
        action_factory=fixed_action_factory,
        scheduler_seed=evaluation_seed,
        scenarios=validation_scenarios,
    )
    rule = evaluate_complete_session_controller(
        env_config,
        name="rule_aan",
        action_factory=rule_action_factory,
        scheduler_seed=evaluation_seed,
        scenarios=validation_scenarios,
    )
    fixed_comparison = paired_return_comparison(learned, fixed)
    rule_comparison = paired_return_comparison(learned, rule)

    learned_summary = learned["summary"]
    gates = {
        "complete_training_coverage": len(complete_session_training_scenarios()) == 240,
        "all_four_patient_gaze_paths_in_training": len(
            {row.behavior_profile for row in complete_session_training_scenarios()}
        ) == 4,
        "held_out_task_and_gaze_roots": len(validation_scenarios) == 48,
        "no_numerical_failure": all(
            result["summary"]["numerical_failure_count"] == 0
            for result in (learned, fixed, rule)
        ),
        "learned_mean_return_above_fixed": fixed_comparison["mean_return_gain"] > 0.0,
        "learned_mean_return_above_rule": rule_comparison["mean_return_gain"] > 0.0,
    }
    passed = bool(all(gates.values()))

    model_path = MODEL_BASE
    metadata = ModelMetadata.create(
        model_path=model_path,
        config=asdict(env_config),
        observation_contract_version=OBSERVATION_CONTRACT_VERSION,
        observation_profile=env_config.observation_profile,
        action_contract_version=ACTION_CONTRACT_VERSION,
        action_profile=env_config.action_profile,
    ).to_dict()
    metadata.update(
        {
            "project": "V10",
            "configuration_revision": CONFIGURATION_REVISION,
            "training_seed": training_config.seed,
            "scheduler_seed": training_config.scheduler_seed,
            "training_status": "validation_passed" if passed else "diagnostic_only_failed_validation",
        }
    )
    METADATA.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )

    report = {
        "project": "V10",
        "configuration_revision": CONFIGURATION_REVISION,
        "observation_contract": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": env_config.observation_profile,
        "action_contract": ACTION_CONTRACT_VERSION,
        "action_profile": env_config.action_profile,
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "continuous SAC interacting with complete behavior-tree patient sessions",
        "training": {
            **training_config.to_dict(),
            "episode_decisions": 50,
            "physical_steps_per_decision": 25,
            "training_scenario_count": len(complete_session_training_scenarios()),
            "coverage_epochs": training_config.total_timesteps
            / (50 * len(complete_session_training_scenarios())),
            "macro_discount_gamma": env_config.reward_discount_gamma ** 25,
            "replay_prefill_steps": 0,
            "critic_pretraining_steps": 0,
            "actor_pretraining_steps": 0,
            "evaluation_loaded_saved_model": evaluate_saved_model,
        },
        "validation": {
            "scenario_count": len(validation_scenarios),
            "gaze_trials": list(range(48, 56)),
            "learned": learned,
            "fixed": fixed,
            "rule": rule,
            "learned_vs_fixed": fixed_comparison,
            "learned_vs_rule": rule_comparison,
        },
        "gates": gates,
        "all_gates_passed": passed,
        "decision": (
            "eligible for the next closed-loop evaluation"
            if passed
            else "stop before further training or mechanism changes"
        ),
        "model": str(model_path),
        "model_status": metadata["training_status"],
        "source_hashes": {
            str(path.resolve()): _sha256(path)
            for path in (
                config_path,
                ROOT / "src" / "v10_policy" / "complete_session.py",
                ROOT / "src" / "v10_policy" / "complete_session_sac.py",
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
                "all_gates_passed": passed,
                "learned_mean_return": learned_summary["episode_return"],
                "fixed_mean_return": fixed["summary"]["episode_return"],
                "rule_mean_return": rule["summary"]["episode_return"],
                "learned_executed_boundary_fraction": learned_summary[
                    "executed_boundary_fraction"
                ],
                "model_status": metadata["training_status"],
            },
            indent=2,
        )
    )
    return 0 if passed else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--evaluate-saved-model", action="store_true")
    args = parser.parse_args()
    return run(
        args.config.resolve(),
        total_timesteps=args.total_timesteps,
        verbose=args.verbose,
        evaluate_saved_model=args.evaluate_saved_model,
    )


if __name__ == "__main__":
    raise SystemExit(main())
