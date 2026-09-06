"""End-to-end V10 smoke pipeline: train, parity, and matched evaluation."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from stable_baselines3.common.env_checker import check_env


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ImpedanceParameters
from v10_bridge.observation_contract import ObservationScales
from v10_bridge.replay_vectors import REPLAY_VECTORS
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import FixedController, RuleAANController, SACController
from v10_policy.evaluation import evaluate_controllers
from v10_policy.inference import actual_model_parity, load_validated_sac
from v10_policy.training import train_sac


def main() -> None:
    output = ROOT / "experiments" / "E1_training" / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    base_config = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    smoke_config = replace(base_config, episode_seconds=5.0)

    check_env(V10AssistEnv(smoke_config, seed=42), warn=True)
    training = train_sac(
        env_config=smoke_config,
        total_timesteps=3000,
        seed=42,
        output_directory=output,
        model_name="v10_sac_smoke",
        verbose=1,
    )
    model, metadata = load_validated_sac(
        model_path=training.model_path,
        metadata_path=training.metadata_path,
        expected_observation_profile=smoke_config.observation_profile,
        expected_action_profile=smoke_config.action_profile,
        config_path=training.model_path.with_name(
            training.model_path.stem + ".config.json"
        ),
    )
    parity = actual_model_parity(
        model=model,
        raw_observations=REPLAY_VECTORS,
        observation_profile=metadata["observation_profile"],
        action_profile=metadata["action_profile"],
        base_parameters=ImpedanceParameters(
            k=np.full(2, 600.0),
            d=np.full(2, 225.0),
            m=np.full(2, 100.0),
        ),
        observation_scales=ObservationScales(
            **vars(smoke_config.observation_scales)
        ),
    )
    prototype = V10AssistEnv(smoke_config)
    metrics = evaluate_controllers(
        lambda: V10AssistEnv(smoke_config),
        [
            FixedController(prototype.action_contract.dimension),
            RuleAANController(prototype.action_contract),
            SACController(model),
        ],
        seeds=[101, 102],
        reset_options={"ability": 0.6, "attention_level": 0.8},
    )
    report = {
        "scope": "smoke_only_not_final_evidence",
        "training": {
            "timesteps": training.total_timesteps,
            "seed": training.seed,
            "model_path": str(training.model_path),
            "metadata_path": str(training.metadata_path),
        },
        "parity": parity,
        "evaluation": [metric.to_dict() for metric in metrics],
    }
    report_path = output / "smoke_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(report_path)
    if parity["maximum_action_abs_difference"] > 1e-12:
        raise SystemExit("actual-model parity failed")
    if any(metric.numerical_failure for metric in metrics):
        raise SystemExit("numerical failure occurred during smoke evaluation")


if __name__ == "__main__":
    main()
