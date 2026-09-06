"""Train the registered 1.5-second supervisory SAC candidate."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_policy.macro_training import train_macro_sac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", "--config-json", dest="config", type=Path, required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--timesteps", type=int, required=True)
    parser.add_argument("--groups-per-scenario", type=int, required=True)
    parser.add_argument("--policy-seed", type=int, default=47)
    parser.add_argument("--training-data-seed", type=int, default=3106)
    parser.add_argument(
        "--observation-profile",
        choices=(
            "multimodal_patient_response_gaze_history_v1",
            "mechanical_patient_response_v1",
        ),
        default=None,
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    if args.config.suffix.lower() in {".yaml", ".yml"}:
        config = V10EnvConfig.from_yaml(args.config)
    else:
        config = V10EnvConfig.from_json(args.config)
    config = replace(
        config,
        episode_seconds=24.0,
        reward_action_smoothness_weight=0.0,
        action_profile="k_coupled_d_fixed_m_dk_m080_p100",
    )
    if args.observation_profile is not None:
        config = replace(config, observation_profile=args.observation_profile)
    result = train_macro_sac(
        config=config,
        total_macro_timesteps=args.timesteps,
        groups_per_scenario=args.groups_per_scenario,
        policy_seed=args.policy_seed,
        training_data_seed=args.training_data_seed,
        output_directory=args.output,
        model_name=args.model_name,
        verbose=1 if args.verbose else 0,
    )
    print(result.model_path)


if __name__ == "__main__":
    main()
