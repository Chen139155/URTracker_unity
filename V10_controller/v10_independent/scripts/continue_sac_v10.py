"""Continue a validated V10 SAC run without overwriting its source artifacts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.inference import load_validated_sac
from v10_policy.model_metadata import ModelMetadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-directory", type=Path, required=True)
    parser.add_argument("--source-model-name", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--output-model-name", required=True)
    parser.add_argument("--additional-timesteps", type=int, required=True)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    if args.additional_timesteps <= 0:
        raise ValueError("additional timesteps must be positive")
    output = args.output_directory
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"continuation output directory is not empty: {output}"
        )

    source_base = args.source_directory / args.source_model_name
    source_model_path = source_base.with_suffix(".zip")
    source_metadata_path = source_base.with_suffix(".metadata.json")
    source_config_path = source_base.with_suffix(".config.json")
    source_training_path = source_base.with_suffix(".training.json")
    source_replay_path = source_base.with_suffix(".replay_buffer.pkl")
    for path in (
        source_model_path,
        source_metadata_path,
        source_config_path,
        source_training_path,
        source_replay_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)

    config = V10EnvConfig.from_json(source_config_path)
    model, source_metadata = load_validated_sac(
        model_path=source_model_path,
        metadata_path=source_metadata_path,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=source_config_path,
    )
    source_training = json.loads(
        source_training_path.read_text(encoding="utf-8")
    )
    if abs(float(source_training["gamma"]) - config.reward_discount_gamma) > 1e-12:
        raise ValueError("source SAC gamma and environment discount differ")
    starting_timesteps = int(model.num_timesteps)
    if starting_timesteps <= 0:
        raise ValueError("source model does not record completed timesteps")

    output.mkdir(parents=True, exist_ok=True)
    monitor_path = output / "monitor.csv"
    environment = Monitor(
        V10AssistEnv(config),
        filename=str(monitor_path),
        info_keywords=(
            "r_tracking",
            "r_robot_contribution",
            "r_action_smoothness",
            "assistance_need_score",
            "episode_initial_ability",
            "episode_initial_engagement_level",
            "episode_initial_attention_level",
            "trajectory_period_seconds",
            "initial_phase_rad",
        ),
    )
    model.set_env(environment)
    model.load_replay_buffer(str(source_replay_path))
    if model.replay_buffer is None or model.replay_buffer.size() == 0:
        raise RuntimeError("source replay buffer did not load")
    training_data_seed = int(source_training["training_data_seed"])
    model.get_env().seed(training_data_seed)

    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    callback = CheckpointCallback(
        save_freq=max(5_000, args.additional_timesteps),
        save_path=str(checkpoints),
        name_prefix=args.output_model_name,
        save_replay_buffer=True,
        save_vecnormalize=False,
    )
    model.learn(
        total_timesteps=args.additional_timesteps,
        reset_num_timesteps=False,
        progress_bar=False,
        callback=callback,
    )

    output_base = output / args.output_model_name
    model.save(str(output_base))
    model.save_replay_buffer(str(output_base.with_suffix(".replay_buffer.pkl")))
    output_model_path = output_base.with_suffix(".zip")
    config_mapping = asdict(config)
    output_base.with_suffix(".config.json").write_text(
        json.dumps(config_mapping, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    metadata = ModelMetadata.create(
        model_path=output_model_path,
        config=config_mapping,
        observation_contract_version=OBSERVATION_CONTRACT_VERSION,
        observation_profile=config.observation_profile,
        action_contract_version=ACTION_CONTRACT_VERSION,
        action_profile=config.action_profile,
    )
    output_base.with_suffix(".metadata.json").write_text(
        json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    continuation = {
        **source_training,
        "continued_from": str(source_model_path.resolve()),
        "continued_from_model_sha256": source_metadata["model_sha256"],
        "starting_timesteps": starting_timesteps,
        "additional_timesteps": args.additional_timesteps,
        "total_timesteps": int(model.num_timesteps),
        "loaded_replay_buffer_size": int(model.replay_buffer.size()),
    }
    output_base.with_suffix(".training.json").write_text(
        json.dumps(continuation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    environment.close()
    print(output_model_path)


if __name__ == "__main__":
    main()
