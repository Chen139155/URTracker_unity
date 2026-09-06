"""Train a V10 SAC model with versioned environment contracts."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_policy.training import SACTrainingConfig, train_sac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument("--timesteps", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help=(
            "SAC discount factor. When provided, the same value is recorded "
            "in the environment configuration used for evaluation."
        ),
    )
    parser.add_argument(
        "--training-data-seed",
        type=int,
        default=None,
        help=(
            "Seed for replay-prefill physics and the online patient/task "
            "episode sequence; defaults to --seed."
        ),
    )
    parser.add_argument("--episode-seconds", type=float, default=None)
    parser.add_argument(
        "--observation-profile",
        choices=(
            "multimodal_v1",
            "mechanical_v1",
            "multimodal_v2",
            "mechanical_v2",
            "multimodal_v3",
            "mechanical_v3",
            "multimodal_v4",
            "mechanical_v4",
            "multimodal_direct_v1",
            "mechanical_direct_v1",
            "multimodal_patient_support_v1",
            "mechanical_patient_support_v1",
            "multimodal_patient_response_v1",
            "mechanical_patient_response_v1",
            "multimodal_patient_response_gaze_history_v1",
            "compact_tracking_force_gaze_history_applied_k",
            "tracking_vector_force_gaze_history_applied_k",
            "global_target_task_local_motion_force_gaze_history_applied_k",
        ),
        default=None,
    )
    parser.add_argument(
        "--action-profile",
        choices=(
            "kd_v1",
            "kd_fixed_inertia_v1",
            "k_damping_coupled_fixed_inertia_v1",
            "k_coupled_d_fixed_m_dk_m080_p100",
            "kdm_experimental_v1",
        ),
        default=None,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments" / "E1_training" / "smoke",
    )
    parser.add_argument("--model-name", default="v10_sac_smoke")
    parser.add_argument(
        "--training-profile",
        choices=(
            "default",
            "faster_low_entropy",
            "intensive_low_entropy",
            "fixed_minimum_entropy",
            "structured_prefill_sac",
            "paired_branch_prefill_sac",
        ),
        default="default",
    )
    parser.add_argument(
        "--replay-prefill-steps",
        type=int,
        default=None,
        help=(
            "Structured replay transitions collected equally from fixed "
            "impedance and stratified constant K, K/D, or K/D/M "
            "residuals with limited boundary exposure."
        ),
    )
    parser.add_argument(
        "--replay-prefill-settling-seconds",
        type=float,
        default=None,
        help=(
            "Discard this initial duration from each constant-residual "
            "rollout so replay contains the resulting physical response."
        ),
    )
    parser.add_argument(
        "--replay-branch-checkpoint-seconds",
        type=float,
        default=None,
        help=(
            "Warm-up duration before cloning each matched paired-branch "
            "state. Use at least the longest policy-history window."
        ),
    )
    parser.add_argument(
        "--replay-branch-horizon-seconds",
        type=float,
        default=None,
        help="Physical response duration retained for every paired action branch.",
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    config = V10EnvConfig.from_yaml(args.config)
    if args.episode_seconds is not None:
        config = replace(config, episode_seconds=args.episode_seconds)
    if args.observation_profile is not None:
        config = replace(
            config, observation_profile=args.observation_profile
        )
    if args.action_profile is not None:
        config = replace(config, action_profile=args.action_profile)
    training_config = SACTrainingConfig.from_profile(
        args.training_profile
    )
    if args.gamma is not None:
        training_config = replace(training_config, gamma=args.gamma)
        config = replace(config, reward_discount_gamma=args.gamma)
    if args.replay_prefill_steps is not None:
        training_config = replace(
            training_config,
            replay_prefill_steps=args.replay_prefill_steps,
        )
    if args.replay_prefill_settling_seconds is not None:
        training_config = replace(
            training_config,
            replay_prefill_settling_seconds=(
                args.replay_prefill_settling_seconds
            ),
        )
    if args.replay_branch_checkpoint_seconds is not None:
        training_config = replace(
            training_config,
            replay_branch_checkpoint_seconds=(
                args.replay_branch_checkpoint_seconds
            ),
        )
    if args.replay_branch_horizon_seconds is not None:
        training_config = replace(
            training_config,
            replay_branch_horizon_seconds=args.replay_branch_horizon_seconds,
        )
    result = train_sac(
        env_config=config,
        total_timesteps=args.timesteps,
        seed=args.seed,
        training_data_seed=args.training_data_seed,
        output_directory=args.output,
        model_name=args.model_name,
        training_config=training_config,
        verbose=0 if args.quiet else 1,
    )
    print(result.model_path)
    print(result.metadata_path)
    if result.replay_prefill_report_path is not None:
        print(result.replay_prefill_report_path)


if __name__ == "__main__":
    main()
