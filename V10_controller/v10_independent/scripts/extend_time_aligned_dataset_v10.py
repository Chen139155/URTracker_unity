"""Append missing independent groups to time-aligned paired datasets."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (  # noqa: E402
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_env.config import V10EnvConfig  # noqa: E402
from v10_policy.model_metadata import sha256_file  # noqa: E402
from v10_policy.paired_critic_pretraining import (  # noqa: E402
    collect_paired_response_dataset,
    concatenate_paired_response_datasets,
    load_paired_response_dataset,
    save_paired_response_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--existing-train", type=Path, required=True)
    parser.add_argument("--existing-validation", type=Path, required=True)
    parser.add_argument("--output-train", type=Path, required=True)
    parser.add_argument("--output-validation", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-additional-groups", type=int, default=5)
    parser.add_argument("--validation-additional-groups", type=int, default=8)
    args = parser.parse_args()

    config_path = ROOT / "configs" / "v10_default.yaml"
    config_mapping = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = replace(
        V10EnvConfig.from_yaml(config_path),
        episode_seconds=24.0,
        observation_profile="multimodal_patient_response_gaze_history_v1",
        action_profile="k_coupled_d_fixed_m_dk_m080_p100",
        reward_action_smoothness_weight=0.0,
    )
    existing_train = load_paired_response_dataset(args.existing_train)
    existing_validation = load_paired_response_dataset(
        args.existing_validation
    )
    train_group_offset = int(existing_train.group_indices.max()) + 1
    validation_group_offset = (
        int(existing_validation.group_indices.max()) + 1
    )
    added_train = collect_paired_response_dataset(
        config=config,
        groups_per_scenario=args.train_additional_groups,
        group_index_offset=train_group_offset,
        seed=7101,
    )
    merged_train = concatenate_paired_response_datasets(
        existing_train,
        added_train,
    )
    save_paired_response_dataset(merged_train, args.output_train)

    added_validation = collect_paired_response_dataset(
        config=config,
        groups_per_scenario=args.validation_additional_groups,
        group_index_offset=validation_group_offset,
        seed=8101,
    )
    merged_validation = concatenate_paired_response_datasets(
        existing_validation,
        added_validation,
    )
    save_paired_response_dataset(merged_validation, args.output_validation)

    report = {
        "scope": "time_aligned_paired_dataset_group_extension",
        "project": "V10",
        "config_revision": config_mapping["version"],
        "config_sha256": sha256_file(config_path),
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "observation_profile": config.observation_profile,
        "action_contract_version": ACTION_CONTRACT_VERSION,
        "action_profile": config.action_profile,
        "train_seed_family": 7101,
        "validation_seed_family": 8101,
        "existing_train_groups": train_group_offset,
        "added_train_groups": args.train_additional_groups,
        "total_train_groups": len(set(merged_train.group_indices.tolist())),
        "existing_validation_groups": validation_group_offset,
        "added_validation_groups": args.validation_additional_groups,
        "total_validation_groups": len(
            set(merged_validation.group_indices.tolist())
        ),
        "train_samples": merged_train.sample_count,
        "validation_samples": merged_validation.sample_count,
        "train_dataset": str(args.output_train.resolve()),
        "train_dataset_sha256": sha256_file(args.output_train),
        "validation_dataset": str(args.output_validation.resolve()),
        "validation_dataset_sha256": sha256_file(args.output_validation),
        "online_sac_steps": 0,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.manifest)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
