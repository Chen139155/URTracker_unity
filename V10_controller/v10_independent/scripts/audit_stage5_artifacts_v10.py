"""Verify registered Stage 5 artifacts and exported-model deployment parity."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ImpedanceParameters
from v10_bridge.observation_contract import ObservationScales
from v10_bridge.replay_vectors import REPLAY_VECTORS
from v10_env.config import V10EnvConfig
from v10_policy.inference import actual_model_parity, load_validated_sac


def _monitor_steps(path: Path) -> int:
    with path.open("r", encoding="utf-8") as handle:
        lines = (line for line in handle if not line.startswith("#"))
        return sum(int(row["l"]) for row in csv.DictReader(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "E1_training"
            / "stage5"
            / "experiment_manifest.json"
        ),
    )
    parser.add_argument("--output", default="stage5_artifact_audit.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage_directory = args.manifest.parent
    records: list[dict[str, Any]] = []
    failures: list[str] = []

    for condition, condition_spec in manifest["conditions"].items():
        for seed in manifest["training"]["training_seeds"]:
            directory = stage_directory / condition / f"seed_{seed}"
            name = f"v10_{condition}_seed{seed}"
            paths = {
                "model": directory / f"{name}.zip",
                "metadata": directory / f"{name}.metadata.json",
                "config": directory / f"{name}.config.json",
                "training": directory / f"{name}.training.json",
                "replay_buffer": directory / f"{name}.replay_buffer.pkl",
                "monitor": directory / "monitor.csv",
                "checkpoint_5000": (
                    directory / "checkpoints" / f"{name}_5000_steps.zip"
                ),
                "checkpoint_10000": (
                    directory / "checkpoints" / f"{name}_10000_steps.zip"
                ),
            }
            if int(condition_spec["replay_prefill_steps"]) > 0:
                paths["replay_prefill"] = (
                    directory / f"{name}.replay_prefill.json"
                )
            missing = [
                label for label, path in paths.items() if not path.exists()
            ]
            record: dict[str, Any] = {
                "condition": condition,
                "training_seed": int(seed),
                "missing_artifacts": missing,
            }
            if missing:
                failures.append(
                    f"{condition}/seed_{seed}: missing {', '.join(missing)}"
                )
                records.append(record)
                continue

            config = V10EnvConfig.from_json(paths["config"])
            model, metadata = load_validated_sac(
                model_path=paths["model"],
                metadata_path=paths["metadata"],
                expected_observation_profile=condition_spec[
                    "observation_profile"
                ],
                expected_action_profile=condition_spec["action_profile"],
                config_path=paths["config"],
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
                    **vars(config.observation_scales)
                ),
            )
            monitor_steps = _monitor_steps(paths["monitor"])
            training = json.loads(paths["training"].read_text(encoding="utf-8"))
            record.update(
                {
                    "monitor_environment_steps": monitor_steps,
                    "registered_environment_steps": int(
                        manifest["training"]["timesteps"]
                    ),
                    "training_profile_matches": (
                        float(training["learning_rate"]) == 0.0005
                        and int(training["batch_size"]) == 128
                        and int(training["gradient_steps"]) == 4
                        and float(training["ent_coef"]) == 0.01
                        and float(training["target_entropy"]) == -1.0
                        and int(training["replay_prefill_steps"])
                        == int(condition_spec["replay_prefill_steps"])
                    ),
                    "observation_contract_version": metadata[
                        "observation_contract_version"
                    ],
                    "action_contract_version": metadata[
                        "action_contract_version"
                    ],
                    "maximum_observation_abs_difference": parity[
                        "maximum_observation_abs_difference"
                    ],
                    "maximum_action_abs_difference": parity[
                        "maximum_action_abs_difference"
                    ],
                }
            )
            if "replay_prefill" in paths:
                prefill = json.loads(
                    paths["replay_prefill"].read_text(encoding="utf-8")
                )
                source_counts = list(prefill["source_counts"].values())
                record["replay_prefill"] = {
                    "added_steps": int(prefill["added_steps"]),
                    "all_sources_present": set(prefill["source_counts"])
                    == {"fixed", "rule_aan", "constant_grid"},
                    "source_count_spread": max(source_counts)
                    - min(source_counts),
                    "all_scenarios_present": len(
                        [
                            count
                            for count in prefill["scenario_counts"].values()
                            if int(count) > 0
                        ]
                    )
                    == 7,
                    "constant_residual_action_count": len(
                        prefill["constant_residual_counts"]
                    ),
                }

            if monitor_steps != int(manifest["training"]["timesteps"]):
                failures.append(
                    f"{condition}/seed_{seed}: monitor has {monitor_steps} steps"
                )
            if not record["training_profile_matches"]:
                failures.append(
                    f"{condition}/seed_{seed}: training profile mismatch"
                )
            if (
                float(parity["maximum_observation_abs_difference"]) > 1e-12
                or float(parity["maximum_action_abs_difference"]) > 1e-12
            ):
                failures.append(
                    f"{condition}/seed_{seed}: train/deploy parity mismatch"
                )
            prefill_record = record.get("replay_prefill")
            if prefill_record and not (
                prefill_record["added_steps"]
                == int(condition_spec["replay_prefill_steps"])
                and prefill_record["all_sources_present"]
                and prefill_record["source_count_spread"] <= 1
                and prefill_record["all_scenarios_present"]
                and prefill_record["constant_residual_action_count"] >= 5
            ):
                failures.append(
                    f"{condition}/seed_{seed}: replay prefill imbalance"
                )
            records.append(record)

    report = {
        "manifest": str(args.manifest),
        "expected_run_count": (
            len(manifest["conditions"])
            * len(manifest["training"]["training_seeds"])
        ),
        "audited_run_count": len(records),
        "all_checks_passed": not failures,
        "failures": failures,
        "runs": records,
    }
    output = stage_directory / args.output
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
