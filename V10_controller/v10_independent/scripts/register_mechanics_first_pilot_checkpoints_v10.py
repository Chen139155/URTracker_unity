"""Create contract metadata for registered 5,000-step pilot checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.model_metadata import ModelMetadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "E1_training"
            / "mechanics_first_pilot"
            / "experiment_manifest.json"
        ),
    )
    args = parser.parse_args()
    pilot_root = args.manifest.parent
    manifest = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )
    outputs: list[str] = []
    for condition, condition_config in manifest["conditions"].items():
        for seed in manifest["training"]["training_seeds"]:
            directory = pilot_root / condition / f"seed_{seed}"
            final_name = f"v10_{condition}_seed{seed}"
            config_path = directory / f"{final_name}.config.json"
            config_mapping = json.loads(
                config_path.read_text(encoding="utf-8")
            )
            for checkpoint_steps in manifest["training"][
                "diagnostic_checkpoint_steps"
            ]:
                checkpoint_name = (
                    f"{final_name}_{checkpoint_steps}_steps"
                )
                checkpoint_path = (
                    directory
                    / "checkpoints"
                    / f"{checkpoint_name}.zip"
                )
                metadata = ModelMetadata.create(
                    model_path=checkpoint_path,
                    config=config_mapping,
                    observation_contract_version=(
                        OBSERVATION_CONTRACT_VERSION
                    ),
                    observation_profile=(
                        condition_config["observation_profile"]
                    ),
                    action_contract_version=ACTION_CONTRACT_VERSION,
                    action_profile=condition_config["action_profile"],
                )
                metadata_path = (
                    directory
                    / "checkpoints"
                    / f"{checkpoint_name}.metadata.json"
                )
                metadata_path.write_text(
                    json.dumps(
                        metadata.to_dict(),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                outputs.append(str(metadata_path))
    print("\n".join(outputs))


if __name__ == "__main__":
    main()
