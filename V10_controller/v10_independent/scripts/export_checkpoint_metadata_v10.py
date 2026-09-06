"""Create hash-bound metadata for an internal SAC checkpoint."""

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
from v10_env.config import V10EnvConfig
from v10_policy.model_metadata import ModelMetadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    config_mapping = json.loads(args.config.read_text(encoding="utf-8"))
    config = V10EnvConfig.from_json(args.config)
    metadata = ModelMetadata.create(
        model_path=args.model,
        config=config_mapping,
        observation_contract_version=OBSERVATION_CONTRACT_VERSION,
        observation_profile=config.observation_profile,
        action_contract_version=ACTION_CONTRACT_VERSION,
        action_profile=config.action_profile,
    )
    args.output.write_text(
        json.dumps(metadata.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(args.output)


if __name__ == "__main__":
    main()
