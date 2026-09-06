"""Run actual exported-model train/deploy parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ImpedanceParameters
from v10_bridge.observation_contract import ObservationScales
from v10_bridge.replay_vectors import REPLAY_VECTORS
from v10_env.config import V10EnvConfig
from v10_policy.inference import actual_model_parity, load_validated_sac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    config_path = args.config or args.model.with_name(
        args.model.stem + ".config.json"
    )
    if not config_path.exists():
        raise SystemExit(f"model config not found: {config_path}")
    config = V10EnvConfig.from_json(config_path)
    model, metadata = load_validated_sac(
        model_path=args.model,
        metadata_path=args.metadata,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    report = actual_model_parity(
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
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)
    if report["maximum_action_abs_difference"] > 1e-12:
        raise SystemExit(2)
if __name__ == "__main__":
    main()
