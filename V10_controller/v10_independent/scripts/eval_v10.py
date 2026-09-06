"""Evaluate fixed, rule-AAN, and an exported SAC model on matched seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.env import V10AssistEnv
from v10_policy.controllers import FixedController, RuleAANController, SACController
from v10_policy.evaluation import evaluate_controllers
from v10_policy.inference import load_validated_sac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("metadata", type=Path)
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "v10_default.yaml",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[101])
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    model_config = args.model_config or args.model.with_name(
        args.model.stem + ".config.json"
    )
    config = (
        V10EnvConfig.from_json(model_config)
        if model_config.exists()
        else V10EnvConfig.from_yaml(args.config)
    )
    model, _ = load_validated_sac(
        model_path=args.model,
        metadata_path=args.metadata,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=model_config if model_config.exists() else None,
    )
    prototype = V10AssistEnv(config)
    controllers = [
        FixedController(prototype.action_contract.dimension),
        RuleAANController(prototype.action_contract),
        SACController(model),
    ]
    results = evaluate_controllers(
        lambda: V10AssistEnv(config),
        controllers,
        seeds=args.seeds,
        reset_options={"ability": 0.6, "attention_level": 0.8},
    )
    payload = [result.to_dict() for result in results]
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
