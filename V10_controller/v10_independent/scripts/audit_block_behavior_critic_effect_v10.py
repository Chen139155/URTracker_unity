"""Train and audit one Critic seed on frozen 0.5 s action blocks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit_frozen_behavior_critic_effect_v10 import audit


ROOT = Path(__file__).resolve().parents[1]
MICRO_GAMMA = 0.99
OUTER_STEPS_PER_BLOCK = 25
MACRO_GAMMA = MICRO_GAMMA**OUTER_STEPS_PER_BLOCK


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs" / "v10_default.yaml"
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=(
            ROOT / "reports" / "E1_BEHAVIOR_PATIENT_REPLAY_TRAIN_BLOCK_0P5S.npz"
        ),
    )
    parser.add_argument(
        "--validation",
        type=Path,
        default=(
            ROOT
            / "reports"
            / "E1_BEHAVIOR_PATIENT_REPLAY_VALIDATION_BLOCK_0P5S.npz"
        ),
    )
    parser.add_argument("--seed", type=int, default=4701)
    parser.add_argument("--gradient-steps", type=int, default=150)
    parser.add_argument(
        "--output",
        type=Path,
        default=(
            ROOT / "reports" / "E1_BLOCK_BEHAVIOR_CRITIC_EFFECT_SEED4701.json"
        ),
    )
    args = parser.parse_args()
    if args.gradient_steps <= 0:
        raise ValueError("gradient steps must be positive")
    if args.output.exists() or args.output.with_suffix(".critic_model.zip").exists():
        raise FileExistsError(f"block Critic artifact already exists: {args.output}")

    report = audit(
        config_path=args.config,
        train_path=args.train,
        validation_path=args.validation,
        output_path=args.output,
        seed=args.seed,
        gradient_steps=args.gradient_steps,
        return_discount_gamma=MACRO_GAMMA,
        contract_path=(
            ROOT / "docs" / "V10_FROZEN_BEHAVIOR_BLOCK_CRITIC_EFFECT_CONTRACT.md"
        ),
        scope="frozen_behavior_0p5s_block_twin_critic_effect_audit",
        temporal_contract="held_target_0p5s_gamma099_v1",
        entry_script_path=Path(__file__),
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "all_gates_passed": report["all_gates_passed"],
                "gates": report["gates"],
                "final_validation": report["final_validation"]["aggregate"],
                "grid_landscape": report["validation_grid_landscape"],
            },
            indent=2,
        )
    )
    raise SystemExit(0 if report["all_gates_passed"] else 2)


if __name__ == "__main__":
    main()
