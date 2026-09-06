"""Probe a V4 policy along physically consistent assistance-state paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.observation_contract import (
    ObservationContract,
    ObservationProfile,
)
from v10_env.config import V10EnvConfig
from v10_policy.inference import load_validated_sac


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--output-name",
        default="consistent_assistance_response.json",
    )
    args = parser.parse_args()

    model_path = args.directory / f"{args.model_name}.zip"
    metadata_path = args.directory / f"{args.model_name}.metadata.json"
    config_path = args.directory / f"{args.model_name}.config.json"
    config = V10EnvConfig.from_json(config_path)
    if config.observation_profile not in ("mechanical_v4", "multimodal_v4"):
        raise ValueError("consistent assistance probe requires a V4 profile")
    model, _ = load_validated_sac(
        model_path=model_path,
        metadata_path=metadata_path,
        expected_observation_profile=config.observation_profile,
        expected_action_profile=config.action_profile,
        config_path=config_path,
    )
    observation_contract = ObservationContract(
        ObservationProfile(config.observation_profile)
    )
    action_contract = ActionContract(config.action_profile)
    order = observation_contract.order
    baseline_values = {
        "e_m_norm": 0.30,
        "e_c_norm": 0.15,
        "e_norm": 0.30,
        "rho": 0.50,
        "d_e_norm": 0.00,
        "is_active": 1.00,
        "f_motion_norm": 0.05,
        "f_correction_norm": 0.05,
        "e_bar_norm": 0.30,
        "patient_task_support_norm": 0.40,
        "robot_task_support_norm": 0.10,
        "assistance_need_norm": 0.40,
        "assistance_gap_norm": (
            0.40
            - 0.10
            / config.mechanical_capable_patient_task_force_reference_n
        ),
    }
    baseline = np.asarray(
        [baseline_values[name] for name in order],
        dtype=np.float32,
    )

    need_index = order.index("assistance_need_norm")
    robot_index = order.index("robot_task_support_norm")
    gap_index = order.index("assistance_gap_norm")
    reference_n = (
        config.mechanical_capable_patient_task_force_reference_n
    )
    support_scale_n = config.observation_scales.task_support_n
    rows: list[dict[str, object]] = []

    fixed_robot_support_n = 0.10
    for need in np.linspace(0.0, 1.0, 21):
        observation = baseline.copy()
        observation[need_index] = need
        observation[robot_index] = (
            fixed_robot_support_n / support_scale_n
        )
        observation[gap_index] = np.clip(
            need - fixed_robot_support_n / reference_n,
            -1.0,
            1.0,
        )
        normalized_action, _ = model.predict(
            observation,
            deterministic=True,
        )
        residual = action_contract.normalized_to_residual(
            np.asarray(normalized_action, dtype=np.float64)
        )
        rows.append(
            {
                "path": "increase_need_at_fixed_robot_support",
                "assistance_need_norm": float(need),
                "robot_task_support_n": fixed_robot_support_n,
                "assistance_gap_norm": float(observation[gap_index]),
                "residual_action": residual.tolist(),
            }
        )

    fixed_need = 0.40
    for robot_support_n in np.linspace(0.0, reference_n, 21):
        observation = baseline.copy()
        observation[need_index] = fixed_need
        observation[robot_index] = robot_support_n / support_scale_n
        observation[gap_index] = np.clip(
            fixed_need - robot_support_n / reference_n,
            -1.0,
            1.0,
        )
        normalized_action, _ = model.predict(
            observation,
            deterministic=True,
        )
        residual = action_contract.normalized_to_residual(
            np.asarray(normalized_action, dtype=np.float64)
        )
        rows.append(
            {
                "path": "increase_robot_support_at_fixed_need",
                "assistance_need_norm": fixed_need,
                "robot_task_support_n": float(robot_support_n),
                "assistance_gap_norm": float(observation[gap_index]),
                "residual_action": residual.tolist(),
            }
        )

    endpoint_contrasts: dict[str, dict[str, float]] = {}
    for path in (
        "increase_need_at_fixed_robot_support",
        "increase_robot_support_at_fixed_need",
    ):
        selected = [row for row in rows if row["path"] == path]
        first = np.asarray(selected[0]["residual_action"])
        last = np.asarray(selected[-1]["residual_action"])
        endpoint_contrasts[path] = {
            name: float(last[index] - first[index])
            for index, name in enumerate(action_contract.order)
        }

    report = {
        "scope": (
            "controlled_frozen_policy_response_on_physically_consistent_"
            "v4_assistance_paths"
        ),
        "observation_profile": config.observation_profile,
        "identity": (
            "assistance_gap = assistance_need - "
            "robot_task_support/reference"
        ),
        "robot_task_support_reference_n": reference_n,
        "endpoint_contrasts_high_minus_low": endpoint_contrasts,
        "expected_stiffness_directions": {
            "increase_need_at_fixed_robot_support": "positive",
            "increase_robot_support_at_fixed_need": "negative",
        },
        "rows": rows,
    }
    output = args.directory / args.output_name
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
