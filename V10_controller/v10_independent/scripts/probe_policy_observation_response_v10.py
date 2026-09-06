"""Probe a frozen policy by sweeping one normalized observation at a time."""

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
        default="controlled_observation_response.json",
    )
    args = parser.parse_args()

    model_path = args.directory / f"{args.model_name}.zip"
    metadata_path = args.directory / f"{args.model_name}.metadata.json"
    config_path = args.directory / f"{args.model_name}.config.json"
    config = V10EnvConfig.from_json(config_path)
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
        "assistance_gap_norm": 0.30,
        "response_e_mean_norm": 0.30,
        "response_e_std_norm": 0.10,
        "response_patient_support_mean_norm": 0.40,
        "response_patient_support_std_norm": 0.10,
        "response_f_motion_mean_norm": 0.05,
        "response_f_motion_std_norm": 0.10,
        "response_f_correction_mean_norm": 0.05,
        "response_f_correction_std_norm": 0.10,
        "response_gaze_mean_norm": 0.15,
        "response_gaze_std_norm": 0.10,
    }
    baseline = np.asarray(
        [baseline_values[name] for name in order],
        dtype=np.float32,
    )
    sweep_fields = [
        field
        for field in (
            "assistance_need_norm",
            "patient_task_support_norm",
            "robot_task_support_norm",
            "assistance_gap_norm",
            "e_m_norm",
            "e_c_norm",
            "e_norm",
            "d_e_norm",
            "f_motion_norm",
            "f_correction_norm",
            "response_e_mean_norm",
            "response_e_std_norm",
            "response_patient_support_mean_norm",
            "response_patient_support_std_norm",
            "response_f_motion_mean_norm",
            "response_f_motion_std_norm",
            "response_f_correction_mean_norm",
            "response_f_correction_std_norm",
            "response_gaze_mean_norm",
            "response_gaze_std_norm",
        )
        if field in order
    ]
    sweep_values = np.linspace(0.0, 1.0, 21)
    rows: list[dict[str, object]] = []
    for field in sweep_fields:
        field_index = order.index(field)
        values = (
            np.linspace(-1.0, 1.0, 21)
            if field
            in (
                "assistance_gap_norm",
                "d_e_norm",
                "f_motion_norm",
                "f_correction_norm",
                "response_f_motion_mean_norm",
                "response_f_correction_mean_norm",
            )
            else sweep_values
        )
        for value in values:
            observation = baseline.copy()
            observation[field_index] = value
            normalized_action, _ = model.predict(
                observation,
                deterministic=True,
            )
            normalized_action = np.asarray(
                normalized_action,
                dtype=np.float64,
            )
            residual = action_contract.normalized_to_residual(
                normalized_action
            )
            rows.append(
                {
                    "swept_field": field,
                    "swept_value": float(value),
                    "normalized_action": normalized_action.tolist(),
                    "residual_action": residual.tolist(),
                }
            )

    endpoint_contrasts: dict[str, object] = {}
    for field in sweep_fields:
        selected = [row for row in rows if row["swept_field"] == field]
        first = np.asarray(selected[0]["residual_action"])
        last = np.asarray(selected[-1]["residual_action"])
        endpoint_contrasts[field] = {
            name: float(last[index] - first[index])
            for index, name in enumerate(action_contract.order)
        }
    report = {
        "scope": "controlled_frozen_policy_response_not_environment_outcome",
        "observation_profile": config.observation_profile,
        "observation_order": list(order),
        "baseline_normalized_observation": baseline.tolist(),
        "action_profile": config.action_profile,
        "endpoint_contrasts_high_minus_low": endpoint_contrasts,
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
