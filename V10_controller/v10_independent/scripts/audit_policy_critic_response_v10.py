"""Audit actor and critic action preferences under controlled observations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.action_contract import ActionContract
from v10_bridge.observation_contract import (
    ObservationContract,
    ObservationProfile,
)
from v10_env.config import V10EnvConfig
from v10_policy.inference import load_validated_sac


def _critic_values(model, observation: np.ndarray, actions: np.ndarray) -> np.ndarray:
    observations = np.repeat(observation[None, :], len(actions), axis=0)
    with torch.no_grad():
        observation_tensor = torch.as_tensor(
            observations,
            dtype=torch.float32,
            device=model.device,
        )
        action_tensor = torch.as_tensor(
            actions,
            dtype=torch.float32,
            device=model.device,
        )
        q_values = model.critic(observation_tensor, action_tensor)
        minimum_q = torch.minimum(q_values[0], q_values[1])
    return minimum_q.detach().cpu().numpy().reshape(-1)


def _residual_delta_k(
    action_contract: ActionContract,
    normalized_action: np.ndarray,
) -> float:
    residual = action_contract.normalized_to_residual(normalized_action)
    return float(residual[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--output-name",
        default="actor_critic_response_audit.json",
    )
    parser.add_argument("--action-grid-size", type=int, default=201)
    args = parser.parse_args()

    if args.action_grid_size < 3:
        raise ValueError("action-grid-size must be at least three")

    model_path = args.directory / f"{args.model_name}.zip"
    metadata_path = args.directory / f"{args.model_name}.metadata.json"
    config_path = args.directory / f"{args.model_name}.config.json"
    config = V10EnvConfig.from_json(config_path)
    model, metadata = load_validated_sac(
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
    if action_contract.dimension != 1:
        raise ValueError("this audit requires the one-dimensional K action profile")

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
    action_grid = np.linspace(
        -1.0,
        1.0,
        args.action_grid_size,
        dtype=np.float32,
    )[:, None]
    support_levels = (0.10, 0.40, 0.80)
    sweep_definitions = {
        "e_c_norm": np.linspace(0.0, 1.0, 5),
        "e_norm": np.linspace(0.0, 1.0, 5),
        "d_e_norm": np.linspace(-1.0, 1.0, 5),
        "response_gaze_mean_norm": np.linspace(0.0, 1.0, 5),
        "response_gaze_std_norm": np.linspace(0.0, 1.0, 5),
    }

    rows: list[dict[str, object]] = []
    for support in support_levels:
        for swept_field, values in sweep_definitions.items():
            for value in values:
                observation = baseline.copy()
                observation[order.index("patient_task_support_norm")] = support
                observation[order.index(swept_field)] = value
                actor_action, _ = model.predict(
                    observation,
                    deterministic=True,
                )
                actor_action = np.asarray(actor_action, dtype=np.float32).reshape(1)
                q_grid = _critic_values(model, observation, action_grid)
                best_index = int(np.argmax(q_grid))
                critic_action = action_grid[best_index]
                actor_q = float(
                    _critic_values(model, observation, actor_action[None, :])[0]
                )
                rows.append(
                    {
                        "patient_task_support_norm": support,
                        "swept_field": swept_field,
                        "swept_value": float(value),
                        "actor_normalized_action": float(actor_action[0]),
                        "actor_delta_k": _residual_delta_k(
                            action_contract,
                            actor_action,
                        ),
                        "actor_minimum_q": actor_q,
                        "critic_grid_best_normalized_action": float(
                            critic_action[0]
                        ),
                        "critic_grid_best_delta_k": _residual_delta_k(
                            action_contract,
                            critic_action,
                        ),
                        "critic_grid_best_minimum_q": float(q_grid[best_index]),
                        "critic_q_range": float(np.max(q_grid) - np.min(q_grid)),
                    }
                )

    endpoint_contrasts: list[dict[str, object]] = []
    for support in support_levels:
        for swept_field in sweep_definitions:
            selected = [
                row
                for row in rows
                if row["patient_task_support_norm"] == support
                and row["swept_field"] == swept_field
            ]
            endpoint_contrasts.append(
                {
                    "patient_task_support_norm": support,
                    "swept_field": swept_field,
                    "high_minus_low_actor_delta_k": float(
                        selected[-1]["actor_delta_k"]
                        - selected[0]["actor_delta_k"]
                    ),
                    "high_minus_low_critic_best_delta_k": float(
                        selected[-1]["critic_grid_best_delta_k"]
                        - selected[0]["critic_grid_best_delta_k"]
                    ),
                }
            )

    report = {
        "scope": "controlled_actor_critic_diagnostic_not_environment_outcome",
        "model_metadata": metadata,
        "observation_profile": config.observation_profile,
        "observation_order": list(order),
        "action_profile": config.action_profile,
        "action_grid_size": args.action_grid_size,
        "support_levels": list(support_levels),
        "baseline_normalized_observation": baseline.tolist(),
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
