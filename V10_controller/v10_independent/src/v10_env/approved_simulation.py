"""Single authoritative factory for the approved V10 simulation mechanics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from v10_bridge.action_contract import ActionContract, ImpedanceParameters

from .config import V10EnvConfig


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SOURCE_CONFIG = PROJECT_ROOT / "configs" / "v10_default.yaml"
PARAMETER_MAPPING = "simulation_piecewise_k6_k30_k60"
ACTION_PROFILE = "k_coupled_d_fixed_m_dk_m080_p120"
OBSERVATION_PROFILES = {
    "A": "global_target_task_local_interaction_robot_force_gaze_applied_k",
    "B": "global_target_task_local_interaction_robot_force_applied_k",
}
BASE_K_N_PER_M = 30.0
BASE_D_N_S_PER_M = 4.488365792853191
BASE_M_KG = 0.16787856242045548
AXIS_FORCE_LIMIT_N = 30.0
ANCHORS = {-0.8: 6.0, 0.0: 30.0, 1.2: 60.0}


def approved_simulation_config(condition: str) -> V10EnvConfig:
    """Return condition A or B with identical approved non-observation fields."""

    normalized = str(condition).upper()
    if normalized not in OBSERVATION_PROFILES:
        raise ValueError(f"condition must be A or B, got {condition!r}")
    source = V10EnvConfig.from_yaml(SOURCE_CONFIG)
    return replace(
        source,
        observation_profile=OBSERVATION_PROFILES[normalized],
        action_profile=ACTION_PROFILE,
        base_k_n_per_m=BASE_K_N_PER_M,
        base_d_n_s_per_m=BASE_D_N_S_PER_M,
        base_m_kg=BASE_M_KG,
        axis_force_limit_n=AXIS_FORCE_LIMIT_N,
        axis_force_rate_limit_nps=None,
        impedance_parameter_mapping=PARAMETER_MAPPING,
        simulation_safety_layer_enabled=False,
    )


def effective_simulation_manifest(config: V10EnvConfig) -> dict[str, Any]:
    """Calculate the mechanics that the active environment will execute."""

    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    base = ImpedanceParameters(
        k=np.full(2, config.base_k_n_per_m, dtype=np.float64),
        d=np.full(2, config.base_d_n_s_per_m, dtype=np.float64),
        m=np.full(2, config.base_m_kg, dtype=np.float64),
    )
    mapped = {
        f"{residual:+.1f}": {
            "K_n_per_m": float(contract.map_to_parameters([residual], base).k[0]),
            "D_n_s_per_m": float(contract.map_to_parameters([residual], base).d[0]),
            "M_kg": float(contract.map_to_parameters([residual], base).m[0]),
        }
        for residual in ANCHORS
    }
    return {
        "source_config": str(SOURCE_CONFIG.resolve()),
        "observation_profile": config.observation_profile,
        "action_profile": config.action_profile,
        "impedance_parameter_mapping": config.impedance_parameter_mapping,
        "base_K_n_per_m": config.base_k_n_per_m,
        "base_D_n_s_per_m": config.base_d_n_s_per_m,
        "base_M_kg": config.base_m_kg,
        "axis_force_limit_n": config.axis_force_limit_n,
        "axis_force_rate_limit_nps": config.axis_force_rate_limit_nps,
        "simulation_safety_layer_enabled": config.simulation_safety_layer_enabled,
        "anchors": mapped,
    }


def assert_approved_simulation_config(
    config: V10EnvConfig,
    condition: str,
) -> dict[str, Any]:
    """Fail before collection if any effective approved mechanic was bypassed."""

    normalized = str(condition).upper()
    manifest = effective_simulation_manifest(config)
    gates = {
        "condition_profile_exact": config.observation_profile
        == OBSERVATION_PROFILES.get(normalized),
        "action_profile_exact": config.action_profile == ACTION_PROFILE,
        "mapping_exact": config.impedance_parameter_mapping == PARAMETER_MAPPING,
        "base_k_exact": bool(np.isclose(config.base_k_n_per_m, BASE_K_N_PER_M)),
        "base_d_exact": bool(np.isclose(config.base_d_n_s_per_m, BASE_D_N_S_PER_M)),
        "base_m_exact": bool(np.isclose(config.base_m_kg, BASE_M_KG)),
        "ordinary_force_limit_exact": bool(np.isclose(
            config.axis_force_limit_n, AXIS_FORCE_LIMIT_N
        )),
        "no_force_rate_limit": config.axis_force_rate_limit_nps is None,
        "simulator_safety_disabled": not config.simulation_safety_layer_enabled,
        "anchors_exact": bool(all(
            np.isclose(
                manifest["anchors"][f"{residual:+.1f}"]["K_n_per_m"],
                expected,
                rtol=0.0,
                atol=1e-12,
            )
            for residual, expected in ANCHORS.items()
        )),
    }
    result = {"effective": manifest, "gates": gates, "all_passed": all(gates.values())}
    if not result["all_passed"]:
        raise RuntimeError(f"approved simulation configuration failed: {gates}")
    return result
