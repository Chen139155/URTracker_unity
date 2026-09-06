"""Generate the V10 simulation interpretability and K/D/M response audit."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v10_env.config import V10EnvConfig
from v10_env.interpretability import (
    closed_loop_impedance_response_audit,
    component_inventory,
    direct_impedance_response_audit,
)


def main() -> None:
    config = V10EnvConfig.from_yaml(ROOT / "configs" / "v10_default.yaml")
    inventory = [record.as_dict() for record in component_inventory()]
    direct_response = direct_impedance_response_audit(config)
    closed_loop_response = closed_loop_impedance_response_audit(config)
    nominal_k_force = direct_response["rows"]["K"][1][
        "term_magnitude_n"
    ]
    m_nominal = closed_loop_response["rows"]["M"][1]
    m_high = closed_loop_response["rows"]["M"][2]
    reward_validation_path = (
        ROOT / "reports" / "E1_REWARD_WEIGHT_FINAL_VALIDATION.json"
    )
    reward_validation = json.loads(
        reward_validation_path.read_text(encoding="utf-8")
    )
    reward_best = reward_validation["best_by_reward"]
    reward_grid = reward_validation["grid"]
    reward_validation_passed = bool(
        float(reward_grid["robot_contribution_weight"])
        == config.reward_robot_contribution_weight
        and float(reward_grid["tracking_excess_weight"])
        == config.reward_tracking_excess_weight
        and float(reward_best["ability_low"]["delta_k"])
        > float(reward_best["ability_high"]["delta_k"])
        and float(reward_best["engagement_low"]["delta_k"])
        > float(reward_best["engagement_high"]["delta_k"])
        and not any(
            bool(row["any_numerical_failure"])
            or float(row["maximum_force_limit_fraction"]) > 0.0
            for row in reward_validation["rows"]
        )
    )
    causal_audit_passed = bool(
        direct_response["passed"]
        and closed_loop_response["passed"]
        and all(
            all(record[field].strip() for field in record)
            for record in inventory
        )
    )
    cleanup_passed = bool(
        config.disturbance.trigger_probability_per_step == 0.0
        and config.observation_profile
        in ("multimodal_direct_v1", "mechanical_direct_v1")
    )
    training_configuration_accepted = bool(
        causal_audit_passed
        and cleanup_passed
        and reward_validation_passed
    )
    report = {
        "scope": "simulation_interpretability_audit_not_training_evidence",
        "removal_performed": True,
        "component_inventory": inventory,
        "direct_impedance_response": direct_response,
        "closed_loop_impedance_response": closed_loop_response,
        "reward_landscape_validation": {
            "report": str(reward_validation_path.resolve()),
            "passed": reward_validation_passed,
            "ability_low_best_delta_k": reward_best["ability_low"]["delta_k"],
            "ability_high_best_delta_k": reward_best["ability_high"]["delta_k"],
            "engagement_low_best_delta_k": reward_best["engagement_low"]["delta_k"],
            "engagement_high_best_delta_k": reward_best["engagement_high"]["delta_k"],
        },
        "scale_diagnostics": {
            "nominal_k_force_at_20_mm_n": nominal_k_force,
            "random_disturbance_min_to_nominal_k_force_ratio": (
                config.disturbance.force_min_n / nominal_k_force
            ),
            "random_disturbance_max_to_nominal_k_force_ratio": (
                config.disturbance.force_max_n / nominal_k_force
            ),
            "m_nominal_mean_component_force_n": (
                m_nominal["mean_component_force_n"]
            ),
            "m_high_mean_component_force_n": (
                m_high["mean_component_force_n"]
            ),
            "m_nominal_mean_error_m": m_nominal["mean_error_m"],
            "m_high_mean_error_m": m_high["mean_error_m"],
        },
        "causal_audit_passed": causal_audit_passed,
        "training_configuration_accepted": training_configuration_accepted,
        "training_blockers": (
            []
            if training_configuration_accepted
            else [
                "One or more causal, cleanup, or reward-landscape checks failed."
            ]
        ),
        "completed_development_checks": [
            "K is referenced to robot stiffness force at the 20 mm trajectory boundary.",
            "D is derived from the declared impedance damping ratio.",
            "M is bounded relative to minimum task-path Cartesian arm inertia.",
            "Independent K/D/M residual interventions change their own force terms and following state without force limiting.",
            "The ineffective active-work fatigue state has been removed from the virtual patient.",
            "Random external disturbance is disabled in main training and retained only for robustness tests.",
            "Direct observation profiles exclude hand-designed need and assistance-gap scores.",
            "Assistance matching and need-dependent robot-force weighting have been removed from the reward.",
        ],
    }
    # Compatibility field: this reports audit execution only, not acceptance
    # of the current training configuration.
    report["passed"] = causal_audit_passed
    output = ROOT / "reports" / "E0_SIMULATION_INTERPRETABILITY_AUDIT.json"
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
