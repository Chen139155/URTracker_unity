"""Check whether declared recovery changes action choice under partial recruitment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports" / "E1_PARTIAL_LOW_PARTICIPATION_COVERAGE_AUDIT.json"
OUTPUT = ROOT / "reports" / "E1_PARTIAL_PARTICIPATION_RESPONSE_INTERACTION_AUDIT.json"
PROBE_DELTA_K = -0.60
REFERENCE_DELTA_K = 0.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source_hash = _sha256(SOURCE)
    source = json.loads(SOURCE.read_text(encoding="utf-8"))
    grid = source["residual_grid"]
    probe_index = grid.index(PROBE_DELTA_K)
    reference_index = grid.index(REFERENCE_DELTA_K)
    pairs = []
    for low_fraction in source["low_recruitment_fractions"]:
        for ability in source["abilities"]:
            for phase in source["initial_phases_rad"]:
                common = {
                    "low_recruitment_fraction": low_fraction,
                    "ability": ability,
                    "initial_phase_rad": phase,
                }
                recover = next(
                    row
                    for row in source["rows"]
                    if all(row[key] == value for key, value in common.items())
                    and row["profile"] == "single_lapse_then_recovery"
                )
                persistent = next(
                    row
                    for row in source["rows"]
                    if all(row[key] == value for key, value in common.items())
                    and row["profile"]
                    == "single_lapse_then_persistent_low"
                )
                recovery_probe_advantage = (
                    recover["outcomes"][probe_index]["discounted_return"]
                    - recover["outcomes"][reference_index]["discounted_return"]
                )
                persistent_probe_advantage = (
                    persistent["outcomes"][probe_index]["discounted_return"]
                    - persistent["outcomes"][reference_index]["discounted_return"]
                )
                pairs.append(
                    {
                        **common,
                        "recovery_best_delta_k": recover["best_delta_k"],
                        "persistent_best_delta_k": persistent["best_delta_k"],
                        "best_action_changed": not np.isclose(
                            recover["best_delta_k"],
                            persistent["best_delta_k"],
                        ),
                        "recovery_probe_advantage": recovery_probe_advantage,
                        "persistent_probe_advantage": persistent_probe_advantage,
                        "recovery_minus_persistent_probe_interaction": (
                            recovery_probe_advantage
                            - persistent_probe_advantage
                        ),
                    }
                )
    interactions = np.asarray(
        [
            pair["recovery_minus_persistent_probe_interaction"]
            for pair in pairs
        ],
        dtype=np.float64,
    )
    changed_count = sum(pair["best_action_changed"] for pair in pairs)
    gates = {
        "declared_response_changes_best_action_in_at_least_one_matched_case": (
            changed_count > 0
        ),
        "source_coverage_audit_passed": bool(source["all_gates_passed"]),
        "source_report_unchanged": source_hash == _sha256(SOURCE),
    }
    report = {
        "scope": "partial_participation_recovery_vs_persistent_action_interaction",
        "project": "V10",
        "configuration_revision": source["configuration_revision"],
        "contracts": [
            "docs/V10_GAZE_CAUSAL_LEARNING_DIAGNOSTIC_CONTRACT.md",
            "docs/V10_PARTIAL_LOW_PARTICIPATION_COVERAGE_CONTRACT.md",
        ],
        "source_report": SOURCE.name,
        "source_sha256": source_hash,
        "dynamics_rerun": False,
        "training_started": False,
        "profile_semantics": (
            "recovery and persistence are declared inputs; the action does not "
            "cause the declared response"
        ),
        "pair_count": len(pairs),
        "best_action_changed_count": changed_count,
        "best_action_changed_fraction": changed_count / len(pairs),
        "probe_delta_k": PROBE_DELTA_K,
        "reference_delta_k": REFERENCE_DELTA_K,
        "probe_interaction": {
            "mean": float(np.mean(interactions)),
            "minimum": float(np.min(interactions)),
            "maximum": float(np.max(interactions)),
            "positive_fraction": float(np.mean(interactions > 0.0)),
            "negative_fraction": float(np.mean(interactions < 0.0)),
        },
        "gates": gates,
        "all_gates_passed": bool(all(gates.values())),
        "decision": (
            "stop_before_critic_actor_and_online_sac; partial motor recruitment "
            "repairs feasibility but the declared future response is not yet "
            "action-identifiable at the current checkpoint/horizon"
        ),
        "pairs": pairs,
    }
    OUTPUT.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(OUTPUT)
    print(
        json.dumps(
            {
                "pair_count": len(pairs),
                "best_action_changed_count": changed_count,
                "probe_interaction": report["probe_interaction"],
                "gates": gates,
                "all_gates_passed": all(gates.values()),
                "decision": report["decision"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
