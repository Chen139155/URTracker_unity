"""Hard guard for V10 patient-specific primary evaluation gates."""

from __future__ import annotations

from collections.abc import Mapping


FORBIDDEN_PRIMARY_GATE_TERMS = (
    "best_shared",
    "shared_action",
    "shared_parameter",
    "fixed_action",
    "fixed_parameter",
    "uniform_random",
    "random_baseline",
)


def assert_patient_specific_primary_gates(
    gates: Mapping[str, bool],
) -> None:
    """Reject pooled, fixed, or random baselines used as primary gates."""

    invalid = sorted(
        name
        for name in gates
        if any(term in name.lower() for term in FORBIDDEN_PRIMARY_GATE_TERMS)
    )
    if invalid:
        raise ValueError(
            "fixed, pooled, and random baselines are descriptive only; "
            f"invalid primary gates: {invalid}"
        )
