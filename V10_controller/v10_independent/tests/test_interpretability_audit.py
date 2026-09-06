from v10_env.config import V10EnvConfig
from v10_env.interpretability import (
    component_inventory,
    direct_impedance_response_audit,
)


def test_every_simulation_component_has_a_complete_causal_record() -> None:
    records = component_inventory()
    assert records
    for record in records:
        assert record.name
        assert record.meaning
        assert record.source
        assert record.causal_effect
        assert record.validation
        assert record.status


def test_k_d_m_direct_response_is_separate_and_monotonic() -> None:
    report = direct_impedance_response_audit(V10EnvConfig())
    assert report["passed"]
    assert all(report["checks"].values())
