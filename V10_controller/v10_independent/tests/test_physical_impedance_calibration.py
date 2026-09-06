import importlib.util
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "calibrate_impedance_physical_v10.py"
)
SPEC = importlib.util.spec_from_file_location("physical_calibration", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_damping_is_computed_from_physical_ratio() -> None:
    assert MODULE.damping_from_ratio(5.0, 1.0, 1.0) == pytest.approx(
        2.0 * 5.0**0.5
    )


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan")])
def test_damping_rejects_nonphysical_inputs(value: float) -> None:
    with pytest.raises(ValueError):
        MODULE.damping_from_ratio(value, 1.0, 1.0)
