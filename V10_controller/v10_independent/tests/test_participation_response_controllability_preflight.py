from scripts.audit_participation_response_controllability_preflight_v10 import (
    WITHDRAWAL_SECONDS,
    command_for_time,
)


def test_approved_challenge_schedule() -> None:
    assert command_for_time(None, 5.0) == 1.0
    assert command_for_time(10.0, 10.0) == -1.0
    assert command_for_time(10.0, 10.0 + WITHDRAWAL_SECONDS) == -1.0
    assert command_for_time(10.0, 10.0 + WITHDRAWAL_SECONDS + 1e-6) == 1.0
