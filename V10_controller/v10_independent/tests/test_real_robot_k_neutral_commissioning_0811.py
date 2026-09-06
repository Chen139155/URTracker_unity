from __future__ import annotations

import math

from v10_policy.real_robot_k_neutral_commissioning_0811 import (
    KNeutralResistanceCommissioning0811,
    coupled_damping_n_s_per_m,
)


def _ack(
    runner: KNeutralResistanceCommissioning0811,
    command: dict,
    now_s: float,
):
    return runner.update(
        now_s=now_s,
        actual_k_n_per_m=command["K"],
        actual_d_n_s_per_m=command["D"],
        actual_m_kg=command["M"],
        parameter_update_source=command["source"],
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )


def _complete(
    runner: KNeutralResistanceCommissioning0811,
    command: dict,
    now_s: float,
    *,
    opposing_impulse: float,
    negative_work: float,
):
    return runner.update(
        now_s=now_s,
        actual_k_n_per_m=command["K"],
        actual_d_n_s_per_m=command["D"],
        actual_m_kg=command["M"],
        parameter_update_source=command["source"],
        opposing_interaction_impulse_increment_n_s=opposing_impulse,
        interaction_negative_work_increment_j=negative_work,
        protection_active=False,
    )


def test_fixed_sequence_and_coupled_damping_complete() -> None:
    runner = KNeutralResistanceCommissioning0811(segment_seconds=1.0)
    update = runner.update(
        now_s=0.0,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    commanded_k = []
    now_s = 0.0
    while True:
        assert update.command is not None
        command = update.command
        commanded_k.append(command["K"])
        assert math.isclose(command["D"], coupled_damping_n_s_per_m(command["K"]))
        _ack(runner, command, now_s + 0.1)
        update = _complete(
            runner,
            command,
            now_s + 1.1,
            opposing_impulse=1.0,
            negative_work=0.5,
        )
        now_s += 1.1
        if update.terminate:
            break

    assert commanded_k == [600.0, 450.0, 600.0, 300.0, 600.0, 120.0, 600.0, 800.0, 600.0]
    assert update.termination_reason == "sequence_complete"
    assert runner.low_k_mapping_failed is False
    assert len(runner.summaries) == 9


def test_failed_lower_k_skips_remaining_lower_candidates_but_checks_k800() -> None:
    runner = KNeutralResistanceCommissioning0811(segment_seconds=1.0)
    update = runner.update(
        now_s=0.0,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    commanded_k = []
    metrics = {
        600.0: (1.0, 0.5),
        450.0: (3.0, 2.0),
        800.0: (1.0, 0.5),
    }
    now_s = 0.0
    while True:
        assert update.command is not None
        command = update.command
        commanded_k.append(command["K"])
        _ack(runner, command, now_s + 0.1)
        impulse, work = metrics[command["K"]]
        update = _complete(
            runner,
            command,
            now_s + 1.1,
            opposing_impulse=impulse,
            negative_work=work,
        )
        now_s += 1.1
        if update.terminate:
            break

    assert commanded_k == [600.0, 450.0, 600.0, 800.0, 600.0]
    assert runner.low_k_mapping_failed is True
    assert runner.low_k_failure_candidate_n_per_m == 450.0
    assert [summary.segment_index for summary in runner.summaries] == [0, 1, 2, 7, 8]


def test_parameter_receipt_mismatch_stops_sequence() -> None:
    runner = KNeutralResistanceCommissioning0811(segment_seconds=1.0)
    first = runner.update(
        now_s=0.0,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    assert first.command is not None
    stopped = runner.update(
        now_s=0.1,
        actual_k_n_per_m=599.0,
        actual_d_n_s_per_m=first.command["D"],
        actual_m_kg=first.command["M"],
        parameter_update_source=first.command["source"],
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    assert stopped.terminate is True
    assert stopped.termination_reason == "parameter_receipt_mismatch"


def test_force_protection_stops_sequence() -> None:
    runner = KNeutralResistanceCommissioning0811(segment_seconds=1.0)
    stopped = runner.update(
        now_s=0.0,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=True,
    )
    assert stopped.terminate is True
    assert stopped.termination_reason == "interaction_force_protection_active"


def test_missing_parameter_receipt_stops_after_30_seconds() -> None:
    runner = KNeutralResistanceCommissioning0811(segment_seconds=1.0)
    first = runner.update(
        now_s=0.0,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    assert first.command is not None
    waiting = runner.update(
        now_s=29.999,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    assert waiting.terminate is False
    stopped = runner.update(
        now_s=30.0,
        actual_k_n_per_m=600.0,
        actual_d_n_s_per_m=225.0,
        actual_m_kg=100.0,
        parameter_update_source=None,
        opposing_interaction_impulse_increment_n_s=0.0,
        interaction_negative_work_increment_j=0.0,
        protection_active=False,
    )
    assert stopped.terminate is True
    assert stopped.termination_reason == "parameter_receipt_timeout_30s"
