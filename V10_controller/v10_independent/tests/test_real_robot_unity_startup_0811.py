from __future__ import annotations

import queue
from pathlib import Path

import pytest

from v10_policy.real_robot_unity_startup_0811 import (
    drain_latest_robot_state_0811,
    relay_pretrial_robot_cursor_0811,
    wait_for_unity_startup_0811,
)


WORKSPACE_ROOT = Path(__file__).resolve().parents[2]
MAIN_0811 = (
    WORKSPACE_ROOT / "URTracker_unity" / "Unity_py_comunicate" / "main_test_0811.py"
)


def test_wait_has_no_timeout_success_path_when_unity_is_missing() -> None:
    stage_queue: queue.Queue = queue.Queue()
    target_queue: queue.Queue = queue.Queue()
    sleep_calls = 0

    class CancelWait(Exception):
        pass

    def cancel_after_three_polls(_: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 3:
            raise CancelWait

    with pytest.raises(CancelWait):
        wait_for_unity_startup_0811(
            task_stage_queue=stage_queue,
            target_queue=target_queue,
            sleep=cancel_after_three_polls,
        )

    assert sleep_calls == 3


def test_wait_requires_both_active_stage_and_finite_target() -> None:
    stage_queue: queue.Queue = queue.Queue()
    target_queue: queue.Queue = queue.Queue()
    stage_queue.put({"stage": "nAnM"})
    target_queue.put({"topic": "TargetPosition", "x": 4.0, "y": 0.0})

    result = wait_for_unity_startup_0811(
        task_stage_queue=stage_queue,
        target_queue=target_queue,
        sleep=lambda _: (_ for _ in ()).throw(AssertionError("unexpected wait")),
    )

    assert result.active_stage == "nAnM"
    assert result.target_message["x"] == 4.0
    assert result.target_message["y"] == 0.0


def test_invalid_target_cannot_unlock_robot_startup() -> None:
    stage_queue: queue.Queue = queue.Queue()
    target_queue: queue.Queue = queue.Queue()
    stage_queue.put({"stage": "aAaM"})
    target_queue.put({"topic": "TargetPosition", "x": float("nan"), "y": 0.0})

    class CancelWait(Exception):
        pass

    with pytest.raises(CancelWait):
        wait_for_unity_startup_0811(
            task_stage_queue=stage_queue,
            target_queue=target_queue,
            sleep=lambda _: (_ for _ in ()).throw(CancelWait()),
        )


def test_optional_30_second_deadline_never_becomes_success() -> None:
    stage_queue: queue.Queue = queue.Queue()
    target_queue: queue.Queue = queue.Queue()
    ticks = iter([0.0, 10.0, 20.0, 30.0])

    with pytest.raises(TimeoutError):
        wait_for_unity_startup_0811(
            task_stage_queue=stage_queue,
            target_queue=target_queue,
            deadline_seconds=30.0,
            clock=lambda: next(ticks),
            sleep=lambda _: None,
        )


def test_pretrial_hold_relays_latest_robot_cursor_without_other_outputs() -> None:
    robot_states: queue.Queue = queue.Queue()
    robot_states.put({"pose_x": 1.0, "pose_y": 2.0, "sample": 1})
    published: list[list[float]] = []
    now = [0.0]

    def sleep_and_add_state(duration: float) -> None:
        now[0] += duration
        if 0.02 <= now[0] < 0.04:
            robot_states.put({"pose_x": 3.0, "pose_y": 4.0, "sample": 2})

    result = relay_pretrial_robot_cursor_0811(
        duration_seconds=0.06,
        robot_state_queue=robot_states,
        state_to_cursor=lambda state: [state["pose_x"] * 10.0, state["pose_y"] * 10.0],
        publish_cursor=published.append,
        period_seconds=0.02,
        clock=lambda: now[0],
        sleep=sleep_and_add_state,
    )

    assert published == [[10.0, 20.0], [30.0, 40.0]]
    assert result.latest_robot_state["sample"] == 2
    assert result.received_state_count == 2
    assert result.published_cursor_count == 2
    assert result.elapsed_seconds == pytest.approx(0.06)
    assert robot_states.empty()


def test_zero_duration_pretrial_relay_does_not_consume_or_publish() -> None:
    robot_states: queue.Queue = queue.Queue()
    robot_states.put({"pose_x": 1.0, "pose_y": 2.0})
    published: list[list[float]] = []

    result = relay_pretrial_robot_cursor_0811(
        duration_seconds=0.0,
        robot_state_queue=robot_states,
        state_to_cursor=lambda state: [state["pose_x"], state["pose_y"]],
        publish_cursor=published.append,
        clock=lambda: 0.0,
        sleep=lambda _: pytest.fail("zero-duration relay must not sleep"),
    )

    assert result.received_state_count == 0
    assert result.published_cursor_count == 0
    assert published == []
    assert robot_states.qsize() == 1


def test_formal_cursor_state_drain_discards_backlog_and_returns_latest() -> None:
    robot_states: queue.Queue = queue.Queue()
    for sample in range(360):
        robot_states.put({"sample": sample})

    latest, received_count = drain_latest_robot_state_0811(robot_states)

    assert latest == {"sample": 359}
    assert received_count == 360
    assert robot_states.empty()


def test_main_formal_loop_uses_latest_robot_state_drain() -> None:
    source = MAIN_0811.read_text(encoding="utf-8")
    formal_loop = source.split("# 接收来自UR5的末端状态", 1)[1].split(
        "# 接收来自Unity的数据",
        1,
    )[0]

    assert "drain_latest_robot_state_0811(r2g_q)" in formal_loop
    assert "state = r2g_q.get()" not in formal_loop


def test_main_pretrial_hold_relays_cursor_without_control_or_recording_paths() -> None:
    source = MAIN_0811.read_text(encoding="utf-8")
    hold = source.split(
        "startup_wait_seconds = float(phase1_config.get(\"startup_wait_sec\", 10))",
        1,
    )[1].split(
        "# States produced during device/Unity readiness precede trial time zero.",
        1,
    )[0]

    assert "relay_pretrial_robot_cursor_0811(" in hold
    assert 'b"cursor"' in hold
    assert "time.sleep(float(phase1_config.get(\"startup_wait_sec\", 10)))" not in source
    assert "g2r_q.put" not in hold
    assert "cmd_q" not in hold
    assert "outer_bridge" not in hold
    assert "paper_events" not in hold
    assert "paper_trace" not in hold
