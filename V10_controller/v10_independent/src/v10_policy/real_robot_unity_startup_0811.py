from __future__ import annotations

from dataclasses import dataclass
import logging
import math
import queue
import time
from typing import Any, Callable


ACTIVE_TASK_STAGES = frozenset({"nAnM", "aAnM", "nAaM", "aAaM"})


@dataclass(frozen=True)
class UnityStartupReadiness0811:
    active_stage: str
    target_message: dict[str, Any]
    waited_seconds: float


@dataclass(frozen=True)
class PretrialCursorRelayResult0811:
    latest_robot_state: dict[str, Any] | None
    received_state_count: int
    published_cursor_count: int
    elapsed_seconds: float


def drain_latest_robot_state_0811(
    robot_state_queue: Any,
) -> tuple[dict[str, Any] | None, int]:
    """Discard stale queued states and return only the newest robot state."""

    latest_state: dict[str, Any] | None = None
    received_state_count = 0
    while True:
        try:
            latest_state = robot_state_queue.get_nowait()
        except queue.Empty:
            break
        received_state_count += 1
    return latest_state, received_state_count


def _finite_target_message(message: Any) -> bool:
    if not isinstance(message, dict) or "x" not in message or "y" not in message:
        return False
    try:
        return math.isfinite(float(message["x"])) and math.isfinite(float(message["y"]))
    except (TypeError, ValueError):
        return False


def wait_for_unity_startup_0811(
    *,
    task_stage_queue: Any,
    target_queue: Any,
    poll_interval_s: float = 0.1,
    status_log_interval_s: float = 10.0,
    deadline_seconds: float | None = None,
    poll_hook: Callable[[], None] | None = None,
    additional_ready: Callable[[], bool] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    logger: logging.Logger | None = None,
) -> UnityStartupReadiness0811:
    """Wait without a deadline until Unity has an active stage and valid target.

    This function deliberately has no timeout-success path.  It returns only
    after both required Unity messages are available; KeyboardInterrupt and
    other cancellation remain visible to the caller so the robot can be
    stopped before process exit.
    """

    logger = logger or logging.getLogger(__name__)
    if deadline_seconds is not None and (
        not math.isfinite(float(deadline_seconds)) or float(deadline_seconds) <= 0.0
    ):
        raise ValueError("deadline_seconds must be finite and positive when provided")
    started_at = clock()
    last_status_at = started_at
    active_stage: str | None = None
    target_message: dict[str, Any] | None = None

    while True:
        if poll_hook is not None:
            poll_hook()
        while True:
            try:
                message = task_stage_queue.get_nowait()
            except queue.Empty:
                break
            stage = message.get("stage", "") if isinstance(message, dict) else ""
            if stage in ACTIVE_TASK_STAGES:
                active_stage = stage

        while True:
            try:
                message = target_queue.get_nowait()
            except queue.Empty:
                break
            if _finite_target_message(message):
                target_message = dict(message)
            else:
                logger.warning("Ignoring invalid Unity TargetPosition while waiting: %r", message)

        now = clock()
        extra_is_ready = additional_ready is None or bool(additional_ready())
        if active_stage is not None and target_message is not None and extra_is_ready:
            return UnityStartupReadiness0811(
                active_stage=active_stage,
                target_message=target_message,
                waited_seconds=max(0.0, now - started_at),
            )

        if now - last_status_at >= status_log_interval_s:
            logger.info(
                "Still waiting for Unity readiness: active_stage=%s valid_target=%s waited=%.1fs",
                active_stage is not None,
                target_message is not None,
                max(0.0, now - started_at),
            )
            last_status_at = now
        if deadline_seconds is not None and now - started_at >= float(deadline_seconds):
            raise TimeoutError(
                "Unity startup readiness was not complete within "
                f"{float(deadline_seconds):.1f} s"
            )
        sleep(poll_interval_s)


def relay_pretrial_robot_cursor_0811(
    *,
    duration_seconds: float,
    robot_state_queue: Any,
    state_to_cursor: Callable[[dict[str, Any]], list[float]],
    publish_cursor: Callable[[list[float]], None],
    period_seconds: float = 0.02,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> PretrialCursorRelayResult0811:
    """Relay only measured endpoint position during the pre-trial hold."""

    duration_seconds = float(duration_seconds)
    period_seconds = float(period_seconds)
    if not math.isfinite(duration_seconds) or duration_seconds < 0.0:
        raise ValueError("duration_seconds must be finite and non-negative")
    if not math.isfinite(period_seconds) or period_seconds <= 0.0:
        raise ValueError("period_seconds must be finite and positive")

    started_at = clock()
    deadline = started_at + duration_seconds
    latest_state: dict[str, Any] | None = None
    received_state_count = 0
    published_cursor_count = 0

    while True:
        now = clock()
        if now >= deadline:
            break

        state_updated = False
        while True:
            try:
                candidate = robot_state_queue.get_nowait()
            except queue.Empty:
                break
            latest_state = candidate
            received_state_count += 1
            state_updated = True

        if state_updated and latest_state is not None:
            publish_cursor(state_to_cursor(latest_state))
            published_cursor_count += 1

        remaining = deadline - clock()
        if remaining > 0.0:
            sleep(min(period_seconds, remaining))

    return PretrialCursorRelayResult0811(
        latest_robot_state=latest_state,
        received_state_count=received_state_count,
        published_cursor_count=published_cursor_count,
        elapsed_seconds=max(0.0, clock() - started_at),
    )
