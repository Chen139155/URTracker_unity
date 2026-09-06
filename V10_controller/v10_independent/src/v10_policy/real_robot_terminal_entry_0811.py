"""Short terminal dialogue for the 0811 real-robot entry point.

This module only prepares argparse values. It does not import or initialize
Unity, Tobii, the robot, the force sensor, or a learned controller.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Sequence


DEFAULT_ROBOT_CALIBRATION_ID = "stage3-20260812-130937"
DEFAULT_FORMAL_ALLOCATION_PATH = Path(__file__).resolve().parents[2] / "configs" / "real_robot_formal_allocations_0811.json"
DEFAULT_DATA_RECORDS_PATH = Path(__file__).resolve().parents[3] / "data_records"
DEFAULT_ANALYSIS_SELECTION_POLICY = "latest_complete_attempt_unless_excluded"


class TerminalEntryCancelled0811(RuntimeError):
    """Raised before hardware initialization when the operator cancels."""


def interactive_entry_requested_0811(argv: Sequence[str]) -> bool:
    """Use the dialogue only when the script was launched without flags."""

    return len(argv) == 1


def _prompt_choice(
    prompt: str,
    aliases: Mapping[str, str],
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str:
    while True:
        value = input_fn(prompt).strip().lower()
        if value in {"q", "quit", "exit", "退出"}:
            raise TerminalEntryCancelled0811("operator cancelled before startup")
        selected = aliases.get(value)
        if selected is not None:
            return selected
        output_fn("输入无效，请按提示输入。输入 q 可退出。")


def _prompt_nonempty(
    prompt: str,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str:
    while True:
        value = input_fn(prompt).strip()
        if value.lower() in {"q", "quit", "exit", "退出"}:
            raise TerminalEntryCancelled0811("operator cancelled before startup")
        if value:
            return value
        output_fn("不能为空。输入 q 可退出。")


def _prompt_positive_int(
    prompt: str,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> int:
    while True:
        value = _prompt_nonempty(prompt, input_fn=input_fn, output_fn=output_fn)
        try:
            number = int(value)
        except ValueError:
            output_fn("请输入正整数。")
            continue
        if number > 0:
            return number
        output_fn("请输入正整数。")


def _prompt_initials(
    prompt: str,
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str:
    while True:
        value = _prompt_nonempty(prompt, input_fn=input_fn, output_fn=output_fn)
        token = _safe_token(value).upper()
        if re.fullmatch(r"[A-Z0-9_-]{1,12}", token):
            return token
        output_fn("姓名简写仅使用 1–12 位字母、数字、下划线或连字符。")


def _prompt_formal_participant_id(
    *,
    input_fn: Callable[[str], str],
    output_fn: Callable[[str], None],
) -> str:
    while True:
        value = _prompt_nonempty(
            "参与者编号（1–8）：", input_fn=input_fn, output_fn=output_fn
        )
        if value in {str(index) for index in range(1, 9)}:
            return f"P{int(value):02d}"
        output_fn("请输入 1 到 8。")


def _prompt_default(
    prompt: str,
    default: str,
    *,
    input_fn: Callable[[str], str],
) -> str:
    value = input_fn(prompt).strip()
    if value.lower() in {"q", "quit", "exit", "退出"}:
        raise TerminalEntryCancelled0811("operator cancelled before startup")
    return value or default


def _safe_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip())
    return token.strip("-") or "unknown"


def _load_formal_allocation(
    allocation_path: os.PathLike[str] | str,
    *,
    participant_id: str,
    visit_number: int,
    trial_number: int,
    condition: str,
) -> dict:
    path = Path(allocation_path)
    if not path.is_file():
        raise TerminalEntryCancelled0811(
            "正式实验分配表尚未冻结，已在连接机器人前停止：" + str(path)
        )
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    rows = payload.get("trials") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise TerminalEntryCancelled0811("正式实验分配表格式错误：缺少 trials 列表")

    participant_key = participant_id.strip().casefold()
    matches = [
        row
        for row in rows
        if isinstance(row, dict)
        and str(row.get("participant_id", "")).strip().casefold() == participant_key
        and int(row.get("visit_number", -1)) == visit_number
        and int(row.get("trial_number", -1)) == trial_number
        and str(row.get("outer_condition", "")).strip().upper() == condition
    ]
    if len(matches) != 1:
        raise TerminalEntryCancelled0811(
            "正式分配表中未找到唯一匹配项："
            f"participant={participant_id}, visit={visit_number}, "
            f"condition={condition}, trial={trial_number}"
        )
    row = dict(matches[0])
    required = (
        "williams_sequence",
        "experiment_position",
        "controller_blind_code",
        "start_quadrant",
        "event_order",
    )
    missing = [name for name in required if row.get(name) in (None, "")]
    if missing:
        raise TerminalEntryCancelled0811(
            "正式分配表匹配项缺少字段：" + ", ".join(missing)
        )
    return row


def _run_key_matches(
    context: Mapping[str, object],
    *,
    participant_id: str,
    visit_number: int,
    task_id: str,
    trial_number: int,
    condition: str,
) -> bool:
    return (
        str(context.get("participant_id", "")).strip().casefold()
        == participant_id.strip().casefold()
        and int(context.get("visit_number", -1)) == visit_number
        and str(context.get("task_id", "")).strip().casefold() == task_id.strip().casefold()
        and int(context.get("trial_number", -1)) == trial_number
        and str(context.get("outer_condition", "")).strip().upper() == condition
    )


def next_attempt_number_0811(
    data_records_path: os.PathLike[str] | str,
    *,
    participant_id: str,
    visit_number: int,
    task_id: str,
    trial_number: int,
    condition: str,
) -> tuple[int, int | None]:
    attempts: set[int] = set()
    root = Path(data_records_path)
    if root.is_dir():
        for path in root.glob("experiment_data_*_run_status.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                context = payload.get("record_context", {})
                if _run_key_matches(
                    context,
                    participant_id=participant_id,
                    visit_number=visit_number,
                    task_id=task_id,
                    trial_number=trial_number,
                    condition=condition,
                ):
                    attempts.add(int(context.get("attempt_number", 1)))
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
    previous = max(attempts) if attempts else None
    return (previous + 1 if previous is not None else 1), previous


def select_latest_complete_attempts_0811(
    data_records_path: os.PathLike[str] | str,
) -> dict[tuple[str, int, str, str, int], dict]:
    """Return one default analysis record per planned trial key."""

    selected: dict[tuple[str, int, str, str, int], dict] = {}
    root = Path(data_records_path)
    if not root.is_dir():
        return selected
    for path in root.glob("experiment_data_*_run_status.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            context = payload.get("record_context", {})
            if payload.get("status") != "complete":
                continue
            if str(context.get("analysis_selection_override", "")).strip().lower() == "exclude":
                continue
            key = (
                str(context.get("participant_id", "")),
                int(context.get("visit_number", -1)),
                str(context.get("task_id", "")),
                str(context.get("outer_condition", "")).upper(),
                int(context.get("trial_number", -1)),
            )
            attempt = int(context.get("attempt_number", 1))
            current = selected.get(key)
            if current is None or attempt > int(current["attempt_number"]):
                selected[key] = {
                    "attempt_number": attempt,
                    "status_path": str(path.resolve()),
                    "record_context": context,
                }
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return selected


def build_terminal_overrides_0811(
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    now: datetime | None = None,
    formal_allocation_path: os.PathLike[str] | str = DEFAULT_FORMAL_ALLOCATION_PATH,
    data_records_path: os.PathLike[str] | str = DEFAULT_DATA_RECORDS_PATH,
) -> dict:
    """Collect only operator decisions and derive the remaining run metadata."""

    now = now or datetime.now()
    timestamp = now.strftime("%Y%m%d-%H%M%S-%f")
    date_stamp = now.strftime("%Y%m%d")

    output_fn("")
    output_fn("V10 实机运行")
    purpose = _prompt_choice(
        "用途：1=联调  2=正式实验：",
        {"1": "commissioning", "联调": "commissioning", "commissioning": "commissioning", "2": "formal", "正式": "formal", "正式实验": "formal", "formal": "formal"},
        input_fn=input_fn,
        output_fn=output_fn,
    )
    if purpose == "commissioning":
        mode = _prompt_choice(
            "运行模式：1=影子  2=主动：",
            {"1": "shadow", "影子": "shadow", "shadow": "shadow", "2": "active", "主动": "active", "active": "active"},
            input_fn=input_fn,
            output_fn=output_fn,
        )
    else:
        mode = "active"
        output_fn("正式实验固定为主动模式。")
    condition = _prompt_choice(
        "控制器：1=A  2=B  3=C  4=D：",
        {"1": "A", "a": "A", "2": "B", "b": "B", "3": "C", "c": "C", "4": "D", "d": "D"},
        input_fn=input_fn,
        output_fn=output_fn,
    )

    common = {
        "outer_condition": condition,
        "outer_mode": mode,
        "commissioning_mode": "none",
        "robot_calibration_id": DEFAULT_ROBOT_CALIBRATION_ID,
        "gaze_calibration_id": f"tobii-{date_stamp}",
        "analysis_selection_policy": DEFAULT_ANALYSIS_SELECTION_POLICY,
        "analysis_selection_override": "",
    }

    if purpose == "commissioning":
        participant_initials = _prompt_initials(
            "实验者姓名简写：", input_fn=input_fn, output_fn=output_fn
        )
        stage = "stage4" if mode == "shadow" else "stage5"
        participant_id = f"ENG-{participant_initials}"
        trial_number = 1
        task_id = f"{stage}-circle"
        attempt_number, previous_attempt = next_attempt_number_0811(
            data_records_path,
            participant_id=participant_id,
            visit_number=1,
            task_id=task_id,
            trial_number=trial_number,
            condition=condition,
        )
        repeat_reason = (
            _prompt_default(
                "重复原因（回车=工程重复测试）：",
                "engineering_repeat",
                input_fn=input_fn,
            )
            if previous_attempt is not None
            else "engineering_test"
        )
        overrides = {
            **common,
            "experiment_protocol": "none",
            "participant_id": participant_id,
            "participant_initials": participant_initials,
            "task_id": task_id,
            "visit_number": 1,
            "trial_number": trial_number,
            "attempt_number": attempt_number,
            "supersedes_attempt_number": previous_attempt,
            "repeat_reason": repeat_reason,
            "run_purpose": "commissioning",
            "run_tag": f"{stage}-{condition.lower()}-{mode}-{timestamp}",
        }
    else:
        allocation_path = Path(formal_allocation_path)
        if not allocation_path.is_file():
            raise TerminalEntryCancelled0811(
                "正式实验分配表尚未冻结，已在连接机器人前停止：" + str(allocation_path)
            )
        participant_id = _prompt_formal_participant_id(
            input_fn=input_fn, output_fn=output_fn
        )
        participant_initials = _prompt_initials(
            "参与者姓名简写：", input_fn=input_fn, output_fn=output_fn
        )
        visit_number = 1
        trial_number = 1
        allocation = _load_formal_allocation(
            allocation_path,
            participant_id=participant_id,
            visit_number=visit_number,
            trial_number=trial_number,
            condition=condition,
        )
        task_id = str(allocation.get("task_id") or "gs2m-phase-circle")
        attempt_number, previous_attempt = next_attempt_number_0811(
            data_records_path,
            participant_id=participant_id,
            visit_number=visit_number,
            task_id=task_id,
            trial_number=trial_number,
            condition=condition,
        )
        repeat_reason = (
            _prompt_nonempty(
                "检测到同条件既有记录，请填写本次重复原因：",
                input_fn=input_fn,
                output_fn=output_fn,
            )
            if previous_attempt is not None
            else "planned_formal_collection"
        )
        overrides = {
            **common,
            "experiment_protocol": "paper-180",
            "participant_id": participant_id,
            "participant_initials": participant_initials,
            "task_id": task_id,
            "visit_number": visit_number,
            "trial_number": trial_number,
            "attempt_number": attempt_number,
            "supersedes_attempt_number": previous_attempt,
            "repeat_reason": repeat_reason,
            "run_purpose": "formal",
            "run_tag": (
                f"formal-{_safe_token(participant_id)}-{condition.lower()}-"
                f"v{visit_number}-t{trial_number}-{timestamp}"
            ),
            "williams_sequence": str(allocation["williams_sequence"]),
            "experiment_position": int(allocation["experiment_position"]),
            "controller_blind_code": str(allocation["controller_blind_code"]),
            "start_quadrant": str(allocation["start_quadrant"]),
            "event_order": str(allocation["event_order"]),
            "gaze_marker_direction": str(allocation.get("gaze_marker_direction") or "auto"),
        }

    mode_label = "影子" if mode == "shadow" else "主动"
    purpose_label = "联调" if purpose == "commissioning" else "正式实验"
    output_fn("")
    output_fn(
        f"本次运行：{condition} / {mode_label} / {purpose_label}；"
        f"记录键：{overrides['participant_id']} / visit-{overrides['visit_number']} / "
        f"{overrides['task_id']} / trial-{overrides['trial_number']}"
        f" / attempt-{overrides['attempt_number']}"
    )
    if purpose == "formal":
        output_fn("")
        output_fn("试次前统一说明：橙红色空心方框出现时立即注视方框中心；")
        output_fn("方框消失后立即返回白色运动目标并继续跟踪。试次中不再显示文字提示。")
    confirmation = input_fn("按回车启动 Python；输入 q 取消：").strip().lower()
    if confirmation in {"q", "quit", "exit", "退出"}:
        raise TerminalEntryCancelled0811("operator cancelled before startup")
    return overrides


def parse_with_optional_terminal_dialogue_0811(
    parser,
    argv: Sequence[str],
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    now: datetime | None = None,
    formal_allocation_path: os.PathLike[str] | str = DEFAULT_FORMAL_ALLOCATION_PATH,
    data_records_path: os.PathLike[str] | str = DEFAULT_DATA_RECORDS_PATH,
):
    """Preserve explicit argparse runs and add a no-argument operator path."""

    if not interactive_entry_requested_0811(argv):
        return parser.parse_args(list(argv[1:]))
    args = parser.parse_args([])
    overrides = build_terminal_overrides_0811(
        input_fn=input_fn,
        output_fn=output_fn,
        now=now,
        formal_allocation_path=formal_allocation_path,
        data_records_path=data_records_path,
    )
    for name, value in overrides.items():
        setattr(args, name, value)
    return args
