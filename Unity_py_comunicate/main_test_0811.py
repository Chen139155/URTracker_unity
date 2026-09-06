# -*- coding: utf-8 -*-
' 重构 UNITY 与 python 的通信 '
__author__ = 'Chen Chen'
__date__ = '2026/08/11'
__version__ = '0811'

import sys
import os
import argparse
main_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(main_dir, "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
v10_src = os.path.join(repo_root, "v10_independent", "src")
if v10_src not in sys.path:
    sys.path.insert(0, v10_src)
sys.path.append(os.path.join(main_dir, 'Dynamic_Learning'))
# main_zmq.py
import threading
import time
import hashlib
import numpy as np
import zmq
import json
from collections import deque
# from UR5_admittance import Admittance_2022
from UR5_admittance.RL_admittance_test_0811 import (
    AdmittanceForceMode,
    PassiveStationaryRecorder0811,
    RTDE_PAPER_RECORDING_CONFIG_0811,
)
from zmq_modules import zmq_unity_pull_target, zmq_unity_push_cursor, zmq_pub_state_detect
from state_detect import state_detect_worker
import multiprocessing
import pandas as pd
from data_paths import data_record_path

# Try to import official tobii_research SDK; fallback to mock if unavailable
try:
    sys.path.insert(0, r"D:\RL\TobiiPro.SDK.Python.Windows_2.1.0.1\64")
    import tobii_research
    print("[INFO] Using official Tobii Research SDK")
except (ImportError, ModuleNotFoundError) as e:
    print(f"[WARNING] Official Tobii SDK import failed ({e})")
    print("[INFO] Falling back to mock implementation")
    sys.path.insert(0, r"d:\RL\scripts")
    import tobii_research_fallback as tobii_research
    tobii_research.print_fallback_status()

from URTracker_mcts import MCTSControlThread
import traceback
import queue
import logging
from bandpass_filter import robust_bandpass_filter
import datetime  # 添加这一行
from MCTSControlThread01 import mcts_thread_function
from v10_policy.real_robot_outer_bridge_0811 import (
    EXPECTED_A_CHECKPOINT_SHA256,
    EXPECTED_B_CHECKPOINT_SHA256,
    RealRobotObservableSample,
    RealRobotOuterBridge0811,
)
from v10_policy.real_robot_paper_recording_0811 import (
    IncrementalEventRows0811,
    IncrementalPaperRecorder0811,
    IncrementalPhysicalRows0811,
    MEASUREMENT_COVERAGE,
    SCHEMA_VERSION as PAPER_SCHEMA_VERSION,
    RealRobotPaperSample,
    RealRobotPaperTrace0811,
    write_paper_sidecars,
)
from v10_policy.real_robot_unity_startup_0811 import (
    drain_latest_robot_state_0811,
    relay_pretrial_robot_cursor_0811,
    wait_for_unity_startup_0811,
)
from v10_policy.real_robot_k_neutral_commissioning_0811 import (
    KNeutralResistanceCommissioning0811,
)
from v10_policy.real_robot_mgs_protocol_0811 import (
    MGS_ACK_TOPIC,
    MGS_CUE_TOPIC,
    MGS_OPERATOR_START_ACK_SEQUENCE,
    MGSProtocolRuntime0811,
    evaluate_visual_trigger_eligibility_0816,
)
from v10_policy.real_robot_gaze_validity_0815 import (
    gaze_target_error_0815,
    resolve_valid_gaze_0815,
)
from v10_policy.real_robot_gaze_input_audit_0815 import (
    write_gaze_input_audit_0815,
)
from v10_policy.real_robot_terminal_entry_0811 import (
    TerminalEntryCancelled0811,
    parse_with_optional_terminal_dialogue_0811,
)

# 添加键盘监听相关导入
try:
    import msvcrt  # Windows系统
except ImportError:
    try:
        import tty, termios  # Unix/Linux系统
        import select
        import sys as sys_module
    except ImportError:
        pass

latest_gaze_data = None
CONTROLLER_IMPL = "UR5_admittance.RL_admittance_test_0811.AdmittanceForceMode"
DEFAULT_PHASE1_CONFIG_PATH = os.path.join(main_dir, "configs", "sim2real_phase1_baseline.json")
DEFAULT_A_CHECKPOINT_PATH = os.path.join(
    repo_root,
    "v10_independent",
    "models",
    "real_robot_abcd_comparison_set",
    "A_full_multimodal_policy",
    "final_policy.checkpoint.pt",
)
DEFAULT_B_CHECKPOINT_PATH = os.path.join(
    repo_root,
    "v10_independent",
    "models",
    "real_robot_abcd_comparison_set",
    "B_no_gaze_policy",
    "final_policy.checkpoint.pt",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_phase1_config(config_path):
    defaults = {
        "phase_name": "sim2real_phase1_baseline",
        "debug_logging": True,
        "use_tobii": True,
        "use_robot": True,
        "enable_mcts": False,
        "target_frequency_hz": 50,
        "startup_wait_sec": 10,
        "tau_cog": 2.3,
        "tau_mot": 1.5,
        "transition_duration_sec": 1.0,
        "baseline_params": {
            "K": [450.0, 450.0, 450.0],
            "D": [194.85571585149867, 194.85571585149867, 194.85571585149867],
            "M": [100.0, 100.0, 100.0],
        },
    }
    config = defaults.copy()
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            user_cfg = json.load(f)
        config.update(user_cfg)
        if "baseline_params" in user_cfg:
            merged_params = defaults["baseline_params"].copy()
            merged_params.update(user_cfg["baseline_params"])
            config["baseline_params"] = merged_params
    else:
        logging.warning("Phase1 config not found, using defaults: %s", config_path)
    return config


def save_run_manifest(excel_path, manifest):
    if not excel_path:
        return None
    base_path, _ = os.path.splitext(excel_path)
    manifest_path = f"{base_path}_manifest.json"
    try:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        logging.info("运行清单已保存到 %s", manifest_path)
        return manifest_path
    except Exception as e:
        logging.error("保存运行清单失败: %s", e)
        return None


def json_for_record(value):
    """Serialize structured trace data without changing runtime behavior."""
    if value is None:
        return None
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        default=lambda item: item.tolist() if isinstance(item, np.ndarray) else item,
    )


def gaze_pair(gaze, key):
    value = gaze.get(key) if gaze else None
    if value is None or len(value) < 2:
        return None, None
    return value[0], value[1]

def pos_g2r(r_r, r_g, pos_cg, pos_cr, pos_g):
    k_x = r_r/r_g
    k_y = r_r/r_g
    b = [pos_cr[0] - k_x*pos_cg[0], pos_cr[1] - k_y*pos_cg[1]]
    return [k_x * pos_g[0] + b[0], k_y * pos_g[1] + b[1]]

def pos_r2g(r_r, r_g, pos_cg, pos_cr, pos_r):
    k_x = r_g/r_r
    k_y = r_g/r_r
    b = [pos_cg[0] - k_x * pos_cr[0], pos_cg[1] - k_y * pos_cr[1]]
    return [k_x * pos_r[0] + b[0], k_y * pos_r[1] + b[1]]

def gaze_data_callback(gaze_data):
    '''更新并打印最新的gazedata'''
    global latest_gaze_data
    received = dict(gaze_data)
    received['_python_received_unix_s'] = time.time()
    received['_python_received_monotonic_s'] = time.perf_counter()
    latest_gaze_data = received

def setup_logger(debug=True):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] %(levelname)s: %(message)s',
        datefmt='%H:%M:%S'
    )

def calculate_deviations(data_queue, result_queue):
    """
    计算轨迹偏差的线程函数
    每0.5秒计算过去1秒窗口内的L1偏差
    """
    while True:
        try:
            # 从队列获取数据
            recent_data = None
            try:
                # 非阻塞获取最新的数据
                while True:
                    recent_data = data_queue.get_nowait()
            except queue.Empty:
                pass
            
            # 如果有数据则进行计算
            if recent_data and len(recent_data) >= 150:  # 确保有足够的数据点
                # 转换为numpy数组便于计算
                target_x = np.array([row["target_x"] for row in recent_data])
                target_y = np.array([row["target_y"] for row in recent_data])
                cursor_x = np.array([row["cursor_x"] for row in recent_data])
                cursor_y = np.array([row["cursor_y"] for row in recent_data])
                gaze_x = np.array([row["Gaze_x"] for row in recent_data])
                gaze_y = np.array([row["Gaze_y"] for row in recent_data])
                # filtered_cursor_x = robust_bandpass_filter(cursor_x, 0.1, 10.0, 50.0, method='mirror')
                # filtered_cursor_y = robust_bandpass_filter(cursor_y, 0.1, 10.0, 50.0, method='mirror')
                # filtered_gaze_x = robust_bandpass_filter(gaze_x, 0.1, 10.0, 50.0, method='mirror')
                # filtered_gaze_y = robust_bandpass_filter(gaze_y, 0.1, 10.0, 50.0, method='mirror')
                
                # 计算L1偏差
                # 机器人轨迹与目标轨迹的偏差
                # e_m = np.mean(np.abs(target_x - filtered_cursor_x) + np.abs(target_y - filtered_cursor_y))
                e_m = np.mean(np.sqrt((target_x - cursor_x)**2 + (target_y - cursor_y)**2))
                
                # 眼动轨迹与目标轨迹的偏差
                # 先做均值对齐，消除坐标系固定偏移，只保留跟踪动态
                gaze_x_aligned = gaze_x - np.mean(gaze_x) + np.mean(target_x)
                gaze_y_aligned = gaze_y - np.mean(gaze_y) + np.mean(target_y)
                e_c = np.mean(np.sqrt((target_x - gaze_x_aligned)**2 + (target_y - gaze_y_aligned)**2))
                
                # 将结果放入队列
                result_queue.put({ 
                    'e_m': e_m,
                    'e_c': e_c,
                    'timestamp': time.time()
                })
                
            # 每0.5秒计算一次
            time.sleep(0.2)
            
        except Exception as e:
            logging.error(f"计算偏差时出错: {e}")
            time.sleep(0.5)

def save_data_to_excel(df_window, filename=None):
    """保存数据到Excel文件"""
    if not df_window:
        logging.warning("数据窗口为空，无法保存数据")
        return
    
    # 如果没有提供文件名，则生成一个带时间戳的文件名
    if filename is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = data_record_path(f"experiment_data_{timestamp}.xlsx")
    else:
        filename = data_record_path(filename) if not os.path.isabs(str(filename)) else filename
    
    try:
        # 将数据转换为DataFrame
        df = pd.DataFrame(df_window)
        
        # 保存到Excel文件
        df.to_excel(filename, index=False)
        logging.info(f"数据已保存到 {filename}")
        return filename
    except Exception as e:
        logging.error(f"保存数据到Excel时出错: {e}")
        return None

def check_for_q_key():
    """检查是否按下了 'q' 键"""
    try:
        # Windows系统
        if os.name == 'nt':
            if msvcrt.kbhit():
                key = msvcrt.getch().decode('utf-8').lower()
                return key == 'q'
        # Unix/Linux系统
        else:
            if select.select([sys_module.stdin], [], [], 0) == ([sys_module.stdin], [], []):
                key = sys_module.stdin.read(1).lower()
                return key == 'q'
    except:
        pass
    return False


def get_admittance_params_by_assistance_level(assistance_level):
    """
    根据辅助级别返回对应的导纳控制参数（RL_admittance_test 主线参数体系）
    - high assistance (高辅助): K=[800,800,800], D=[225,225,225], M=[100,100,100]
    - medium assistance (中等辅助): K=[600,600,600], D=[225,225,225], M=[100,100,100]
    - low assistance (低辅助): K=[400,400,400], D=[225,225,225], M=[100,100,100]
    """
    if assistance_level == 'high':
        return {'K': np.array([800, 800, 800]), 'D': np.array([225, 225, 225]), 'M': np.array([100, 100, 100])}
    elif assistance_level == 'medium':
        return {'K': np.array([600, 600, 600]), 'D': np.array([225, 225, 225]), 'M': np.array([100, 100, 100])}
    elif assistance_level == 'low':
        return {'K': np.array([400, 400, 400]), 'D': np.array([225, 225, 225]), 'M': np.array([100, 100, 100])}
    else:
        # 默认返回中等辅助参数
        return {'K': np.array([600, 600, 600]), 'D': np.array([225, 225, 225]), 'M': np.array([100, 100, 100])}

def interpolate_params(start_params, end_params, progress):
    """
    在两个参数集之间进行插值
    progress: 0.0 到 1.0 之间的值，表示插值进度
    """
    interpolated = {}
    for key in ['K', 'D', 'M']:
        interpolated[key] = start_params[key] + progress * (end_params[key] - start_params[key])
    return interpolated

def zmq_message_receiver(socket, target_queue, task_stage_queue, unity_event_queue):
    """
    ZMQ消息接收线程函数
    持续接收消息并根据类型放入不同的队列
    """
    while True:
        try:
            # 非阻塞接收消息
            message = socket.recv_string(flags=zmq.NOBLOCK)
            if message:
                try:
                    # 解析JSON消息
                    data = json.loads(message)
                    data['_python_received_unix_s'] = time.time()
                    data['_python_received_monotonic_s'] = time.perf_counter()
                    if "topic" in data:
                        topic = data["topic"]
                        
                        if topic == "TargetPosition":
                            # TargetPosition消息只保留最新的
                            if target_queue.full():
                                target_queue.get_nowait()  # 移除旧消息
                            target_queue.put_nowait(data)
                            
                        elif topic == "TaskStage":
                            # TaskStage消息添加到队列
                            task_stage_queue.put_nowait(data)
                            logging.debug(f"TaskStage消息已加入队列: {data['stage']}")
                            
                    if data.get("topic") not in ("TargetPosition", "TaskStage"):
                        try:
                            unity_event_queue.put_nowait(data)
                        except queue.Full:
                            logging.warning(
                                "Unity event queue full; event topic=%s was not recorded",
                                data.get("topic"),
                            )
                except json.JSONDecodeError as e:
                    logging.error(f"解析JSON数据时出错: {e}")
        
        except zmq.Again:
            # 没有数据可接收，短暂休眠
            time.sleep(0.001)  # 1ms休眠，减少CPU占用
            continue
            
        except zmq.ZMQError as e:
            logging.error(f"接收Unity数据时ZMQ错误: {e}")
            time.sleep(0.01)
            
        except Exception as e:
            logging.error(f"消息接收线程出错: {e}")
            time.sleep(0.01)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Unity-Python Phase1 baseline runner")
    parser.add_argument("--phase1-config", default=DEFAULT_PHASE1_CONFIG_PATH, help="Phase1 baseline config path")
    parser.add_argument("--run-tag", default="", help="Optional run tag for manifest")
    parser.add_argument("--participant-id", default="", help="Anonymous participant identifier")
    parser.add_argument("--participant-initials", default="", help="Local participant/operator initials; not a paper identifier")
    parser.add_argument("--task-id", default="", help="Frozen task identifier within the participant visit")
    parser.add_argument("--visit-number", type=int, default=None)
    parser.add_argument("--williams-sequence", default="")
    parser.add_argument("--experiment-position", type=int, default=None)
    parser.add_argument("--controller-blind-code", default="")
    parser.add_argument("--trial-number", type=int, default=None)
    parser.add_argument("--attempt-number", type=int, default=1)
    parser.add_argument("--supersedes-attempt-number", type=int, default=None)
    parser.add_argument("--repeat-reason", default="explicit_run")
    parser.add_argument("--run-purpose", choices=["commissioning", "formal", "explicit"], default="explicit")
    parser.add_argument(
        "--analysis-selection-policy",
        default="latest_complete_attempt_unless_excluded",
    )
    parser.add_argument(
        "--analysis-selection-override",
        choices=["", "exclude"],
        default="",
        help="Exclude this attempt from automatic latest-complete analysis selection",
    )
    parser.add_argument("--start-quadrant", default="")
    parser.add_argument("--event-order", default="", help="Frozen M/G/S order for this trial")
    parser.add_argument("--robot-calibration-id", default="")
    parser.add_argument("--gaze-calibration-id", default="")
    parser.add_argument(
        "--outer-condition",
        choices=["off", "A", "B", "C", "D"],
        default="off",
        help="V10 outer condition: A=multimodal, B=no gaze, C=20 mm rule, D=fixed reference",
    )
    parser.add_argument(
        "--outer-mode",
        choices=["shadow", "active"],
        default="shadow",
        help="shadow=record decisions only; active=send decisions to the existing inner loop",
    )
    parser.add_argument(
        "--outer-a-checkpoint",
        default=DEFAULT_A_CHECKPOINT_PATH,
        help="Frozen V10 condition-A checkpoint",
    )
    parser.add_argument(
        "--outer-b-checkpoint",
        default=DEFAULT_B_CHECKPOINT_PATH,
        help="Frozen V10 condition-B independently trained no-gaze checkpoint",
    )
    parser.add_argument(
        "--commissioning-mode",
        choices=["none", "stationary", "k-neutral"],
        default="none",
        help="Engineering-only stationary recording or fixed-K neutral-resistance sequence; mutually exclusive with A/B/C/D",
    )
    parser.add_argument(
        "--experiment-protocol",
        choices=["none", "paper-180"],
        default="none",
        help="Versioned 180 s phase-balanced 2G/2S/1M paper protocol",
    )
    parser.add_argument(
        "--gaze-marker-direction",
        choices=["auto", "up", "down", "left", "right"],
        default="auto",
        help="Frozen peripheral-marker direction for the G event; Unity records any visibility fallback",
    )
    try:
        args = parse_with_optional_terminal_dialogue_0811(parser, sys.argv)
    except TerminalEntryCancelled0811 as exc:
        parser.exit(0, f"{exc}\n")

    if args.commissioning_mode != "none" and args.outer_condition != "off":
        parser.error("--commissioning-mode requires --outer-condition off")
    if args.commissioning_mode != "none" and args.experiment_protocol != "none":
        parser.error("commissioning mode and the formal M/G/S protocol are mutually exclusive")
    mgs_protocol = None
    if args.experiment_protocol == "paper-180":
        missing_record_keys = []
        if not args.participant_id.strip():
            missing_record_keys.append("--participant-id")
        if not args.participant_initials.strip():
            missing_record_keys.append("--participant-initials")
        if not args.task_id.strip():
            missing_record_keys.append("--task-id")
        if args.visit_number is None:
            missing_record_keys.append("--visit-number")
        if args.trial_number is None:
            missing_record_keys.append("--trial-number")
        if args.attempt_number is None or args.attempt_number <= 0:
            missing_record_keys.append("--attempt-number")
        if missing_record_keys:
            parser.error(
                "paper-180 requires complete participant-task-trial-attempt keys: "
                + ", ".join(missing_record_keys)
            )
        try:
            mgs_protocol = MGSProtocolRuntime0811(
                event_order=args.event_order,
                start_quadrant=args.start_quadrant,
                marker_direction=args.gaze_marker_direction,
            )
        except ValueError as exc:
            parser.error(str(exc))

    setup_logger()
    phase1_config = load_phase1_config(args.phase1_config)
    setup_logger(debug=bool(phase1_config.get("debug_logging", True)))
    record_key = "|".join([
        args.participant_id or "unassigned-participant",
        f"visit-{args.visit_number if args.visit_number is not None else 'na'}",
        args.task_id or "unassigned-task",
        f"condition-{args.outer_condition}",
        f"trial-{args.trial_number if args.trial_number is not None else 'na'}",
    ])

    # 初始化参数
    task_start_pose = np.asarray(
        phase1_config.get(
            "task_start_pose",
            [0.5084145643104601, -0.06682487831959133, 0.1663916549181313,
             0.13337828199005158, 3.1233095359814933, 0.025942332499772965],
        ),
        dtype=float,
    )
    if task_start_pose.shape != (6,) or not np.all(np.isfinite(task_start_pose)):
        raise RuntimeError("phase1 task_start_pose must contain six finite values")
    r_g, r_r = 4.0, 0.08
    scale = r_g / r_r  # 50.0, Unity→robot 坐标缩放因子
    pos_cg, pos_cr = [0.0, 0.0], task_start_pose[:2].tolist()
    pos_gaze = [0.0, 0.0]
    cursor_g = [0.0,0.0]
    target_g = [0.0,0.0]
    target = {"x":r_g, "y":0.0}
    target_r = pos_g2r(r_r, r_g, pos_cg, pos_cr, [target["x"], target["y"]])

    stage_id = -1
    state_flag = 0
    motor_flag = 0
    e_c = 0
    e_m = 0
    I_FB = 0
    I_ASST = 0

    use_tobii = bool(phase1_config.get("use_tobii", True))
    use_robot = bool(phase1_config.get("use_robot", True))
    enable_mcts = bool(phase1_config.get("enable_mcts", False))
    stationary_active = args.commissioning_mode == "stationary"
    commissioning_active = args.commissioning_mode == "k-neutral"
    experiment_protocol_active = mgs_protocol is not None
    if enable_mcts:
        raise RuntimeError(
            "The 0811 V10 runtime does not permit legacy V9 MCTS/difficulty control"
        )
    legacy_v9_control_enabled = False
    if (stationary_active or commissioning_active) and not use_robot:
        raise RuntimeError("Commissioning modes require use_robot=true")
    if stationary_active:
        target = {"x": 0.0, "y": 0.0}
        target_r = task_start_pose[:2].tolist()
        stage_id = 0
    outer_active = args.outer_condition != "off" and args.outer_mode == "active"
    # 定义数据 Dataframe
    data_columns = ['time', 'target_x', 'target_y', 'cursor_x', 'cursor_y', 'Hex_x', 'Hex_y', 'Hex_z','force_norm', 'linear_x', 'linear_y', 'linear_z',
                    'pose_x', 'pose_y', 'pose_z', 'pose_rx', 'pose_ry', 'pose_rz','Gaze_x','Gaze_y', 'stage_id', 'congnitive_flag', 'motor_flag', 'I_FB', 'I_ASST']
    df = pd.DataFrame(columns=data_columns)

    # 数据窗口
    run_started_at = datetime.datetime.now()
    run_timestamp = run_started_at.strftime("%Y%m%d_%H%M%S_%f")
    run_primary_path = data_record_path(f"experiment_data_{run_timestamp}.xlsx")
    incremental_recorder = IncrementalPaperRecorder0811(
        primary_path=run_primary_path,
        record_context={
            "record_key": record_key,
            "participant_id": args.participant_id,
            "participant_initials": args.participant_initials,
            "task_id": args.task_id,
            "visit_number": args.visit_number,
            "trial_number": args.trial_number,
            "attempt_number": args.attempt_number,
            "supersedes_attempt_number": args.supersedes_attempt_number,
            "repeat_reason": args.repeat_reason,
            "run_purpose": args.run_purpose,
            "analysis_selection_policy": args.analysis_selection_policy,
            "analysis_selection_override": args.analysis_selection_override,
            "outer_condition": args.outer_condition,
        },
        started_at=run_started_at.isoformat(),
    )
    logging.info(
        "Incremental raw recording allocated before collection: %s",
        incremental_recorder.trace_paths,
    )
    df_window = IncrementalPhysicalRows0811(incremental_recorder)
    paper_trace = RealRobotPaperTrace0811(task_center_xy_m=pos_cr)
    paper_events = IncrementalEventRows0811(incremental_recorder)
    latest_target_message = None
    latest_task_stage_message = None
    robot_state_received_unix_s = None
    robot_state_received_monotonic_s = None
    robot_state_queue_size_before_read = 0
    last_recorded_stage_id = None
    last_recorded_spasm_active = None
    paper_recording_active = False
    paper_trial_index = -1
    last_recorded_gaze_received_monotonic_s = None
    last_recorded_target_received_monotonic_s = None
    # 创建队列用于识别线程间通信
    data_queue = queue.Queue(maxsize=1)  # 只保留最新的数据副本
    deviation_result_queue = queue.Queue(maxsize=1)
    mcts_in_q = queue.Queue(maxsize=1)
    mcts_out_q = queue.Queue(maxsize=1)

    # 识别参数
    tau_cog = float(phase1_config.get("tau_cog", 2.3))
    tau_mot = float(phase1_config.get("tau_mot", 1.5))
    _diag_counter = 0  # motor_good 诊断日志计数器
    # 自适应阈值：滑动窗口历史 (Zimmerli et al. 2012)
    _em_history = []
    _ec_history = []
    _ADAPTIVE_WINDOW = 300  # 6 秒 @ 50Hz
    _ADAPTIVE_PERCENTILE = 70  # P70 作为认知阈值
    _use_adaptive_tau = True
    # 固定外圈半径 (物理坐标): 20mm，对应 Unity 1.0 单位 (scale=50)
    # motor_good 判定: e_m_robot < MOTOR_OUTER_RING_M
    MOTOR_OUTER_RING_M = 0.02  # 20 mm
    # MCTS动作相关变量
    mcts_difficulty = 'medium'  # 默认难度
    mcts_feedback = 'medium'    # 默认反馈
    mcts_assistance = 'medium'  # 默认辅助
    # 难度递增机制 (Krebs et al. 2003; Patton et al. 2006)
    # difficulty 独立于 assistance：患者长期 tracking 好 → 提升难度
    difficulty_level = 0       # 0=base, 1-4=递增阻力
    difficulty_nAnM_start = None  # 进入 nAnM 的时间戳
    difficulty_NANM_HOLD = 3.0    # 连续 3 秒 nAnM 触发难度递增 (Zimmerli 2012)
    difficulty_D_offsets = [0.0, 75.0, 150.0, 225.0, 300.0]  # D 增量 (N·s/m)
    _last_d_level = -1  # 防重复 D 偏移发送
    # 异常交互力保护：检测到平面力尖峰后临时提高 K，以抑制末端移动并保护使用者。
    # 该规则只根据力阈值触发，不能据此诊断患者发生了痉挛；spasm_* 变量名为历史命名。
    SPASM_FORCE_THRESHOLD = 30.0   # |Hex| 绝对值阈值 (N), 使用原始力 (pre-Kalman)
    SPASM_COOLDOWN_STEPS = 50      # 保护保持 50 个控制循环；实际秒数取决于运行频率
    SPASM_K_MULTIPLIER = 4.0       # 保护触发时 K×4，提高约束力
    spasm_active = False
    spasm_cooldown_counter = 0
    _pre_spasm_K = None  # 保护触发前的 K，保持结束后恢复
    # 获取当前的K、D、M参数 TODO：？
    baseline_params = phase1_config.get("baseline_params", {})
    current_K = np.array(baseline_params.get("K", [450.0, 450.0, 450.0]), dtype=float)
    current_D = np.array(
        baseline_params.get(
            "D",
            [194.85571585149867, 194.85571585149867, 194.85571585149867],
        ),
        dtype=float,
    )
    current_M = np.array(baseline_params.get("M", [100.0, 100.0, 100.0]), dtype=float)

    # 渐变切换相关变量
    is_transitioning = False  # 是否正在进行参数渐变切换
    transition_start_time = None
    transition_duration = float(phase1_config.get("transition_duration_sec", 1.0))  # 渐变持续时间（秒）
    start_params = None  # 渐变开始时的参数
    target_params = None  # 渐变目标参数
    last_mcts_assistance = 'medium'

    logging.info("Phase1 config loaded from: %s", args.phase1_config)
    logging.info("Controller implementation: %s", CONTROLLER_IMPL)
    logging.info("Run mode: use_robot=%s, use_tobii=%s, enable_mcts=%s", use_robot, use_tobii, enable_mcts)
    
    ''' 启动tobii '''
    if use_tobii:
        try:
            found_eyetrackers = tobii_research.find_all_eyetrackers()
            if not found_eyetrackers:
                raise RuntimeError("No EyeTracker found")
            my_eyetracker = found_eyetrackers[0]
            logging.info("Address: " + my_eyetracker.address)
            logging.info("Model: " + my_eyetracker.model)
            logging.info("Name (It's OK if this is empty): " + my_eyetracker.device_name)
            logging.info("Serial number: " + my_eyetracker.serial_number)
            my_eyetracker.subscribe_to(
                tobii_research.EYETRACKER_GAZE_DATA, gaze_data_callback, as_dictionary=True
            )
        except Exception as e:
            logging.error("Tobii unavailable, cannot run without eye tracker: %s", e)
            raise RuntimeError(
                "Tobii eye tracker is REQUIRED for operation. "
                "Connect the Tobii Pro Fusion and verify it appears in "
                "Tobii Pro Eye Tracker Manager before starting the program."
            ) from e

    
    # ZMQ连接
    context = zmq.Context()
    # 创建sub套接字，接收来自unity的Target信息
    target_sub_socket = context.socket(zmq.SUB)
    # target_sub_socket.setsockopt(zmq.CONFLATE, 1)  # 移除这一行
    target_sub_socket.setsockopt(zmq.RCVHWM, 50)    # 增加接收高水位，确保能存储足够的消息
    target_sub_socket.bind("tcp://localhost:6005")
    target_sub_socket.setsockopt_string(zmq.SUBSCRIBE, "")
    # 创建pub套接字，向unity发送cursor信息
    cursor_pub_socket = context.socket(zmq.PUB)
    cursor_pub_socket.bind("tcp://*:6001")
    # 添加发送端配置
    cursor_pub_socket.setsockopt(zmq.SNDHWM, 1)  # 设置发送高水位为1
    cursor_pub_socket.setsockopt(zmq.CONFLATE, 1)  # 只保留最新消息
    
    # 创建消息队列用于存储不同类型的消息
    target_queue = queue.Queue(maxsize=1)  # 只保留最新的TargetPosition消息
    task_stage_queue = queue.Queue(maxsize=10)  # 可以存储多个TaskStage消息（避免覆盖）
    # 启动ZMQ消息接收线程
    unity_event_queue = queue.Queue(maxsize=2000)
    zmq_thread = threading.Thread(target=zmq_message_receiver, 
                                args=(target_sub_socket, target_queue, task_stage_queue, unity_event_queue), 
                                daemon=True)
    zmq_thread.start()
    mgs_acknowledged_sequences = set()
    mgs_acknowledgement_details = {}

    def publish_mgs_cue_0811(payload):
        if payload is None:
            return
        wire_payload = dict(payload)
        wire_payload["python_sent_unix_s"] = time.time()
        wire_payload["python_sent_monotonic_s"] = time.perf_counter()
        cursor_pub_socket.send_multipart([
            MGS_CUE_TOPIC.encode("utf-8"),
            json.dumps(wire_payload, ensure_ascii=False).encode("utf-8"),
        ])

    def record_unity_event_0811(unity_event):
        paper_events.append({
            "event_unix_time_s": unity_event.get("_python_received_unix_s", time.time()),
            "event_monotonic_time_s": unity_event.get("_python_received_monotonic_s", time.perf_counter()),
            "event_type": f"unity_{unity_event.get('topic', 'untyped')}",
            "event_detail_json": json_for_record(unity_event),
        })
        if unity_event.get("topic") == MGS_ACK_TOPIC:
            try:
                sequence = int(unity_event["sequence"])
                if bool(unity_event.get("acknowledged", True)):
                    mgs_acknowledged_sequences.add(sequence)
                    mgs_acknowledgement_details[sequence] = dict(unity_event)
            except (KeyError, TypeError, ValueError):
                logging.warning("Invalid 0811 M/G/S acknowledgement: %r", unity_event)
    # 初始化UR5控制器
    g2r_q, r2g_q, cmd_q = queue.Queue(maxsize=10), queue.Queue(), queue.Queue(maxsize=10)
    ur5 = None
    state = {
        "Hex_x": 0.0,
        "Hex_y": 0.0,
        "Hex_z": 0.0,
        "force_norm": 0.0,
        "linear_x": 0.0,
        "linear_y": 0.0,
        "linear_z": 0.0,
        "pose_x": 0.0,
        "pose_y": 0.0,
        "pose_z": 0.0,
        "pose_rx": 0.0,
        "pose_ry": 0.0,
        "pose_rz": 0.0,
        "command_fx": 0.0,
        "command_fy": 0.0,
        "command_fz": 0.0,
        "command_force_norm": 0.0,
        "K_0": float(current_K[0]),
        "K_1": float(current_K[1]),
        "K_2": float(current_K[2]),
        "D_0": float(current_D[0]),
        "D_1": float(current_D[1]),
        "D_2": float(current_D[2]),
        "M_0": float(current_M[0]),
        "M_1": float(current_M[1]),
        "M_2": float(current_M[2]),
    }
    if use_robot:
        robot_runtime_class = (
            PassiveStationaryRecorder0811 if stationary_active else AdmittanceForceMode
        )
        ur5 = robot_runtime_class(
            desired_pose=task_start_pose,
            adm_M=current_M,
            adm_D=current_D,
            adm_K=current_K,
            rtde_conf_filename=RTDE_PAPER_RECORDING_CONFIG_0811,
        )
        ur5.start(g2r_q, r2g_q, cmd_q)
    else:
        logging.warning("Robot disabled by phase1 config; using zero-state fallback")

    # 启动偏差计算线程
    deviation_thread = threading.Thread(target=calculate_deviations, args=(data_queue, deviation_result_queue), daemon=True)
    deviation_thread.start()
    
    # # 启动状态识别子进程
    # task_q, result_q = multiprocessing.Queue(), multiprocessing.Queue()
    # detect_proc = multiprocessing.Process(target=state_detect_worker, args=(task_q, result_q), daemon=True)
    # detect_proc.start()

    # 启动MCTS线程
    outer_bridge = None
    if args.outer_condition != "off":
        outer_bridge = RealRobotOuterBridge0811(
            condition=args.outer_condition,
            task_center_xy_m=pos_cr,
            task_radius_m=r_r,
            a_checkpoint=args.outer_a_checkpoint,
            b_checkpoint=args.outer_b_checkpoint,
        )
        logging.info(
            "V10 outer bridge initialized: condition=%s mode=%s checkpoint=%s",
            args.outer_condition,
            args.outer_mode,
            outer_bridge.checkpoint_sha256,
        )

    if legacy_v9_control_enabled:
        mcts_thread = threading.Thread(target=mcts_thread_function, args=(mcts_in_q, mcts_out_q), daemon=True)
        mcts_thread.start()
    else:
        logging.info("Legacy V9 MCTS/difficulty control disabled for the 0811 V10 runtime")

    k_neutral_commissioning = (
        KNeutralResistanceCommissioning0811() if commissioning_active else None
    )
    commissioning_should_stop = False
    commissioning_stop_reason = None

    # SAC桥接初始化
    if args.outer_condition == "off":
        logging.info("V10 outer bridge disabled")

    if use_robot and not stationary_active:
        # 不立即发送 target。Unity 的活动阶段和有效目标必须同时到达；
        # 等待没有“超时后继续”路径，操作者中断时先停止机器人。
        logging.info("Robot initialized, waiting for Unity active stage and valid target...")
        startup_poll_hook = None
        startup_additional_ready = None
        startup_deadline_seconds = None
        if mgs_protocol is not None:
            startup_payload = mgs_protocol.startup_cue()
            startup_last_sent = [float("-inf")]

            def startup_poll_hook():
                now_s = time.perf_counter()
                if now_s - startup_last_sent[0] >= 0.20:
                    publish_mgs_cue_0811(startup_payload)
                    startup_last_sent[0] = now_s
                while not unity_event_queue.empty():
                    try:
                        record_unity_event_0811(unity_event_queue.get_nowait())
                    except queue.Empty:
                        break

            startup_additional_ready = (
                lambda: MGS_OPERATOR_START_ACK_SEQUENCE
                in mgs_acknowledged_sequences
            )
            startup_deadline_seconds = None

        try:
            unity_startup = wait_for_unity_startup_0811(
                task_stage_queue=task_stage_queue,
                target_queue=target_queue,
                deadline_seconds=startup_deadline_seconds,
                poll_hook=startup_poll_hook,
                additional_ready=startup_additional_ready,
                logger=logging.getLogger(),
            )
        except (KeyboardInterrupt, TimeoutError) as exc:
            logging.error("Unity readiness failed; stopping robot before exit: %s", exc)
            if ur5 is not None:
                ur5.stop()
            raise SystemExit(130)

        latest_task_stage_message = {
            "stage": unity_startup.active_stage,
        }
        stage_id = {
            "nAnM": 1,
            "nAaM": 2,
            "aAnM": 3,
            "aAaM": 4,
        }[unity_startup.active_stage]
        latest_target_message = dict(unity_startup.target_message)
        target = {
            "x": float(latest_target_message["x"]),
            "y": float(latest_target_message["y"]),
        }
        target_r = pos_g2r(
            r_r,
            r_g,
            pos_cg,
            pos_cr,
            [target["x"], target["y"]],
        )
        logging.info(
            "Unity ready: stage='%s' valid target received after %.1fs",
            unity_startup.active_stage,
            unity_startup.waited_seconds,
        )
        if mgs_protocol is None:
            g2r_q.put_nowait(target_r)
            logging.info("Initial target sent: [%.3f, %.3f]", target_r[0], target_r[1])
        else:
            logging.info(
                "M/G/S startup target held in Unity; robot target remains at its startup state until trial time zero"
            )

    # 等待所有设备线程就绪
    if stationary_active:
        logging.info(
            "Stationary commissioning: Unity trajectory input is ignored; "
            "the approved task start pose remains the inner-loop target"
        )
    else:
        startup_wait_seconds = float(phase1_config.get("startup_wait_sec", 10))
        if use_robot:
            pretrial_relay = relay_pretrial_robot_cursor_0811(
                duration_seconds=startup_wait_seconds,
                robot_state_queue=r2g_q,
                state_to_cursor=lambda robot_state: pos_r2g(
                    r_r,
                    r_g,
                    pos_cg,
                    pos_cr,
                    [robot_state["pose_x"], robot_state["pose_y"]],
                ),
                publish_cursor=lambda cursor_position: cursor_pub_socket.send_multipart([
                    b"cursor",
                    json.dumps({
                        "x": cursor_position[0],
                        "y": cursor_position[1],
                    }).encode("utf-8"),
                ]),
                period_seconds=1.0 / float(
                    phase1_config.get("target_frequency_hz", 50)
                ),
            )
            if pretrial_relay.latest_robot_state is not None:
                state = pretrial_relay.latest_robot_state
                cursor_g = pos_r2g(
                    r_r,
                    r_g,
                    pos_cg,
                    pos_cr,
                    [state["pose_x"], state["pose_y"]],
                )
            logging.info(
                "Pre-trial endpoint cursor relay complete: states=%d cursors=%d duration=%.3fs",
                pretrial_relay.received_state_count,
                pretrial_relay.published_cursor_count,
                pretrial_relay.elapsed_seconds,
            )
        else:
            time.sleep(startup_wait_seconds)

    # States produced during device/Unity readiness precede trial time zero.
    # Retain only the newest of those pre-trial states, then record every state
    # produced after the trial starts.
    if use_robot:
        while not r2g_q.empty():
            try:
                state = r2g_q.get_nowait()
            except queue.Empty:
                break
    

    # 添加循环频率控制
    target_frequency = int(phase1_config.get("target_frequency_hz", 50))
    target_period = 1.0 / target_frequency  # 0.02秒
    last_loop_time = time.time()
    start_time = time.time()
    runtime_watchdog_started_monotonic_s = time.perf_counter()
    runtime_stop_reason = None
    runtime_exception = None
    robot_shutdown_error = None
    parameter_watchdog_anchor_monotonic_s = None
    last_seen_parameter_receipt_monotonic_s = None
    last_mcts_time = time.time()
    # 用于控制数据发送频率的计数器
    data_send_counter = 0
    mct_data_send_counter = 0
    _target_log_counter = 0  # DEBUG 日志降频
    _outer_stage_was_active = False
    outer_decision = None
    outer_decision_emitted = False
    mgs_recent_tracking_errors = deque()
    stationary_recording_started_monotonic_s = None
    stationary_recording_duration_s = 20.0

    # Unix/Linux系统需要设置终端为非阻塞模式
    if os.name != 'nt':
        try:
            old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        except:
            pass

    logging.info("程序已启动，按 'q' 键保存数据并退出")

    if mgs_protocol is not None:
        g2r_q.put_nowait(target_r)
        logging.info(
            "M/G/S trial time zero: initial 80 mm target sent [%.3f, %.3f]",
            target_r[0],
            target_r[1],
        )
        initial_protocol_update = mgs_protocol.update(
            now_s=time.perf_counter(),
            acknowledged_sequences=mgs_acknowledged_sequences,
        )
        publish_mgs_cue_0811(initial_protocol_update.cue_payload)
        for protocol_event in initial_protocol_update.events:
            paper_events.append({
                "event_unix_time_s": time.time(),
                "event_monotonic_time_s": protocol_event.get(
                    "event_monotonic_time_s", time.perf_counter()
                ),
                "event_type": protocol_event["event_type"],
                "event_detail_json": json_for_record({
                    key: value for key, value in protocol_event.items()
                    if key not in ("event_type", "event_monotonic_time_s")
                }),
            })

    try:
        while True:
            # 控制循环频率
            current_time = time.time()
            elapsed_time = current_time - last_loop_time
            
            if elapsed_time < target_period and r2g_q.empty():
                # 如果还没到时间，短暂休眠
                sleep_time = target_period - elapsed_time
                time.sleep(sleep_time)
                current_time = time.time()  # 更新时间
            
            last_loop_time = current_time
            
            # 检查是否按下了 'q' 键
            if check_for_q_key():
                runtime_stop_reason = "operator_requested_exit"
                logging.info("检测到 'q' 键，准备保存数据并退出...")
                break
            
            # Only SDK-valid eyes may enter the learned gaze channel. Invalid
            # samples are represented as normal gaze for policy fallback and
            # are never replaced by a default or latched screen coordinate.
            gaze_snapshot = dict(latest_gaze_data) if latest_gaze_data else {}
            validated_gaze = resolve_valid_gaze_0815(gaze_snapshot)
            pos_gaze = (
                list(validated_gaze.unity_xy)
                if validated_gaze.unity_xy is not None
                else [0.0, 0.0]
            )
            gaze_target_error = gaze_target_error_0815(
                [target["x"], target["y"]], validated_gaze, r_g
            )

            # 接收来自UR5的末端状态
            robot_state_sample_updated = False
            if use_robot and (not r2g_q.empty()):
                robot_state_queue_size_before_read = r2g_q.qsize()
                latest_robot_state, _ = drain_latest_robot_state_0811(r2g_q)
                if latest_robot_state is None:
                    continue
                state = latest_robot_state
                robot_state_sample_updated = True
                robot_state_received_unix_s = time.time()
                robot_state_received_monotonic_s = time.perf_counter()
                cursor_g = pos_r2g(r_r, r_g, pos_cg, pos_cr, [state["pose_x"], state["pose_y"]])
                current_K = np.asarray(
                    [state.get("K_0", current_K[0]), state.get("K_1", current_K[1]), state.get("K_2", current_K[2])],
                    dtype=float,
                )
                current_D = np.asarray(
                    [state.get("D_0", current_D[0]), state.get("D_1", current_D[1]), state.get("D_2", current_D[2])],
                    dtype=float,
                )
                current_M = np.asarray(
                    [state.get("M_0", current_M[0]), state.get("M_1", current_M[1]), state.get("M_2", current_M[2])],
                    dtype=float,
                )
                received_parameter_timestamp = state.get("param_update_received_monotonic_s")
                if (
                    received_parameter_timestamp is not None
                    and received_parameter_timestamp != last_seen_parameter_receipt_monotonic_s
                ):
                    last_seen_parameter_receipt_monotonic_s = received_parameter_timestamp
                    parameter_watchdog_anchor_monotonic_s = time.perf_counter()
                if stationary_active and stationary_recording_started_monotonic_s is None:
                    stationary_recording_started_monotonic_s = robot_state_received_monotonic_s
                    paper_events.append({
                        "event_unix_time_s": robot_state_received_unix_s,
                        "event_monotonic_time_s": robot_state_received_monotonic_s,
                        "event_type": "stationary_recording_started",
                        "event_detail_json": json_for_record({
                            "duration_s": stationary_recording_duration_s,
                            "target_pose_m_rad": task_start_pose.tolist(),
                        }),
                    })
            
            # 接收来自Unity的数据
            ## target
            try:
                # 处理TargetPosition消息
                if not stationary_active and not target_queue.empty():
                    try:
                        target_data = target_queue.get_nowait()
                        latest_target_message = dict(target_data)
                        if "x" in target_data and "y" in target_data:
                            target = {"x": target_data["x"], "y": target_data["y"]}
                            target_r = pos_g2r(r_r, r_g, pos_cg, pos_cr, [target["x"], target["y"]])
                    except Exception as e:
                        logging.error(f"处理TargetPosition消息时出错: {e}")

                # 处理TaskStage消息
                if not stationary_active and not task_stage_queue.empty():
                    try:
                        while not task_stage_queue.empty():
                            # 处理所有排队的TaskStage消息（确保不遗漏）
                            task_stage_data = task_stage_queue.get_nowait()
                            latest_task_stage_message = dict(task_stage_data)
                            if "stage" in task_stage_data:
                                task_stage = task_stage_data
                                logging.debug("接收到TaskStage变更: " + task_stage["stage"])
                                # stage id (0:IDLE, 1:nAnM, 2:nAaM, 3:aAnM, 4:aAaM, 5:FINISH)
                                if task_stage["stage"] == "IDLE":
                                    stage_id = 0
                                elif task_stage["stage"] == "nAnM":
                                    stage_id = 1
                                elif task_stage["stage"] == "nAaM":
                                    stage_id = 2
                                elif task_stage["stage"] == "aAnM":
                                    stage_id = 3
                                elif task_stage["stage"] == "aAaM":
                                    stage_id = 4
                                elif task_stage["stage"] == "FINISH":
                                    stage_id = 5
                    except Exception as e:
                        logging.error(f"处理TaskStage消息时出错: {e}")
                        
            except zmq.Again:
                # 没有数据可接收，这是正常情况
                pass
            except zmq.ZMQError as e:
                logging.error(f"接收Unity数据时ZMQ错误: {e}")
            except Exception as e:
                logging.error(f"接收Unity数据时未知错误: {e}")

            

            while not unity_event_queue.empty():
                try:
                    unity_event = unity_event_queue.get_nowait()
                    record_unity_event_0811(unity_event)
                except queue.Empty:
                    break

            if mgs_protocol is not None:
                protocol_now_s = time.perf_counter()
                current_tracking_error_m = float(np.linalg.norm(
                    np.asarray(target_r[:2], dtype=float)
                    - np.asarray(
                        [state.get("pose_x", 0.0), state.get("pose_y", 0.0)],
                        dtype=float,
                    )
                ))
                mgs_recent_tracking_errors.append(
                    (protocol_now_s, current_tracking_error_m)
                )
                while (
                    mgs_recent_tracking_errors
                    and mgs_recent_tracking_errors[0][0] < protocol_now_s - 0.55
                ):
                    mgs_recent_tracking_errors.popleft()
                recent_rows = [
                    (timestamp_s, error_m)
                    for timestamp_s, error_m in mgs_recent_tracking_errors
                    if timestamp_s >= protocol_now_s - 0.50
                ]
                recent_duration_s = (
                    recent_rows[-1][0] - recent_rows[0][0]
                    if len(recent_rows) >= 2 else 0.0
                )
                impedance_map = getattr(outer_bridge, "impedance_map", None)
                trigger_eligibility = evaluate_visual_trigger_eligibility_0816(
                    recent_tracking_errors_m=[row[1] for row in recent_rows],
                    recent_window_duration_s=recent_duration_s,
                    condition=args.outer_condition,
                    outer_mode=outer_decision.mode if outer_decision else None,
                    selection_branch=(
                        outer_decision.selection_branch if outer_decision else None
                    ),
                    reduction_hold_status=(
                        outer_decision.reduction_hold_status if outer_decision else None
                    ),
                    requested_delta_k=(
                        outer_decision.requested_delta_k if outer_decision else None
                    ),
                    current_k_n_per_m=float(state.get("K_0", current_K[0])),
                    lower_residual=float(
                        getattr(impedance_map, "lower_residual", -0.8)
                    ),
                    lower_stiffness_n_per_m=float(
                        getattr(impedance_map, "lower_stiffness_n_per_m", 300.0)
                    ),
                )
                protocol_update = mgs_protocol.update(
                    now_s=protocol_now_s,
                    acknowledged_sequences=mgs_acknowledged_sequences,
                    acknowledgement_details=mgs_acknowledgement_details,
                    visual_trigger_eligibility=trigger_eligibility,
                )
                publish_mgs_cue_0811(protocol_update.cue_payload)
                for protocol_event in protocol_update.events:
                    paper_events.append({
                        "event_unix_time_s": time.time(),
                        "event_monotonic_time_s": protocol_event.get(
                            "event_monotonic_time_s", protocol_now_s
                        ),
                        "event_type": protocol_event["event_type"],
                        "event_detail_json": json_for_record({
                            key: value for key, value in protocol_event.items()
                            if key not in ("event_type", "event_monotonic_time_s")
                        }),
                    })
                if protocol_update.terminate:
                    runtime_stop_reason = protocol_update.termination_reason
                    if runtime_stop_reason == "mgs_trial_complete":
                        time.sleep(0.05)
                    logging.info("0811 M/G/S protocol ended: %s", runtime_stop_reason)
                    break

            watchdog_now_s = time.perf_counter()
            if use_robot and (stationary_active or stage_id in (1, 2, 3, 4)):
                target_received_s = (
                    latest_target_message.get("_python_received_monotonic_s")
                    if latest_target_message else None
                )
                target_age_s = watchdog_now_s - (
                    float(target_received_s)
                    if target_received_s is not None
                    else runtime_watchdog_started_monotonic_s
                )
                robot_age_s = watchdog_now_s - (
                    float(robot_state_received_monotonic_s)
                    if robot_state_received_monotonic_s is not None
                    else runtime_watchdog_started_monotonic_s
                )
                stale_streams = []
                if not stationary_active and target_age_s >= 30.0:
                    stale_streams.append(f"unity_target:{target_age_s:.3f}s")
                if robot_age_s >= 30.0:
                    stale_streams.append(f"robot_state:{robot_age_s:.3f}s")
                if stale_streams:
                    runtime_stop_reason = "runtime_stream_timeout_30s:" + ",".join(stale_streams)
                    paper_events.append({
                        "event_unix_time_s": time.time(),
                        "event_monotonic_time_s": watchdog_now_s,
                        "event_type": "runtime_stream_watchdog_stopped",
                        "event_detail_json": json_for_record({
                            "reason": runtime_stop_reason,
                            "timeout_seconds": 30.0,
                            "target_age_s": target_age_s,
                            "robot_age_s": robot_age_s,
                        }),
                    })
                    logging.error("Stopping active robot run: %s", runtime_stop_reason)
                    break

                parameter_control_active = outer_active or commissioning_active
                if (
                    parameter_control_active
                    and parameter_watchdog_anchor_monotonic_s is not None
                    and watchdog_now_s - parameter_watchdog_anchor_monotonic_s >= 30.0
                ):
                    runtime_stop_reason = "parameter_receipt_timeout_30s"
                    paper_events.append({
                        "event_unix_time_s": time.time(),
                        "event_monotonic_time_s": watchdog_now_s,
                        "event_type": "parameter_receipt_watchdog_stopped",
                        "event_detail_json": json_for_record({
                            "reason": runtime_stop_reason,
                            "timeout_seconds": 30.0,
                            "last_receipt_monotonic_s": last_seen_parameter_receipt_monotonic_s,
                        }),
                    })
                    logging.error("Stopping active robot run: %s", runtime_stop_reason)
                    break

            try:
                if use_robot and not stationary_active:
                    g2r_q.put_nowait(target_r)
                    _target_log_counter += 1
                    if _target_log_counter % 2500 == 0:  # 约 50 秒一次
                        logging.debug("发送target给Robot:%f, %f", target_r[0], target_r[1])
            except:
                pass
            

            # 每10个循环发送一次数据副本给计算线程（约每0.2秒）
            data_send_counter += 1
            if data_send_counter >= 25:
                # 只发送最近50个点的数据
                if len(df_window) >= 150:
                    try:
                        # 发送最近50个点的数据，避免阻塞
                        data_queue.put_nowait(df_window[-150:])
                    except queue.Full:
                        pass  # 队列满时忽略
                data_send_counter = 0
            
            # 检查是否有新的偏差计算结果
            try:
                while not deviation_result_queue.empty():
                    result = deviation_result_queue.get_nowait()
                    e_m = result['e_m']
                    e_c = result['e_c']

                    # ── 自适应阈值：滑动窗口中位数 (Zimmerli et al. 2012) ──
                    if _use_adaptive_tau:
                        _em_history.append(e_m)
                        _ec_history.append(e_c)
                        if len(_em_history) > _ADAPTIVE_WINDOW:
                            _em_history.pop(0)
                            _ec_history.pop(0)
                        if len(_em_history) >= 50:  # 至少 1 秒数据
                            # motor 用固定外圈半径（Unity 指示器大圈），不依赖自适应
                            tau_cog = float(np.percentile(_ec_history, _ADAPTIVE_PERCENTILE))
                    # ─────────────────────────────────────────────────────

                    # Motor 判定：固定外圈半径 (物理坐标)
                    e_m_robot_instant = e_m / scale  # Unity px → robot meters
                    motor_good = e_m_robot_instant < MOTOR_OUTER_RING_M
                    cog_good = e_c < tau_cog

                    # ── 诊断日志: 每 50 次偏差更新打印一次 ──
                    _diag_counter += 1
                    if _diag_counter % 50 == 0:
                        logging.info(
                            "[MotorDiag] e_m=%.2f px e_m_robot=%.4f m motor_good=%s "
                            "e_c=%.2f px cog_good=%s state=%d tau_cog=%.2f",
                            e_m, e_m_robot_instant, motor_good,
                            e_c, cog_good, 
                            0 if (cog_good and motor_good) else (1 if (cog_good and not motor_good) else (2 if (not cog_good and motor_good) else 3)),
                            tau_cog,
                        )
                    # ────────────────────────────────

                    if cog_good and motor_good:
                        state_flag = 0  # nAnM: 运动好 + 专注
                    elif cog_good and not motor_good:
                        state_flag = 1  # nAaM: 运动差 + 专注
                    elif not cog_good and motor_good:
                        state_flag = 2  # aAnM: 运动好 + 分心
                    else:
                        state_flag = 3  # aAaM: 都差

                    # ── 修正后的映射表 ──
                    # difficulty 跟 motor: 能跟踪好→挑战；跟踪差→放水
                    # feedback 跟 cognitive: 分心→多引导；专注→少提示
                    # assistance 跟 motor: 跟踪差→多帮；跟踪好→放手
                    _sf_map = {
                        0: ('high',   'low',    'low'),     # nAnM: 最小安全辅助（自主意图）
                        1: ('low',    'medium', 'high'),    # nAaM: 运动差但专注
                        2: ('medium', 'high',   'low'),     # aAnM: 运动好但分心
                        3: ('low',    'high',   'high'),    # aAaM: 正常训练范围内高辅助
                    }
                    _dfa = _sf_map.get(state_flag, ('medium', 'medium', 'medium'))
                    mcts_difficulty = _dfa[0]
                    mcts_feedback = _dfa[1]
                    mcts_assistance = _dfa[2]

                    # ── 难度递增机制 (Krebs et al. 2003) ──
                    # 只跟 motor 走 (不与 gaze 挂钩): 持续外圈内跟踪 → 增阻
                    # 脱离外圈 → 降阻
                    if legacy_v9_control_enabled and motor_good:
                        if difficulty_nAnM_start is None:
                            difficulty_nAnM_start = current_time
                        elapsed_nAnM = current_time - difficulty_nAnM_start
                        if elapsed_nAnM >= difficulty_NANM_HOLD:
                            new_level = min(difficulty_level + 1, len(difficulty_D_offsets) - 1)
                            if new_level != difficulty_level:
                                difficulty_level = new_level
                                logging.info(
                                    "[Difficulty] motor_good %.1fs → level %d, D_offset=%.0f (Patton 2006 EA)",
                                    elapsed_nAnM, difficulty_level,
                                    difficulty_D_offsets[difficulty_level])
                            difficulty_nAnM_start = current_time
                    else:
                        if difficulty_nAnM_start is not None and difficulty_level > 0:
                            difficulty_level = max(difficulty_level - 1, 0)
                            logging.info(
                                "[Difficulty] left outer ring → level %d, D_offset=%.0f",
                                difficulty_level, difficulty_D_offsets[difficulty_level])
                        difficulty_nAnM_start = None
                    # ───────────────────────────────────

                    # D 偏移 fallback: SAC 禁用时直接应用 difficulty_D_offsets
                    if legacy_v9_control_enabled and difficulty_level != _last_d_level:
                        _last_d_level = difficulty_level
                        diff_d_offset = difficulty_D_offsets[difficulty_level]
                        baseline_D = np.array(
                            baseline_params.get(
                                "D",
                                [
                                    194.85571585149867,
                                    194.85571585149867,
                                    194.85571585149867,
                                ],
                            ),
                            dtype=float,
                        )
                        target_D = baseline_D + diff_d_offset
                        try:
                            cmd_q.put_nowait({
                                'type': 'update_params',
                                'K': current_K,
                                'D': target_D,
                                'M': current_M,
                            })
                            current_D = target_D
                            logging.info("[D-offset] difficulty=%d → D=%.0f", difficulty_level, target_D[0])
                        except queue.Full:
                            pass

                    # Trigger parameter transition if assistance changed
                    # (Skip when SAC active — let SAC control K)
                    if legacy_v9_control_enabled and mcts_assistance != last_mcts_assistance and not is_transitioning:
                        target_params = get_admittance_params_by_assistance_level(mcts_assistance)
                        is_transitioning = True
                        transition_start_time = current_time
                        start_params = get_admittance_params_by_assistance_level(last_mcts_assistance)
                        logging.info(f"state_flag={state_flag}: {last_mcts_assistance} -> {mcts_assistance}")
                        last_mcts_assistance = mcts_assistance
            except queue.Empty:
                pass
            except Exception as e:
                logging.error(f"获取偏差结果时出错: {e}")

            # 每3秒发送一次状态数据副本给mcts线程
            if legacy_v9_control_enabled:
                mct_data_send_counter += 1
                if mct_data_send_counter >= 150:
                    mcts_data = {
                        'state_flag':state_flag,
                        'e_c':e_c,
                        'e_m':e_m,
                        'timestamp':current_time
                    }
                    try:
                        mcts_in_q.put_nowait(mcts_data)
                        logging.info(f"向MCTS发送数据: state_flag={state_flag}, e_c={e_c:.4f}, e_m={e_m:.4f}")
                    except queue.Full:
                        pass
                    finally:
                        mct_data_send_counter = 0
                if not mcts_out_q.empty():
                    mcts_result = mcts_out_q.get()
                    action = mcts_result['action']
                    logging.info(f"接收到MCTS输出: 难度={action.difficulty}, 反馈={action.feedback}, 辅助={action.assistance}")
                    # 这里可以根据MCTS的输出执行相应的操作
                    # 更新MCTS动作状态
                    mcts_difficulty = action.difficulty
                    mcts_feedback = action.feedback
                    mcts_assistance = action.assistance
                    # 检查辅助级别是否发生变化，如果变化则开始渐变切换
                    if legacy_v9_control_enabled and mcts_assistance != last_mcts_assistance and not is_transitioning:
                        # 获取新的导纳控制参数
                        target_params = get_admittance_params_by_assistance_level(mcts_assistance)

                        # 开始渐变切换过程
                        is_transitioning = True
                        transition_start_time = current_time
                        start_params = get_admittance_params_by_assistance_level(last_mcts_assistance)

                        logging.info(f"开始渐变切换辅助级别: {last_mcts_assistance} -> {mcts_assistance}")
                        last_mcts_assistance = mcts_assistance
            # 处理参数渐变切换 (independent of MCTS)
            if legacy_v9_control_enabled and is_transitioning:
                elapsed_transition_time = current_time - transition_start_time
                progress = min(1.0, elapsed_transition_time / transition_duration)
                
                # 在当前参数和目标参数之间插值
                interpolated_params = interpolate_params(start_params, target_params, progress)
                
                # 发送插值后的参数到UR5控制器
                try:
                    cmd_q.put_nowait({
                        'type': 'update_params',
                        'K': interpolated_params['K'],
                        'D': interpolated_params['D'],
                        'M': interpolated_params['M']
                    })
                    current_K = interpolated_params['K']
                    current_D = interpolated_params['D']
                    current_M = interpolated_params['M']
                except queue.Full:
                    pass
                # 如果渐变完成，结束切换过程
                if progress >= 1.0:
                    is_transitioning = False
                    logging.info(f"辅助级别渐变切换完成: {last_mcts_assistance}")


            # ── 异常交互力保护（历史变量名保留 spasm）──
            # 使用原始力 (pre-Kalman, 从控制器 self.force_raw 传来)
            _hex_mag = float(np.sqrt(state.get("Hex_x", 0.0)**2 + state.get("Hex_y", 0.0)**2))
            if stationary_active and _hex_mag > SPASM_FORCE_THRESHOLD:
                runtime_stop_reason = "stationary_interaction_force_limit"
                paper_events.append({
                    "event_unix_time_s": time.time(),
                    "event_monotonic_time_s": time.perf_counter(),
                    "event_type": "stationary_recording_stopped",
                    "event_detail_json": json_for_record({
                        "reason": runtime_stop_reason,
                        "interaction_force_norm_n": _hex_mag,
                        "limit_n": SPASM_FORCE_THRESHOLD,
                    }),
                })
                logging.error("Stopping stationary recording: %s", runtime_stop_reason)
                break
            if not stationary_active and spasm_cooldown_counter > 0:
                spasm_cooldown_counter -= 1
                if spasm_cooldown_counter == 0 and spasm_active:
                    spasm_active = False
                    # 恢复保护触发前的 K，防止连续触发造成 K 指数叠加
                    if _pre_spasm_K is not None:
                        try:
                            cmd_q.put_nowait({
                                'type': 'update_params',
                                'K': _pre_spasm_K,
                                'D': current_D,
                                'M': current_M,
                            })
                            current_K = _pre_spasm_K
                            logging.info("[Spasm] cooldown ended — restored K to %.0f", _pre_spasm_K[0])
                        except queue.Full:
                            pass
                        _pre_spasm_K = None
                    else:
                        logging.info("[Spasm] cooldown ended — restoring normal control")
            if not stationary_active and not spasm_active and spasm_cooldown_counter == 0:
                if _hex_mag > SPASM_FORCE_THRESHOLD:
                    spasm_active = True
                    spasm_cooldown_counter = SPASM_COOLDOWN_STEPS
                    logging.warning(
                        "[Spasm] |Hex|=%.1f N > %.1f — activating safety K×%.0f for %.0f steps",
                        _hex_mag, SPASM_FORCE_THRESHOLD, SPASM_K_MULTIPLIER, SPASM_COOLDOWN_STEPS)
                    try:
                        _pre_spasm_K = current_K.copy()  # 保存原始值
                        safe_K = current_K * SPASM_K_MULTIPLIER
                        cmd_q.put_nowait({
                            'type': 'update_params',
                            'K': safe_K,
                            'D': current_D,
                            'M': current_M,
                        })
                        current_K = safe_K  # 同步本地记录
                    except queue.Full:
                        pass
            # ─────────────────────────────


            # V10 outer inference. Shadow mode never writes robot parameters.
            outer_decision_emitted = False
            outer_command_enqueued = False
            outer_command_enqueued_monotonic_s = None
            outer_stage_active = stage_id in (1, 2, 3, 4)
            if outer_bridge is not None:
                if outer_stage_active and not _outer_stage_was_active:
                    outer_bridge.reset()
                    outer_decision = None
                if outer_stage_active and (not use_robot or robot_state_sample_updated):
                    outer_sample = RealRobotObservableSample(
                        timestamp_s=float(
                            state.get("robot_monotonic_time_s", time.perf_counter())
                        ),
                        target_xy_m=np.asarray(target_r[:2], dtype=float),
                        endpoint_xy_m=np.asarray(
                            [state["pose_x"], state["pose_y"]], dtype=float
                        ),
                        gaze_relative_error=(
                            gaze_target_error.policy_relative_error
                        ),
                        interaction_force_xy_n=np.asarray(
                            [state.get("Hex_x", 0.0), state.get("Hex_y", 0.0)],
                            dtype=float,
                        ),
                        robot_command_force_xy_n=np.asarray(
                            [
                                state.get("command_fx", 0.0),
                                state.get("command_fy", 0.0),
                            ],
                            dtype=float,
                        ),
                        current_k_n_per_m=float(state.get("K_0", current_K[0])),
                    )
                    emitted = outer_bridge.step(outer_sample)
                    if emitted is not None:
                        outer_decision = emitted
                        outer_decision_emitted = True
                        target_parameters = emitted.parameters
                        if outer_active and use_robot and not spasm_active:
                            try:
                                enqueue_timestamp = time.perf_counter()
                                cmd_q.put_nowait({
                                    "type": "update_params",
                                    "K": target_parameters["K"],
                                    "D": target_parameters["D"],
                                    "M": target_parameters["M"],
                                    "recording_source": f"outer_{emitted.condition}",
                                    "recording_outer_decision_index": emitted.decision_index,
                                    "recording_enqueued_monotonic_s": enqueue_timestamp,
                                })
                                current_K = target_parameters["K"].copy()
                                current_D = target_parameters["D"].copy()
                                current_M = target_parameters["M"].copy()
                                outer_command_enqueued = True
                                outer_command_enqueued_monotonic_s = enqueue_timestamp
                                if parameter_watchdog_anchor_monotonic_s is None:
                                    parameter_watchdog_anchor_monotonic_s = enqueue_timestamp
                            except queue.Full:
                                logging.warning("V10 outer command queue is full; decision was not applied")
                        logging.info(
                            "[V10 outer %s/%s] decision=%d branch=%s delta_k=%s K=%.3f D=%.3f M=%.3f applied=%s",
                            emitted.condition,
                            args.outer_mode,
                            emitted.decision_index,
                            emitted.selection_branch,
                            emitted.requested_delta_k,
                            target_parameters["K"][0],
                            target_parameters["D"][0],
                            target_parameters["M"][0],
                            outer_command_enqueued,
                        )
                _outer_stage_was_active = outer_stage_active

            # 保存数据
            paper_now_unix_s = time.time()
            paper_now_monotonic_s = time.perf_counter()
            physical_sample_unix_s = float(
                state.get("robot_unix_time_s", paper_now_unix_s)
            )
            physical_sample_monotonic_s = float(
                state.get("robot_monotonic_time_s", paper_now_monotonic_s)
            )
            stage_is_recorded = stationary_active or stage_id in (1, 2, 3, 4)
            if stage_is_recorded and not paper_recording_active:
                paper_trace.reset()
                paper_trial_index += 1
                paper_events.append({
                    "event_unix_time_s": paper_now_unix_s,
                    "event_monotonic_time_s": paper_now_monotonic_s,
                    "event_type": "recorded_trial_started",
                    "event_detail_json": json_for_record({"trial_index": paper_trial_index, "stage_id": stage_id}),
                })
            elif not stage_is_recorded and paper_recording_active:
                paper_events.append({
                    "event_unix_time_s": paper_now_unix_s,
                    "event_monotonic_time_s": paper_now_monotonic_s,
                    "event_type": "recorded_trial_ended",
                    "event_detail_json": json_for_record({"trial_index": paper_trial_index, "stage_id": stage_id}),
                })
            paper_recording_active = stage_is_recorded

            if stage_id != last_recorded_stage_id:
                paper_events.append({
                    "event_unix_time_s": paper_now_unix_s,
                    "event_monotonic_time_s": paper_now_monotonic_s,
                    "event_type": "task_stage_changed",
                    "event_detail_json": json_for_record({"previous": last_recorded_stage_id, "current": stage_id}),
                })
                last_recorded_stage_id = stage_id
            if spasm_active != last_recorded_spasm_active:
                paper_events.append({
                    "event_unix_time_s": paper_now_unix_s,
                    "event_monotonic_time_s": paper_now_monotonic_s,
                    "event_type": "interaction_force_protection_changed",
                    "event_detail_json": json_for_record({"active": bool(spasm_active)}),
                })
                last_recorded_spasm_active = spasm_active

            if (
                (stationary_active or stage_id in (1, 2, 3, 4))
                and (not use_robot or robot_state_sample_updated)
            ):
                paper_fields = paper_trace.derive(RealRobotPaperSample(
                    unix_time_s=physical_sample_unix_s,
                    monotonic_time_s=physical_sample_monotonic_s,
                    target_xy_m=np.asarray(target_r[:2], dtype=float),
                    endpoint_xy_m=np.asarray([state["pose_x"], state["pose_y"]], dtype=float),
                    endpoint_velocity_xy_mps=np.asarray([state["linear_x"], state["linear_y"]], dtype=float),
                    interaction_force_xy_n=np.asarray([state.get("Hex_x", 0.0), state.get("Hex_y", 0.0)], dtype=float),
                    robot_command_force_xy_n=np.asarray([state.get("command_fx", 0.0), state.get("command_fy", 0.0)], dtype=float),
                ))
                commissioning_command_enqueued = False
                commissioning_update = None
                if k_neutral_commissioning is not None:
                    commissioning_update = k_neutral_commissioning.update(
                        now_s=paper_now_monotonic_s,
                        actual_k_n_per_m=float(state.get("K_0", current_K[0])),
                        actual_d_n_s_per_m=float(state.get("D_0", current_D[0])),
                        actual_m_kg=float(state.get("M_0", current_M[0])),
                        parameter_update_source=state.get("param_update_source"),
                        opposing_interaction_impulse_increment_n_s=float(
                            paper_fields["interaction_motion_negative_impulse_increment_n_s"]
                        ),
                        interaction_negative_work_increment_j=float(
                            paper_fields["interaction_negative_work_increment_j"]
                        ),
                        protection_active=bool(spasm_active),
                    )
                    for commissioning_event in commissioning_update.events:
                        paper_events.append({
                            "event_unix_time_s": paper_now_unix_s,
                            "event_monotonic_time_s": commissioning_event.get(
                                "event_monotonic_time_s", paper_now_monotonic_s
                            ),
                            "event_type": commissioning_event["event_type"],
                            "event_detail_json": json_for_record({
                                key: value
                                for key, value in commissioning_event.items()
                                if key not in ("event_type", "event_monotonic_time_s")
                            }),
                        })
                    if commissioning_update.command is not None:
                        command_spec = commissioning_update.command
                        command_k = np.full(3, command_spec["K"], dtype=float)
                        command_d = np.full(3, command_spec["D"], dtype=float)
                        command_m = np.full(3, command_spec["M"], dtype=float)
                        enqueue_timestamp = time.perf_counter()
                        try:
                            cmd_q.put_nowait({
                                "type": "update_params",
                                "K": command_k,
                                "D": command_d,
                                "M": command_m,
                                "recording_source": command_spec["source"],
                                "recording_enqueued_monotonic_s": enqueue_timestamp,
                            })
                            current_K = command_k
                            current_D = command_d
                            current_M = command_m
                            commissioning_command_enqueued = True
                            if parameter_watchdog_anchor_monotonic_s is None:
                                parameter_watchdog_anchor_monotonic_s = enqueue_timestamp
                            logging.info(
                                "[K-neutral] segment=%d role=%s K=%.0f D=%.3f M=%.0f enqueued",
                                command_spec["segment_index"],
                                command_spec["role"],
                                command_spec["K"],
                                command_spec["D"],
                                command_spec["M"],
                            )
                        except queue.Full:
                            commissioning_update = k_neutral_commissioning.stop(
                                "command_queue_full", paper_now_monotonic_s
                            )
                            for stop_event in commissioning_update.events:
                                paper_events.append({
                                    "event_unix_time_s": paper_now_unix_s,
                                    "event_monotonic_time_s": stop_event.get(
                                        "event_monotonic_time_s", paper_now_monotonic_s
                                    ),
                                    "event_type": stop_event["event_type"],
                                    "event_detail_json": json_for_record({
                                        key: value
                                        for key, value in stop_event.items()
                                        if key not in ("event_type", "event_monotonic_time_s")
                                    }),
                                })
                    commissioning_should_stop = commissioning_update.terminate
                    commissioning_stop_reason = commissioning_update.termination_reason
                left_gaze_x, left_gaze_y = gaze_pair(gaze_snapshot, "left_gaze_point_on_display_area")
                right_gaze_x, right_gaze_y = gaze_pair(gaze_snapshot, "right_gaze_point_on_display_area")
                target_received_monotonic_s = (
                    latest_target_message.get("_python_received_monotonic_s")
                    if latest_target_message else None
                )
                gaze_received_monotonic_s = gaze_snapshot.get("_python_received_monotonic_s")
                gaze_sample_updated = (
                    gaze_received_monotonic_s is not None
                    and gaze_received_monotonic_s != last_recorded_gaze_received_monotonic_s
                )
                target_sample_updated = (
                    target_received_monotonic_s is not None
                    and target_received_monotonic_s != last_recorded_target_received_monotonic_s
                )
                row = {"time":  time.time(), 
                    "target_x": target["x"], "target_y": target["y"],
                    "cursor_x": cursor_g[0], "cursor_y": cursor_g[1],
                    "Hex_x": state["Hex_x"], "Hex_y": state["Hex_y"],
                    "Hex_z": state.get("Hex_z", 0.0),
                    "force_norm": state["force_norm"],
                    "command_fx": state.get("command_fx", 0.0),
                    "command_fy": state.get("command_fy", 0.0),
                    "command_fz": state.get("command_fz", 0.0),
                    "command_force_norm": state.get("command_force_norm", 0.0),
                    "linear_x": state["linear_x"],
                    "linear_y": state["linear_y"], "linear_z": state["linear_z"],
                    "pose_x": state["pose_x"], "pose_y": state["pose_y"],
                    "pose_z": state["pose_z"], "pose_rx": state["pose_rx"],
                    "pose_ry": state["pose_ry"], "pose_rz": state["pose_rz"],
                    "Gaze_x": pos_gaze[0], "Gaze_y": pos_gaze[1],
                    "left_pupil_diameter": gaze_snapshot.get('left_pupil_diameter'),
                    "right_pupil_diameter": gaze_snapshot.get('right_pupil_diameter'),
                    "stage_id":stage_id, "state_flag": state_flag,"e_c": e_c, "e_m":e_m,
                    "I_FB": I_FB, "I_ASST": I_ASST,
                    "mcts_difficulty": mcts_difficulty, "mcts_feedback": mcts_feedback, "mcts_assistance": mcts_assistance,
                    "difficulty_level": difficulty_level,
                    "K_0": float(state.get("K_0", current_K[0])),
                    "K_1": float(state.get("K_1", current_K[1])),
                    "K_2": float(state.get("K_2", current_K[2])),
                    "D_0": float(state.get("D_0", current_D[0])),
                    "D_1": float(state.get("D_1", current_D[1])),
                    "D_2": float(state.get("D_2", current_D[2])),
                    "M_0": float(state.get("M_0", current_M[0])),
                    "M_1": float(state.get("M_1", current_M[1])),
                    "M_2": float(state.get("M_2", current_M[2])),
                    "outer_condition": args.outer_condition,
                    "outer_runtime_mode": args.outer_mode if outer_bridge is not None else "off",
                    "outer_decision_emitted": outer_decision_emitted,
                    "outer_command_enqueued": outer_command_enqueued,
                    "outer_decision_index": outer_decision.decision_index if outer_decision else None,
                    "outer_task_mode": outer_decision.mode if outer_decision else None,
                    "outer_selection_branch": outer_decision.selection_branch if outer_decision else None,
                    "outer_requested_delta_k": outer_decision.requested_delta_k if outer_decision else None,
                    "outer_requested_normalized_action": outer_decision.requested_normalized_action if outer_decision else None,
                    "outer_block_median_tracking_error_m": outer_decision.block_median_tracking_error_m if outer_decision else None,
                    "outer_target_K_0": float(outer_decision.parameters["K"][0]) if outer_decision else None,
                    "outer_target_D_0": float(outer_decision.parameters["D"][0]) if outer_decision else None,
                    "outer_target_M_0": float(outer_decision.parameters["M"][0]) if outer_decision else None,
                    "outer_checkpoint_sha256": outer_decision.checkpoint_sha256 if outer_decision else None,
                }
                row.update(paper_fields)
                if k_neutral_commissioning is not None:
                    row.update(k_neutral_commissioning.snapshot(paper_now_monotonic_s))
                    row["commissioning_command_enqueued"] = commissioning_command_enqueued
                if mgs_protocol is not None:
                    row.update(mgs_protocol.snapshot(paper_now_monotonic_s))
                row.update({
                    "paper_trial_index": paper_trial_index,
                    "record_key": record_key,
                    "participant_id": args.participant_id,
                    "participant_initials": args.participant_initials,
                    "task_id": args.task_id,
                    "visit_number": args.visit_number,
                    "williams_sequence": args.williams_sequence,
                    "experiment_position": args.experiment_position,
                    "controller_blind_code": args.controller_blind_code,
                    "trial_number": args.trial_number,
                    "attempt_number": args.attempt_number,
                    "supersedes_attempt_number": args.supersedes_attempt_number,
                    "repeat_reason": args.repeat_reason,
                    "run_purpose": args.run_purpose,
                    "analysis_selection_policy": args.analysis_selection_policy,
                    "analysis_selection_override": args.analysis_selection_override,
                    "start_quadrant": args.start_quadrant,
                    "event_order": args.event_order,
                    "robot_calibration_id": args.robot_calibration_id,
                    "gaze_calibration_id": args.gaze_calibration_id,
                    "interaction_force_interpretation": "participant_interface_contribution_proxy_not_active_force_ground_truth",
                    "interaction_force_sign_requires_bench_verification": False,
                    "robot_state_received_unix_s": robot_state_received_unix_s,
                    "robot_state_received_monotonic_s": robot_state_received_monotonic_s,
                    "robot_state_queue_size_before_read": robot_state_queue_size_before_read,
                    "robot_state_source_unix_s": state.get("robot_unix_time_s"),
                    "robot_state_source_monotonic_s": state.get("robot_monotonic_time_s"),
                    "robot_state_age_at_record_s": (
                        paper_now_monotonic_s - float(state["robot_monotonic_time_s"])
                        if state.get("robot_monotonic_time_s") is not None else None
                    ),
                    "unity_target_received_unix_s": (
                        latest_target_message.get("_python_received_unix_s")
                        if latest_target_message else None
                    ),
                    "unity_target_received_monotonic_s": target_received_monotonic_s,
                    "unity_target_age_at_record_s": (
                        paper_now_monotonic_s - float(target_received_monotonic_s)
                        if target_received_monotonic_s is not None else None
                    ),
                    "unity_target_sample_updated": target_sample_updated,
                    "unity_target_message_json": json_for_record(latest_target_message),
                    "unity_task_stage_message_json": json_for_record(latest_task_stage_message),
                    "tobii_received_unix_s": gaze_snapshot.get("_python_received_unix_s"),
                    "tobii_received_monotonic_s": gaze_received_monotonic_s,
                    "tobii_age_at_record_s": (
                        paper_now_monotonic_s - float(gaze_received_monotonic_s)
                        if gaze_received_monotonic_s is not None else None
                    ),
                    "tobii_sample_updated": gaze_sample_updated,
                    "tobii_device_time_stamp": gaze_snapshot.get("device_time_stamp"),
                    "tobii_system_time_stamp": gaze_snapshot.get("system_time_stamp"),
                    "left_gaze_display_x": left_gaze_x,
                    "left_gaze_display_y": left_gaze_y,
                    "right_gaze_display_x": right_gaze_x,
                    "right_gaze_display_y": right_gaze_y,
                    "left_gaze_point_validity": gaze_snapshot.get("left_gaze_point_validity", gaze_snapshot.get("left_gaze_point_on_display_area_validity")),
                    "right_gaze_point_validity": gaze_snapshot.get("right_gaze_point_validity", gaze_snapshot.get("right_gaze_point_on_display_area_validity")),
                    "gaze_sample_valid": validated_gaze.valid,
                    "gaze_valid_eye_count": validated_gaze.valid_eye_count,
                    "left_pupil_validity": gaze_snapshot.get("left_pupil_validity"),
                    "right_pupil_validity": gaze_snapshot.get("right_pupil_validity"),
                    "gaze_target_error_x_unity": gaze_target_error.error_x_unity,
                    "gaze_target_error_y_unity": gaze_target_error.error_y_unity,
                    "gaze_target_error_norm_unity": gaze_target_error.error_norm_unity,
                    "gaze_target_relative_error": gaze_target_error.recorded_relative_error,
                    "gaze_policy_relative_error": gaze_target_error.policy_relative_error,
                    "interaction_force_protection_active": bool(spasm_active),
                    "interaction_force_protection_cooldown_steps": int(spasm_cooldown_counter),
                    "outer_observation_profile": outer_decision.observation_profile if outer_decision else None,
                    "outer_observation_order_json": json_for_record(outer_decision.observation_order) if outer_decision else None,
                    "outer_raw_observation_json": json_for_record(outer_decision.raw_observation) if outer_decision else None,
                    "outer_normalized_observation_json": json_for_record(outer_decision.normalized_observation) if outer_decision else None,
                    "outer_history_observations_json": json_for_record(outer_decision.history_observations) if outer_decision else None,
                    "outer_history_previous_actions_json": json_for_record(outer_decision.history_previous_actions) if outer_decision else None,
                    "outer_history_valid_json": json_for_record(outer_decision.history_valid) if outer_decision else None,
                    "outer_actor_normalized_target": outer_decision.actor_normalized_target if outer_decision else None,
                    "outer_recovery_normalized_target": outer_decision.recovery_normalized_target if outer_decision else None,
                    "outer_actor_residual_target": outer_decision.actor_residual_target if outer_decision else None,
                    "outer_recovery_residual_target": outer_decision.recovery_residual_target if outer_decision else None,
                    "outer_actor_tracking_first": outer_decision.actor_tracking_first if outer_decision else None,
                    "outer_actor_tracking_second": outer_decision.actor_tracking_second if outer_decision else None,
                    "outer_recovery_tracking_value": outer_decision.recovery_tracking_value if outer_decision else None,
                    "outer_actor_proposal_feasible": outer_decision.actor_proposal_feasible if outer_decision else None,
                    "outer_recovery_refined": outer_decision.recovery_refined if outer_decision else None,
                    "outer_inference_started_monotonic_s": outer_decision.inference_started_monotonic_s if outer_decision else None,
                    "outer_inference_completed_monotonic_s": outer_decision.inference_completed_monotonic_s if outer_decision else None,
                    "outer_inference_latency_s": outer_decision.inference_latency_s if outer_decision else None,
                    "outer_policy_selected_normalized_target": outer_decision.policy_selected_normalized_target if outer_decision else None,
                    "outer_policy_selected_residual_target": outer_decision.policy_selected_residual_target if outer_decision else None,
                    "outer_reduction_hold_status": outer_decision.reduction_hold_status if outer_decision else None,
                    "outer_base_B_normalized_target": outer_decision.base_B_normalized_target if outer_decision else None,
                    "outer_base_B_residual_target": outer_decision.base_B_residual_target if outer_decision else None,
                    "outer_processed_gaze_present": outer_decision.processed_gaze_present if outer_decision else None,
                    "outer_B_fallback_used": outer_decision.B_fallback_used if outer_decision else None,
                    "outer_short_feasible_candidate_count": outer_decision.short_feasible_candidate_count if outer_decision else None,
                    "outer_delayed_feasible_candidate_count": outer_decision.delayed_feasible_candidate_count if outer_decision else None,
                    "outer_causally_beneficial_candidate_count": outer_decision.causally_beneficial_candidate_count if outer_decision else None,
                    "outer_delayed_fallback_reason": outer_decision.delayed_fallback_reason if outer_decision else None,
                    "outer_command_enqueued_monotonic_s": outer_command_enqueued_monotonic_s,
                    "outer_decision_to_enqueue_latency_s": (
                        outer_command_enqueued_monotonic_s - outer_decision.inference_completed_monotonic_s
                        if outer_command_enqueued_monotonic_s is not None
                        and outer_decision is not None
                        and outer_decision.inference_completed_monotonic_s is not None
                        else None
                    ),
                })
                for inner_key, inner_value in state.items():
                    prefixed_key = f"inner_{inner_key}"
                    if isinstance(inner_value, (dict, list, tuple, np.ndarray)):
                        row[prefixed_key] = json_for_record(inner_value)
                    else:
                        row[prefixed_key] = inner_value
                if outer_decision_emitted:
                    paper_events.append({
                        "event_unix_time_s": paper_now_unix_s,
                        "event_monotonic_time_s": paper_now_monotonic_s,
                        "event_type": "outer_decision",
                        "event_detail_json": json_for_record({
                            "condition": outer_decision.condition,
                            "decision_index": outer_decision.decision_index,
                            "selection_branch": outer_decision.selection_branch,
                            "requested_delta_k": outer_decision.requested_delta_k,
                            "policy_selected_delta_k": outer_decision.policy_selected_residual_target,
                            "reduction_hold_status": outer_decision.reduction_hold_status,
                            "processed_gaze_present": outer_decision.processed_gaze_present,
                            "B_fallback_used": outer_decision.B_fallback_used,
                            "delayed_fallback_reason": outer_decision.delayed_fallback_reason,
                            "command_enqueued": outer_command_enqueued,
                        }),
                    })
                last_recorded_gaze_received_monotonic_s = gaze_received_monotonic_s
                last_recorded_target_received_monotonic_s = target_received_monotonic_s
                df_window.append(row)

                if (
                    stationary_active
                    and stationary_recording_started_monotonic_s is not None
                    and paper_now_monotonic_s - stationary_recording_started_monotonic_s
                    >= stationary_recording_duration_s
                ):
                    runtime_stop_reason = "stationary_recording_complete"
                    paper_events.append({
                        "event_unix_time_s": paper_now_unix_s,
                        "event_monotonic_time_s": paper_now_monotonic_s,
                        "event_type": "stationary_recording_completed",
                        "event_detail_json": json_for_record({
                            "duration_s": (
                                paper_now_monotonic_s
                                - stationary_recording_started_monotonic_s
                            ),
                            "record_count": len(df_window),
                        }),
                    })
                    logging.info(
                        "Stationary recording completed after %.3f s",
                        paper_now_monotonic_s - stationary_recording_started_monotonic_s,
                    )
                    break

                if commissioning_should_stop:
                    logging.info(
                        "K-neutral commissioning ended: %s",
                        commissioning_stop_reason,
                    )
                    break



            ''' 输出数据 '''
            # 向Unity发送cursor数据
            cursor_data = {'x':cursor_g[0],'y':cursor_g[1]}
            cursor_pub_socket.send_multipart([b"cursor", json.dumps(cursor_data).encode('utf-8')])
            # logging.debug('发送光标：%f, %f',cursor_g[0], cursor_g[1])
            # 每10个循环发送一次指标数据到Unity（约每0.2秒）
            # metrics_send_counter += 1
            # if metrics_send_counter >= 10:
                # 发布e_c和e_m数据，使用"metrics" topic
            metrics_data = {
                'e_c': float(e_c),
                'e_m': float(e_m),
                'difficulty_level': difficulty_level,
                'mcts_difficulty': mcts_difficulty,
                'state_flag': state_flag,
                'timestamp': current_time
            }
            try:
                cursor_pub_socket.send_multipart([b"metrics", json.dumps(metrics_data).encode('utf-8')])
            except Exception as e:
                logging.error(f"发布指标数据时出错: {e}")
            
            # This historical message changes Unity difficulty and feedback.
            # It must never be published by the 0811 V10 commissioning,
            # A/B/C/D, or M/G/S runtime.
            if legacy_v9_control_enabled:
                try:
                    mcts_action_data = {
                        'difficulty': mcts_difficulty,
                        'feedback': mcts_feedback,
                        'assistance': mcts_assistance,
                        'difficulty_level': difficulty_level,
                        'timestamp': current_time
                    }
                    cursor_pub_socket.send_multipart([b"mcts_action", json.dumps(mcts_action_data).encode('utf-8')])
                except Exception as e:
                    logging.error(f"发布MCTS动作数据时出错: {e}")
                
                # metrics_send_counter = 0

            

    except KeyboardInterrupt:
        runtime_stop_reason = runtime_stop_reason or "keyboard_interrupt"
        logging.info("接收到Ctrl+C中断信号")    
    except Exception as e:
        runtime_exception = f"{type(e).__name__}: {e}"
        runtime_stop_reason = runtime_stop_reason or "runtime_exception"
        logging.error(f"程序运行时发生异常: {e}")
        traceback.print_exc()
    finally:
        # 先停机器人，防止 RTDE 线程污染导致乱动
        if ur5 is not None:
            logging.info("正在停止机器人...")
            try:
                ur5.stop()
            except Exception as exc:
                robot_shutdown_error = f"{type(exc).__name__}: {exc}"
                runtime_stop_reason = runtime_stop_reason or "robot_shutdown_failed"
                logging.exception("Robot-first shutdown failed; preserving recorded data")
        
        logging.info("正在保存实验数据...")
        incremental_recorder.close()
        filename = save_data_to_excel(df_window, filename=run_primary_path)
        if filename:
            logging.info(f"数据已保存到: {filename}")
        else:
            logging.error("数据保存失败")
        manifest = {
            "phase_name": phase1_config.get("phase_name", "sim2real_phase1_baseline"),
            "task_start_pose_m_rad": task_start_pose.tolist(),
            "task_center_xy_m": task_start_pose[:2].tolist(),
            "automatic_start_pose_reset": (
                getattr(ur5, "start_pose_reset", None) if ur5 is not None else None
            ),
            "run_tag": args.run_tag,
            "record_key": record_key,
            "participant_id": args.participant_id,
            "participant_initials": args.participant_initials,
            "task_id": args.task_id,
            "visit_number": args.visit_number,
            "williams_sequence": args.williams_sequence,
            "experiment_position": args.experiment_position,
            "controller_blind_code": args.controller_blind_code,
            "trial_number": args.trial_number,
            "attempt_number": args.attempt_number,
            "supersedes_attempt_number": args.supersedes_attempt_number,
            "repeat_reason": args.repeat_reason,
            "run_purpose": args.run_purpose,
            "analysis_selection_policy": args.analysis_selection_policy,
            "analysis_selection_override": args.analysis_selection_override,
            "start_quadrant": args.start_quadrant,
            "event_order": args.event_order,
            "robot_calibration_id": args.robot_calibration_id,
            "gaze_calibration_id": args.gaze_calibration_id,
            "controller_impl": CONTROLLER_IMPL,
            "phase1_config_path": args.phase1_config,
            "phase1_config": phase1_config,
            "target_frequency_hz": target_frequency,
            "record_count": len(df_window),
            "started_at": run_started_at.isoformat(),
            "ended_at": datetime.datetime.now().isoformat(),
            "outer_condition": args.outer_condition,
            "outer_runtime_mode": args.outer_mode if outer_bridge is not None else "off",
            "outer_a_checkpoint": args.outer_a_checkpoint if args.outer_condition == "A" else None,
            "outer_a_checkpoint_sha256": (
                outer_bridge.checkpoint_sha256
                if outer_bridge is not None and args.outer_condition == "A"
                else None
            ),
            "expected_a_checkpoint_sha256": EXPECTED_A_CHECKPOINT_SHA256,
            "outer_b_checkpoint": args.outer_b_checkpoint if args.outer_condition == "B" else None,
            "outer_b_checkpoint_sha256": (
                outer_bridge.checkpoint_sha256
                if outer_bridge is not None and args.outer_condition == "B"
                else None
            ),
            "expected_b_checkpoint_sha256": EXPECTED_B_CHECKPOINT_SHA256,
            "outer_impedance_mapping": (
                outer_bridge.impedance_map.manifest()
                if outer_bridge is not None
                else None
            ),
            "outer_c_inside_k_n_per_m": 450.0,
            "outer_c_outside_k_n_per_m": 800.0,
            "outer_d_fixed_k_n_per_m": 450.0,
            "outer_d_fixed_d_n_s_per_m": 194.85571585149867,
            "outer_fixed_m_kg": 100.0,
            "outer_decision_interval_seconds": (
                outer_bridge.decision_interval_seconds if outer_bridge else None
            ),
            "commissioning_mode": args.commissioning_mode,
            "stationary_recording": {
                "required_duration_s": stationary_recording_duration_s,
                "started_monotonic_s": stationary_recording_started_monotonic_s,
                "completed": runtime_stop_reason == "stationary_recording_complete",
                "target_pose_m_rad": task_start_pose.tolist(),
                "unity_trajectory_applied": False,
                "outer_parameter_updates_enabled": False,
                "passive_rtde_force_sensor_only": True,
            } if stationary_active else None,
            "k_neutral_commissioning": (
                k_neutral_commissioning.manifest()
                if k_neutral_commissioning is not None else None
            ),
            "runtime_watchdog_seconds": 30.0,
            "runtime_stop_reason": runtime_stop_reason,
            "runtime_exception": runtime_exception,
            "robot_shutdown_error": robot_shutdown_error,
            "incremental_raw_recording": {
                "enabled": True,
                "flush_each_row": True,
                "fsync_interval_seconds": 0.25,
                "run_status_path": str(incremental_recorder.status_path),
                **incremental_recorder.trace_paths,
            },
            "experiment_protocol": args.experiment_protocol,
            "mgs_protocol": mgs_protocol.manifest() if mgs_protocol is not None else None,
            "paper_recording_schema_version": PAPER_SCHEMA_VERSION,
            "paper_measurement_coverage": MEASUREMENT_COVERAGE,
            "rtde_recording_configuration": os.path.abspath(
                RTDE_PAPER_RECORDING_CONFIG_0811
            ),
            "rtde_recording_configuration_sha256": sha256_file(
                RTDE_PAPER_RECORDING_CONFIG_0811
            ),
            "rtde_actual_current_as_torque_policy": (
                "version_gated_not_requested_by_baseline_recipe"
            ),
            "paper_recording_boundaries": {
                "interaction_force": "participant-interface contribution proxy; not voluntary patient-force ground truth",
                "power_sign": "force dot endpoint velocity; force sign must be verified in the bench smoke test",
                "joint_state": "one atomic background RTDE snapshot; no per-field robot query",
                "joint_current": "measured motor current; not relabelled as joint torque",
                "joint_target_moment": "controller target moment; not measured joint torque",
                "joint_actual_torque": "not fabricated; recorded only if a version-supported controller field is available",
                "emg": "not available and not inferred",
            },
        }
        if filename:
            try:
                for event_row in paper_events:
                    event_row.setdefault("record_key", record_key)
                    event_row.setdefault("participant_id", args.participant_id)
                    event_row.setdefault("participant_initials", args.participant_initials)
                    event_row.setdefault("task_id", args.task_id)
                    event_row.setdefault("trial_number", args.trial_number)
                    event_row.setdefault("attempt_number", args.attempt_number)
                    event_row.setdefault("outer_condition", args.outer_condition)
                decision_rows = [
                    row for row in df_window if row.get("outer_decision_emitted")
                ]
                run_complete = (
                    robot_shutdown_error is None
                    and runtime_exception is None
                    and (
                        runtime_stop_reason in (
                            "operator_requested_exit",
                            "keyboard_interrupt",
                            "stationary_recording_complete",
                            "mgs_trial_complete",
                        )
                        or commissioning_stop_reason == "sequence_complete"
                    )
                )
                gaze_audit_path = None
                gaze_audit_error = None
                try:
                    gaze_audit_path = write_gaze_input_audit_0815(
                        primary_path=filename,
                        rows=df_window,
                        decision_rows=decision_rows,
                        event_rows=paper_events,
                        condition=args.outer_condition,
                        run_complete=run_complete,
                    )
                    logging.info("Post-run gaze-input audit saved: %s", gaze_audit_path)
                    with open(gaze_audit_path, "r", encoding="utf-8") as audit_file:
                        gaze_audit = json.load(audit_file)
                    physical_gaze = gaze_audit["physical_input"]
                    decision_gaze = gaze_audit["decision_input"]
                    logging.info(
                        "Gaze-input audit: valid=%d/%d rows (%.2f%%), "
                        "longest invalid=%.3fs, processed=%d, mismatches=%d",
                        physical_gaze["valid_gaze_rows"],
                        physical_gaze["sample_count"],
                        100.0 * (physical_gaze["valid_gaze_fraction"] or 0.0),
                        physical_gaze["longest_invalid_interval_s"],
                        decision_gaze["reconstructed_processed_gaze_decisions"],
                        decision_gaze["recorded_vs_reconstructed_mismatches"],
                    )
                    if args.outer_condition == "A":
                        action_gaze = gaze_audit["condition_a_action_path"]
                        logging.info(
                            "Condition-A gaze path: reductions=%d, executed below B=%d, "
                            "B fallbacks=%d, reductions without valid history=%d",
                            action_gaze["gaze_selected_reduction_decisions"],
                            action_gaze["gaze_reductions_executed_below_B_target"],
                            action_gaze["B_fallback_decisions"],
                            action_gaze[
                                "gaze_selected_reductions_without_valid_processor_history"
                            ],
                        )
                except Exception as audit_exc:
                    gaze_audit_error = (
                        f"{type(audit_exc).__name__}: {audit_exc}"
                    )
                    logging.exception(
                        "Post-run gaze-input audit failed without invalidating saved data"
                    )
                manifest["post_run_gaze_input_audit"] = {
                    "status": "written" if gaze_audit_path else "failed_nonblocking",
                    "path": gaze_audit_path,
                    "error": gaze_audit_error,
                    "especially_required_for_condition_A": True,
                }
                manifest_path = save_run_manifest(filename, manifest)
                sidecars = write_paper_sidecars(
                    primary_path=filename,
                    rows=df_window,
                    decision_rows=decision_rows,
                    event_rows=paper_events,
                    manifest_path=manifest_path,
                    existing_trace_paths=incremental_recorder.trace_paths,
                    extra_artifact_paths=(
                        [gaze_audit_path] if gaze_audit_path is not None else None
                    ),
                )
                logging.info("Paper-facing trace sidecars saved: %s", sidecars)
                incremental_recorder.mark_finalized(
                    complete=run_complete,
                    reason=runtime_stop_reason or commissioning_stop_reason,
                )
            except Exception as e:
                incremental_recorder.mark_finalization_failed(
                    f"finalization_failed:{type(e).__name__}:{e}"
                )
                logging.exception("Failed to save paper-facing trace sidecars: %s", e)
        else:
            incremental_recorder.mark_finalization_failed("final_excel_not_written")
        logging.info("程序已退出")
        
        # 恢复Unix/Linux系统的终端设置
        if os.name != 'nt':
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            except:
                pass
