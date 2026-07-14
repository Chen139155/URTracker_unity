# -*- coding: utf-8 -*-
' 重构 UNITY 与 python 的通信 '
__author__ = 'Chen Chen'
__date__ = '2025/01/28'
__version__ = '0.1'

import sys
import os
import argparse
main_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(main_dir, "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)
sys.path.append(os.path.join(main_dir, 'Dynamic_Learning'))
# main_zmq.py
import threading
import time
import numpy as np
import zmq
import json
# from UR5_admittance import Admittance_2022
from UR5_admittance.RL_admittance_test import AdmittanceForceMode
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
from sac_runtime import SACBridge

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
CONTROLLER_IMPL = "UR5_admittance.RL_admittance_test.AdmittanceForceMode"
DEFAULT_PHASE1_CONFIG_PATH = os.path.join(main_dir, "configs", "sim2real_phase1_baseline.json")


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
            "K": [600.0, 600.0, 600.0],
            "D": [225.0, 225.0, 225.0],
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
    latest_gaze_data = gaze_data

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

def zmq_message_receiver(socket, target_queue, task_stage_queue):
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
    parser.add_argument("--sac-model", default="", help="Path to SAC model zip (empty = SAC disabled)")
    parser.add_argument("--sac-mode", choices=["off", "shadow", "active"], default="off",
                        help="sac mode: off=disabled, shadow=predict only, active=inject delta")
    parser.add_argument("--sac-alpha", type=float, default=1.0,
                        help="Residual injection ratio: param = base + alpha * delta")
    args = parser.parse_args()

    setup_logger()
    phase1_config = load_phase1_config(args.phase1_config)
    setup_logger(debug=bool(phase1_config.get("debug_logging", True)))

    # 初始化参数
    r_g, r_r = 4.0, 0.08
    scale = r_g / r_r  # 50.0, Unity→robot 坐标缩放因子
    pos_cg, pos_cr = [0.0, 0.0], [0.6, -0.050]
    pos_gaze = [0.0,0.0]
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
    # 定义数据 Dataframe
    data_columns = ['time', 'target_x', 'target_y', 'cursor_x', 'cursor_y', 'Hex_x', 'Hex_y', 'Hex_z','force_norm', 'linear_x', 'linear_y', 'linear_z',
                    'pose_x', 'pose_y', 'pose_z', 'pose_rx', 'pose_ry', 'pose_rz','Gaze_x','Gaze_y', 'stage_id', 'congnitive_flag', 'motor_flag', 'I_FB', 'I_ASST']
    df = pd.DataFrame(columns=data_columns)

    # 数据窗口
    df_window = []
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
    current_K = np.array(baseline_params.get("K", [600.0, 600.0, 600.0]), dtype=float)
    current_D = np.array(baseline_params.get("D", [225.0, 225.0, 225.0]), dtype=float)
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
    zmq_thread = threading.Thread(target=zmq_message_receiver, 
                                args=(target_sub_socket, target_queue, task_stage_queue), 
                                daemon=True)
    zmq_thread.start()
    # 初始化UR5控制器
    g2r_q, r2g_q, cmd_q = queue.Queue(maxsize=10), queue.Queue(maxsize=10), queue.Queue(maxsize=10)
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
    }
    if use_robot:
        ur5 = AdmittanceForceMode(
            adm_M=current_M,
            adm_D=current_D,
            adm_K=current_K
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
    if enable_mcts:
        mcts_thread = threading.Thread(target=mcts_thread_function, args=(mcts_in_q, mcts_out_q), daemon=True)
        mcts_thread.start()
    else:
        logging.info("MCTS disabled for phase1 baseline freeze")

    # SAC桥接初始化
    sac_bridge = None
    sac_mode = args.sac_mode
    sac_alpha = float(args.sac_alpha)
    if args.sac_model:
        try:
            sac_bridge = SACBridge(model_path=args.sac_model, device="cpu")
            sac_bridge.reset()
            logging.info("SAC bridge initialized, mode=%s, alpha=%.2f", sac_mode, sac_alpha)
        except Exception as e:
            logging.warning("SAC bridge init failed, continuing without SAC: %s", e)
    else:
        logging.info("SAC disabled (no --sac-model provided)")

    if use_robot:
        # 不立即发送 target —— 先等 Unity 就绪再对齐校准时间
        logging.info("Robot initialized, waiting for Unity active stage signal...")
        unity_ready = False
        poll_start = time.time()
        while not unity_ready:
            while not task_stage_queue.empty():
                msg = task_stage_queue.get_nowait()
                stage = msg.get("stage", "")
                if stage in ("nAnM", "aAnM", "nAaM", "aAaM"):
                    unity_ready = True
                    logging.info("Unity active stage '%s' after %.1fs, starting trial", stage, time.time()-poll_start)
                    break
            if time.time() - poll_start > 120:
                logging.warning("Unity wait timeout (120s), proceeding anyway")
                break
            time.sleep(0.1)
        g2r_q.put_nowait(target_r)
        logging.info("Initial target sent: [%.3f, %.3f]", target_r[0], target_r[1])

    # 等待所有设备线程就绪
    time.sleep(float(phase1_config.get("startup_wait_sec", 10)))
    

    # 添加循环频率控制
    target_frequency = int(phase1_config.get("target_frequency_hz", 50))
    target_period = 1.0 / target_frequency  # 0.02秒
    last_loop_time = time.time()
    start_time = time.time()
    last_mcts_time = time.time()
    # 用于控制数据发送频率的计数器
    data_send_counter = 0
    mct_data_send_counter = 0
    _target_log_counter = 0  # DEBUG 日志降频

    # Unix/Linux系统需要设置终端为非阻塞模式
    if os.name != 'nt':
        try:
            old_settings = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        except:
            pass

    logging.info("程序已启动，按 'q' 键保存数据并退出")

    try:
        while True:
            # 控制循环频率
            current_time = time.time()
            elapsed_time = current_time - last_loop_time
            
            if elapsed_time < target_period:
                # 如果还没到时间，短暂休眠
                sleep_time = target_period - elapsed_time
                time.sleep(sleep_time)
                current_time = time.time()  # 更新时间
            
            last_loop_time = current_time
            
            # 检查是否按下了 'q' 键
            if check_for_q_key():
                logging.info("检测到 'q' 键，准备保存数据并退出...")
                break
            
            # 获取眼动仪数据
            if latest_gaze_data is not None:
                left_gaze = latest_gaze_data['left_gaze_point_on_display_area']
                right_gaze = latest_gaze_data['right_gaze_point_on_display_area']

                # 平均左右眼的注视点
                # TODO: 添加从unity json获取当前屏幕像素的长宽
                gaze_point_x = ((left_gaze[0] + right_gaze[0]) / 2-0.5) * 19.2 if left_gaze[0] > 0 and right_gaze[0] > 0 else None
                gaze_point_y = ((left_gaze[1] + right_gaze[1]) / 2-0.5) * 10.8 if left_gaze[1] > 0 and right_gaze[1] > 0 else None
                if gaze_point_x is not None and gaze_point_y is not None:
                    pos_gaze = [gaze_point_x, -gaze_point_y]

            # 接收来自UR5的末端状态
            if use_robot and (not r2g_q.empty()):
                state = r2g_q.get()
                cursor_g = pos_r2g(r_r, r_g, pos_cg, pos_cr, [state["pose_x"], state["pose_y"]])
            
            # 接收来自Unity的数据
            ## target
            try:
                # 处理TargetPosition消息
                if not target_queue.empty():
                    try:
                        target_data = target_queue.get_nowait()
                        if "x" in target_data and "y" in target_data:
                            target = {"x": target_data["x"], "y": target_data["y"]}
                            target_r = pos_g2r(r_r, r_g, pos_cg, pos_cr, [target["x"], target["y"]])
                    except Exception as e:
                        logging.error(f"处理TargetPosition消息时出错: {e}")

                # 处理TaskStage消息
                if not task_stage_queue.empty():
                    try:
                        while not task_stage_queue.empty():
                            # 处理所有排队的TaskStage消息（确保不遗漏）
                            task_stage_data = task_stage_queue.get_nowait()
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

            

            try:
                if use_robot:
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
                    if motor_good:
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
                    if sac_mode != "active" and difficulty_level != _last_d_level:
                        _last_d_level = difficulty_level
                        diff_d_offset = difficulty_D_offsets[difficulty_level]
                        baseline_D = np.array(baseline_params.get("D", [225.0, 225.0, 225.0]), dtype=float)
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
                    if mcts_assistance != last_mcts_assistance and not is_transitioning and sac_mode != "active":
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
            if enable_mcts:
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
                    if mcts_assistance != last_mcts_assistance and not is_transitioning and sac_mode != "active":
                        # 获取新的导纳控制参数
                        target_params = get_admittance_params_by_assistance_level(mcts_assistance)

                        # 开始渐变切换过程
                        is_transitioning = True
                        transition_start_time = current_time
                        start_params = get_admittance_params_by_assistance_level(last_mcts_assistance)

                        logging.info(f"开始渐变切换辅助级别: {last_mcts_assistance} -> {mcts_assistance}")
                        last_mcts_assistance = mcts_assistance
            # 处理参数渐变切换 (independent of MCTS)
            if is_transitioning:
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
            if spasm_cooldown_counter > 0:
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
            if not spasm_active and spasm_cooldown_counter == 0:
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


            # SAC推理（shadow/active模式）
            sac_delta_k = 0.0
            sac_delta_d = 0.0
            sac_delta_m = 0.0
            if sac_bridge is not None and sac_mode in ("shadow", "active"):
                is_active = 1.0 if stage_id == 1 else 0.0
                # Convert Unity coords → robot coords (scale factor r_g/r_r = 50)
                # Training env uses robot-scale errors (~0.16m); Unity-scale is 50× larger
                scale = r_g / r_r  # 50.0
                cursor_xy = (float(cursor_g[0]) / scale, float(cursor_g[1]) / scale)
                target_xy = (float(target["x"]) / scale, float(target["y"]) / scale)
                e_m_robot = e_m / scale
                e_c_robot = e_c / scale
                try:
                    params = sac_bridge.step(e_m_robot, e_c_robot, cursor_xy, target_xy, bool(is_active),
                                            hex_x=float(state.get("Hex_x", 0.0)),
                                            hex_y=float(state.get("Hex_y", 0.0)))
                    # Compute effective deltas from baseline (must match sac_config.py: [250,80,40])
                    sac_delta_k = float((params["K"][0] / 250.0) - 1.0)
                    sac_delta_d = float((params["D"][0] / 94.0) - 1.0)
                    sac_delta_m = float((params["M"][0] / 40.0) - 1.0)
                    if sac_mode == "active" and sac_bridge.baseline_ready:
                        # 难度 D 偏移: 长期 tracking 好 → 增阻 (Patton 2006 EA)
                        diff_d_offset = difficulty_D_offsets[difficulty_level]
                        # delta 作为百分比应用到固定基线 K=600/D=225/M=100，防止指数复合
                        blended_K = np.array([600.0, 600.0, 600.0]) * (1.0 + sac_delta_k * sac_alpha)
                        blended_D = (np.array([225.0, 225.0, 225.0]) + diff_d_offset) * (1.0 + sac_delta_d * sac_alpha)
                        blended_M = np.array([100.0, 100.0, 100.0]) * (1.0 + sac_delta_m * sac_alpha)
                        # 安全限幅：禁止 NaN/Inf/负数/超过基线 10 倍
                        if (np.all(np.isfinite(blended_K)) and np.all(blended_K > 0) and np.all(blended_K < 6000) and
                            np.all(np.isfinite(blended_D)) and np.all(blended_D > 0) and np.all(blended_D < 2250) and
                            np.all(np.isfinite(blended_M)) and np.all(blended_M > 0) and np.all(blended_M < 1000)):
                            try:
                                cmd_q.put_nowait({
                                    'type': 'update_params',
                                    'K': blended_K,
                                    'D': blended_D,
                                    'M': blended_M,
                                })
                                current_K = blended_K
                                current_D = blended_D
                                current_M = blended_M
                            except queue.Full:
                                pass
                        else:
                            logging.warning("[SAC] Bounds violated K=%s D=%s M=%s — skipped",
                                            blended_K, blended_D, blended_M)
                    if sac_bridge.baseline_ready:
                        logging.info(
                            "[SAC %s] delta_k=%.4f delta_d=%.4f delta_m=%.4f",
                            sac_mode, sac_delta_k, sac_delta_d, sac_delta_m,
                        )
                except Exception as sac_e:
                    logging.error("SAC step error: %s", sac_e)

            # 保存数据 (仅 Unity 活跃阶段 + SAC warmup 完成后)
            if stage_id in (1, 2, 3, 4) and (sac_bridge is None or sac_bridge.baseline_ready):
                row = {"time":  time.time(), 
                    "target_x": target["x"], "target_y": target["y"],
                    "cursor_x": cursor_g[0], "cursor_y": cursor_g[1],
                    "Hex_x": state["Hex_x"], "Hex_y": state["Hex_y"],
                    "force_norm": state["force_norm"], "linear_x": state["linear_x"],
                    "linear_y": state["linear_y"], "linear_z": state["linear_z"],
                    "pose_x": state["pose_x"], "pose_y": state["pose_y"],
                    "pose_z": state["pose_z"], "pose_rx": state["pose_rx"],
                    "pose_ry": state["pose_ry"], "pose_rz": state["pose_rz"],
                    "Gaze_x": pos_gaze[0], "Gaze_y": pos_gaze[1],
                    "left_pupil_diameter": latest_gaze_data['left_pupil_diameter'] if latest_gaze_data else None,
                    "right_pupil_diameter": latest_gaze_data['right_pupil_diameter'] if latest_gaze_data else None,
                    "stage_id":stage_id, "state_flag": state_flag,"e_c": e_c, "e_m":e_m,
                    "I_FB": I_FB, "I_ASST": I_ASST,
                    "mcts_difficulty": mcts_difficulty, "mcts_feedback": mcts_feedback, "mcts_assistance": mcts_assistance,
                    "difficulty_level": difficulty_level,
                    "K_0": float(current_K[0]), "K_1": float(current_K[1]), "K_2": float(current_K[2]),
                    "D_0": float(current_D[0]), "D_1": float(current_D[1]), "D_2": float(current_D[2]),
                    "M_0": float(current_M[0]), "M_1": float(current_M[1]), "M_2": float(current_M[2]),
                    "sac_delta_k": sac_delta_k, "sac_delta_d": sac_delta_d, "sac_delta_m": sac_delta_m,
                    "sac_mode": sac_mode,
                }
                df_window.append(row)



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
            
            # 发布MCTS动作数据，使用"mcts_action" topic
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
        logging.info("接收到Ctrl+C中断信号")    
    except Exception as e:
        logging.error(f"程序运行时发生异常: {e}")
        traceback.print_exc()
    finally:
        # 先停机器人，防止 RTDE 线程污染导致乱动
        if ur5 is not None:
            logging.info("正在停止机器人...")
            ur5.stop()
        
        logging.info("正在保存实验数据...")
        filename = save_data_to_excel(df_window)
        if filename:
            logging.info(f"数据已保存到: {filename}")
        else:
            logging.error("数据保存失败")
        manifest = {
            "phase_name": phase1_config.get("phase_name", "sim2real_phase1_baseline"),
            "run_tag": args.run_tag,
            "controller_impl": CONTROLLER_IMPL,
            "phase1_config_path": args.phase1_config,
            "phase1_config": phase1_config,
            "target_frequency_hz": target_frequency,
            "record_count": len(df_window),
            "started_at": datetime.datetime.fromtimestamp(start_time).isoformat(),
            "ended_at": datetime.datetime.now().isoformat(),
            "sac_model": args.sac_model if args.sac_model else None,
            "sac_mode": args.sac_mode,
            "sac_alpha": args.sac_alpha,
        }
        if filename:
            save_run_manifest(filename, manifest)
        logging.info("程序已退出")
        
        # 恢复Unix/Linux系统的终端设置
        if os.name != 'nt':
            try:
                termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old_settings)
            except:
                pass
