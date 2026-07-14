# -*- coding: utf-8 -*-
"""SAC inference bridge — loads model, computes observations, outputs delta actions."""

from __future__ import annotations

import logging
import numpy as np
from typing import Dict, Optional, Tuple

from stable_baselines3 import SAC

from .sac_config import (
    BASELINE_K,
    BASELINE_D,
    BASELINE_M,
    TUNNEL_ERROR_NORM_SCALE,
    TUNNEL_ERROR_RATE_SCALE,
    DEFAULT_EM_SCALE,
    DEFAULT_EC_SCALE,
    HEX_SCALE,
    MODEL_PATH_DEFAULT,
    CONTROL_HZ,
    SIM_DURATION_SEC,
    BASELINE_WARMUP_STEPS,
    ERROR_BUFFER_SIZE,
    SAFETY_K_MIN,
    SAFETY_K_MAX,
    SAFETY_D_MIN,
    SAFETY_D_MAX,
    SAFETY_M_MIN,
    SAFETY_M_MAX,
)

logger = logging.getLogger(__name__)


class SACBridge:
    """Load a trained SAC residual model and produce `update_params` dicts.

    The model outputs ``[delta_k, delta_d, delta_m]``; the bridge maps these
    to final admittance parameters via::

        param = baseline_param * (1 + delta)

    Hard safety bounds are applied before returning.
    """

    def __init__(self, model_path: str | None = None, device: str = "cpu"):
        path = model_path or MODEL_PATH_DEFAULT
        logger.info("[SACBridge] Loading model from %s", path)
        self.model: SAC = SAC.load(path, device=device)
        # 确保模型与输入 dtype 一致 (float32)
        import torch
        self.model.policy.to(torch.float32)
        self._dt = 1.0 / float(CONTROL_HZ)

        # Observation state
        self.step_idx: int = 0
        self._prev_tunnel_error: float = 0.0

        # Smoothed error buffer (50-step sliding window, matches training env)
        self._error_buffer: list = []
        self._error_buf_size = ERROR_BUFFER_SIZE

        # Baseline warmup
        self._warmup_em: list = []
        self._warmup_ec: list = []
        self.baseline_ready: bool = False
        self.baseline_em_mean: float = 0.0
        self.baseline_ec_mean: float = 0.0
        self.baseline_em_std: float = 0.0
        self.baseline_ec_std: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(
        self,
        e_m: float,
        e_c: float,
        cursor_pos: Tuple[float, float],
        target_pos: Tuple[float, float],
        is_active: bool,
        hex_x: float = 0.0,
        hex_y: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """Run one inference step and return ``{'K', 'D', 'M'}`` update dict.

        During the warmup period (first *BASELINE_WARMUP_STEPS* calls) the
        bridge returns the baseline parameters unchanged while collecting
        ``e_m / e_c`` statistics for observation normalisation.

        Hex (hex_x, hex_y) is expected in sensor/base frame; it will be
        projected to trajectory-normal / trajectory-tangential components
        before being fed to the model.
        """
        # ── Hex 轨迹坐标系投影 (2026-05-20) ──
        # 将传感器坐标系下的原始力投影到轨迹参考系:
        #   hex_norm: 沿 cursor→target 方向 (法向, 影响跟踪误差)
        #   hex_tang: 垂直于 cursor→target 方向 (切向, 不影响误差)
        # 这与训练环境中的 ext_force_norm/ext_force_tang 对齐
        err_x = target_pos[0] - cursor_pos[0]
        err_y = target_pos[1] - cursor_pos[1]
        err_norm = float(np.sqrt(err_x**2 + err_y**2))
        if err_norm > 1e-6:
            nd_x = err_x / err_norm  # 法向单位向量 (指向目标)
            nd_y = err_y / err_norm
        else:
            nd_x, nd_y = 1.0, 0.0  # 退化情况
        td_x = -nd_y  # 切向单位向量 (逆时针旋转90°)
        td_y = nd_x

        hex_norm = hex_x * nd_x + hex_y * nd_y  # 力在法向的投影
        hex_tang = hex_x * td_x + hex_y * td_y  # 力在切向的投影
        # ─────────────────────────────────────

        obs = self._build_obs(e_m, e_c, cursor_pos, target_pos, is_active, hex_norm, hex_tang)

        # Warmup: collect normalisation stats, SAC does NOT run
        if not self.baseline_ready:
            self._warmup_em.append(float(e_m))
            self._warmup_ec.append(float(e_c))
            self.step_idx += 1
            if self.step_idx >= BASELINE_WARMUP_STEPS:
                self._finish_warmup()
            return dict(K=BASELINE_K.copy(), D=BASELINE_D.copy(), M=BASELINE_M.copy())

        # Post-warmup: SAC active
        # Update error buffer with SAC's own history (matches training distribution)
        tunnel_error = float(np.sqrt(
            (cursor_pos[0] - target_pos[0]) ** 2
            + (cursor_pos[1] - target_pos[1]) ** 2
        ))
        self._error_buffer.append(tunnel_error)
        if len(self._error_buffer) > self._error_buf_size:
            self._error_buffer.pop(0)

        self.step_idx += 1
        action, _ = self.model.predict(obs, deterministic=True)
        delta_k, delta_d, delta_m = float(action[0]), float(action[1]), float(action[2])

        # ── 诊断日志：每 50 步打印一次 observation 和 delta ──
        if self.step_idx % 50 == 0:
            logger.info(
                "[SACBridge diag] step=%d obs=[%.3f,%.3f,%.3f,%.3f,%.3f,%.0f,%.3f,%.3f,%.3f] "
                "delta=[%.4f,%.4f,%.4f] -> K=%.1f D=%.1f M=%.1f",
                self.step_idx,
                float(obs[0]), float(obs[1]), float(obs[2]), float(obs[3]),
                float(obs[4]), float(obs[5]), float(obs[6]), float(obs[7]), float(obs[8]),
                delta_k, delta_d, delta_m,
                float(BASELINE_K[0] * (1.0 + delta_k)),
                float(BASELINE_D[0] * (1.0 + delta_d)),
                float(BASELINE_M[0] * (1.0 + delta_m)),
            )
        # ──────────────────────────────────────────

        return self._apply_delta(delta_k, delta_d, delta_m)

    def reset(self):
        """Reset internal state for a new episode."""
        self.step_idx = 0
        self._prev_tunnel_error = 0.0
        self._error_buffer.clear()
        self._warmup_em.clear()
        self._warmup_ec.clear()
        self.baseline_ready = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_obs(self, e_m, e_c, cursor_pos, target_pos, is_active, hex_x=0.0, hex_y=0.0):
        tunnel_error = float(
            np.sqrt(
                (cursor_pos[0] - target_pos[0]) ** 2
                + (cursor_pos[1] - target_pos[1]) ** 2
            )
        )
        tunnel_error_rate = (tunnel_error - self._prev_tunnel_error) * CONTROL_HZ
        self._prev_tunnel_error = tunnel_error

        # Smoothed error (50-step sliding window mean)
        error_avg = float(np.mean(self._error_buffer)) if self._error_buffer else tunnel_error

        # Adaptive observation normalisation (matches training env _get_obs)
        if not self.baseline_ready:
            em_scale = DEFAULT_EM_SCALE
            ec_scale = DEFAULT_EC_SCALE
        else:
            em_scale = max(self.baseline_em_mean + 2.0 * self.baseline_em_std, 0.1)
            ec_scale = max(self.baseline_ec_mean + 2.0 * self.baseline_ec_std, 0.1)

        obs = np.array(
            [
                np.clip(float(e_m) / em_scale, 0.0, 1.0),
                np.clip(float(e_c) / ec_scale, 0.0, 1.0),
                np.clip(tunnel_error / TUNNEL_ERROR_NORM_SCALE, 0.0, 1.0),
                np.clip(self.step_idx * self._dt / SIM_DURATION_SEC, 0.0, 1.0),
                np.clip(tunnel_error_rate / TUNNEL_ERROR_RATE_SCALE, -1.0, 1.0),
                float(is_active),
                np.clip(float(hex_x) / HEX_SCALE, -1.0, 1.0),
                np.clip(float(hex_y) / HEX_SCALE, -1.0, 1.0),
                np.clip(error_avg / TUNNEL_ERROR_NORM_SCALE, 0.0, 1.0),  # obs[8] v6
            ],
            dtype=np.float32,
        )
        return obs

    def _apply_delta(self, delta_k, delta_d, delta_m):
        K = BASELINE_K * (1.0 + delta_k)
        D = BASELINE_D * (1.0 + delta_d)
        M = BASELINE_M * (1.0 + delta_m)

        K = np.clip(K, SAFETY_K_MIN, SAFETY_K_MAX)
        D = np.clip(D, SAFETY_D_MIN, SAFETY_D_MAX)
        M = np.clip(M, SAFETY_M_MIN, SAFETY_M_MAX)

        return dict(K=K, D=D, M=M)

    def _finish_warmup(self):
        self.baseline_em_mean = float(np.mean(self._warmup_em))
        self.baseline_em_std = float(np.std(self._warmup_em))
        self.baseline_ec_mean = float(np.mean(self._warmup_ec))
        self.baseline_ec_std = float(np.std(self._warmup_ec))
        self.baseline_ready = True
        logger.info(
            "[SACBridge] Warmup complete — em_mean=%.3f em_std=%.3f ec_mean=%.3f ec_std=%.3f",
            self.baseline_em_mean, self.baseline_em_std,
            self.baseline_ec_mean, self.baseline_ec_std,
        )
