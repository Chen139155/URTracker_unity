# -*- coding: utf-8 -*-
"""SAC bridge configuration — single source of truth for Phase 1-B bridge layer."""

import os
import numpy as np

# ---------------------------------------------------------------------------
# Training-domain reference parameters (must match training env: K=250, D=94, M=40)
# Real-robot engineering reference is K=600, D=225, M=100; it was tuned in practice,
# not established by a formal transparency-calibration experiment.
# ---------------------------------------------------------------------------
BASELINE_K = np.array([250.0, 250.0, 250.0], dtype=np.float64)
BASELINE_D = np.array([94.0, 94.0, 94.0], dtype=np.float64)   # D/K=94/250=0.376 ≈ real 225/600
BASELINE_M = np.array([40.0, 40.0, 40.0], dtype=np.float64)

# ---------------------------------------------------------------------------
# SAC action space limits — v3.0 asymmetric (2026-05-21)
# Must match sac_residual_env.SACResidualEnvConfig
# ---------------------------------------------------------------------------
DELTA_K_LIM_POS = 1.00
DELTA_K_LIM_NEG = 0.40
DELTA_D_LIM_POS = 0.30
DELTA_D_LIM_NEG = 0.15
DELTA_M_LIM_POS = 0.40
DELTA_M_LIM_NEG = 0.20

# ---------------------------------------------------------------------------
# Observation normalisation scales (from training config)
# ---------------------------------------------------------------------------
TUNNEL_ERROR_NORM_SCALE = 0.35
TUNNEL_ERROR_RATE_SCALE = 0.02
DEFAULT_EM_SCALE = 4.0
DEFAULT_EC_SCALE = 4.0
HEX_SCALE = 30.0          # Normalisation for Hex force (N); ~max observed perturbation

# ---------------------------------------------------------------------------
# Model & runtime
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MODEL_PATH_DEFAULT = os.path.join(REPO_ROOT, "models", "sac_myoarm_v8.zip")

CONTROL_HZ = 50
SIM_DURATION_SEC = 25.0
BASELINE_WARMUP_STEPS = 500  # nominally 10 s @ 50 Hz; real duration follows the actual loop rate
ERROR_BUFFER_SIZE = 50       # sliding window for smoothed error (obs[8])

# ---------------------------------------------------------------------------
# Safety clipping (hard bounds on final params)
# ---------------------------------------------------------------------------
SAFETY_K_MIN = BASELINE_K * 0.3
SAFETY_K_MAX = BASELINE_K * 2.5   # policy-output bound; emergency K×4 is applied outside SACBridge
SAFETY_D_MIN = BASELINE_D * 0.3
SAFETY_D_MAX = BASELINE_D * 2.0
SAFETY_M_MIN = BASELINE_M * 0.3
SAFETY_M_MAX = BASELINE_M * 2.0
