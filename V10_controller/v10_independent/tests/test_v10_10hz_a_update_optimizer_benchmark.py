from __future__ import annotations

from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_v10_10hz_a_update_optimizers as benchmark


def test_benchmark_uses_active_10hz_shapes_and_counts():
    assert benchmark.OBSERVATION_DIM == 13
    assert benchmark.BATCH_SIZE == 72
    assert benchmark.HISTORY_STEPS == 40
    assert benchmark.common.TIMING.episode_decisions == 250
    assert benchmark.common.TIMING.replay_decisions == 246


def test_ordered_batch_digest_is_deterministic_and_order_sensitive():
    first = [benchmark._batch(1), benchmark._batch(2)]
    second = [benchmark._batch(1), benchmark._batch(2)]
    reversed_order = list(reversed(second))
    assert benchmark._batch_digest(first) == benchmark._batch_digest(second)
    assert benchmark._batch_digest(first) != benchmark._batch_digest(reversed_order)


def test_batches_match_current_update_workload():
    batch = benchmark._batch(3)
    assert batch.observations.shape == (72, 40, 13)
    assert batch.actions.shape == (72, 1)
    assert np.isfinite(batch.observations).all()
