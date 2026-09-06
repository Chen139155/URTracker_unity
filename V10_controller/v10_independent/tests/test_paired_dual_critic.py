from __future__ import annotations

import numpy as np

from v10_candidates.paired_dual_critic import (
    centered_action_targets,
    fit_paired_recurrent_twin_critic,
    predict_twin_values,
)


def _data() -> tuple[np.ndarray, ...]:
    histories = 6
    actions = 3
    observations = np.zeros((histories, 5, 2), dtype=np.float32)
    previous = np.zeros((histories, 5, 1), dtype=np.float32)
    lengths = np.asarray([3, 4, 5, 3, 4, 5], dtype=np.int64)
    candidates = np.broadcast_to(
        np.asarray([[[-1.0], [0.0], [1.0]]], dtype=np.float32),
        (histories, actions, 1),
    ).copy()
    for index in range(histories):
        observations[index, : lengths[index], 0] = index / 10.0
        observations[index, : lengths[index], 1] = np.arange(lengths[index]) / 10.0
    outcomes = candidates[:, :, 0] * np.where(
        np.arange(histories)[:, None] % 2 == 0, 1.0, -1.0
    )
    return observations, previous, lengths, candidates, outcomes


def test_centered_targets_remove_history_offset_and_reverse_cost() -> None:
    outcomes = np.asarray([[10.0, 11.0, 12.0], [20.0, 21.0, 22.0]])
    reward, scale = centered_action_targets(outcomes, higher_is_better=True)
    cost, reused = centered_action_targets(
        outcomes, higher_is_better=False, scale=scale
    )
    np.testing.assert_allclose(np.mean(reward, axis=1), 0.0, atol=1e-7)
    np.testing.assert_allclose(cost, -reward, atol=1e-7)
    assert reused == scale


def test_paired_recurrent_twin_critic_fits_action_choice_signal() -> None:
    observations, previous, lengths, candidates, outcomes = _data()
    targets, _ = centered_action_targets(outcomes, higher_is_better=True)
    fit = fit_paired_recurrent_twin_critic(
        observations,
        previous,
        lengths,
        candidates,
        targets,
        train_indices=range(len(lengths)),
        seed=31,
        updates=300,
        learning_rate=1e-3,
    )
    assert fit.all_finite
    assert fit.final_loss < fit.initial_loss
    first, second, conservative = predict_twin_values(
        fit.model, observations, previous, lengths, candidates
    )
    assert first.shape == outcomes.shape
    assert second.shape == outcomes.shape
    assert np.all(np.isfinite(conservative))
    selected = np.argmax(conservative, axis=1)
    empirical = np.argmax(outcomes, axis=1)
    assert float(np.mean(selected == empirical)) >= 0.5
