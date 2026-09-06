"""Read-only diagnosis of maximum-assistance collapse in complete 10 Hz B."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_v10_10hz_final_b as final_b  # noqa: E402
from v10_candidates.continuous_task_first_sac import _critic_last_values  # noqa: E402


RUN = ROOT / "reports" / "V10_10HZ_FINAL_B_CORRECT_CONFIG_20260814"
RESUME = RUN / "resume_state.pt"
CHECKPOINT = RUN / "final_B_10hz.checkpoint.pt"
REPORT = RUN / "endpoint_collapse_diagnosis.json"
TRANSITIONS_PER_EPOCH = 17_712
EPISODE_TRANSITIONS = 246
EPOCHS = 12
HORIZON = 40
GAMMA = 0.9897937816869885
THERAPY_MODE = 2
GRID_POINTS = 65


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _epoch_distributions(arrays: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = []
    for epoch in range(EPOCHS):
        start = epoch * TRANSITIONS_PER_EPOCH
        stop = start + TRANSITIONS_PER_EPOCH
        mask = arrays["modes"][start:stop] == THERAPY_MODE
        actions = arrays["actions"][start:stop, 0][mask]
        rows.append(
            {
                "epoch": epoch + 1,
                "therapy_transition_count": int(actions.size),
                "mean_normalized_action": float(np.mean(actions)),
                "exact_maximum_fraction": float(np.mean(np.isclose(actions, 1.0))),
            }
        )
    return rows


def _randomized_epoch_returns(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    rewards = arrays["therapeutic_rewards"]
    actions = arrays["actions"][:, 0]
    modes = arrays["modes"]
    edges = np.asarray([-1.000001, -0.6, -0.2, 0.2, 0.6, 1.000001])
    labels = ("very_low", "low", "middle", "high", "very_high")
    groups: list[list[tuple[float, float]]] = [[] for _ in labels]
    discounts = GAMMA ** np.arange(HORIZON, dtype=np.float64)
    for index in range(TRANSITIONS_PER_EPOCH):
        position = index % EPISODE_TRANSITIONS
        if modes[index] != THERAPY_MODE or position + HORIZON > EPISODE_TRANSITIONS:
            continue
        bin_index = int(np.searchsorted(edges, actions[index], side="right") - 1)
        if not 0 <= bin_index < len(labels):
            continue
        return_4s = float(
            np.dot(
                discounts,
                rewards[index : index + HORIZON].astype(np.float64),
            )
        )
        groups[bin_index].append((float(rewards[index]), return_4s))
    return {
        label: {
            "normalized_action_range": [float(edges[index]), float(edges[index + 1])],
            "count": len(values),
            "immediate_reward_mean": float(np.mean([row[0] for row in values])),
            "discounted_4s_return_mean": float(np.mean([row[1] for row in values])),
            "discounted_4s_return_median": float(np.median([row[1] for row in values])),
        }
        for index, (label, values) in enumerate(zip(labels, groups, strict=True))
    }


def _sample_final_epoch(arrays: dict[str, np.ndarray]) -> np.ndarray:
    start = (EPOCHS - 1) * TRANSITIONS_PER_EPOCH
    selected: list[int] = []
    for ability in ("0.20", "0.50", "0.80"):
        for branch in ("stable", "challenge_responsive", "persistent_low"):
            candidates = np.asarray(
                [
                    index
                    for index in range(start, EPOCHS * TRANSITIONS_PER_EPOCH)
                    if arrays["modes"][index] == THERAPY_MODE
                    and f"ability={ability}" in str(arrays["cell_keys"][index])
                    and f"branch={branch}" in str(arrays["cell_keys"][index])
                ],
                dtype=np.int64,
            )
            if candidates.size < 48:
                raise RuntimeError("final epoch does not contain 48 therapy states per cell")
            selected.extend(
                candidates[np.linspace(0, candidates.size - 1, 48, dtype=int)].tolist()
            )
    return np.asarray(selected, dtype=np.int64)


def _network_audit(
    arrays: dict[str, np.ndarray], checkpoint: dict[str, Any]
) -> dict[str, Any]:
    learner = final_b._new_b(final_b.no_gaze._no_gaze_config(), device="cuda")
    learner.load_inference_state(checkpoint["learner"])
    indices = _sample_final_epoch(arrays)
    grid = torch.linspace(-1.0, 1.0, GRID_POINTS, device="cuda")
    records: list[dict[str, Any]] = []
    for start in range(0, indices.size, 24):
        batch_indices = indices[start : start + 24]
        observations = torch.as_tensor(
            arrays["observations"][batch_indices], device="cuda"
        )
        previous = torch.as_tensor(
            arrays["previous_actions"][batch_indices], device="cuda"
        )
        valid = torch.as_tensor(arrays["valid"][batch_indices], device="cuda")
        batch = batch_indices.size
        repeated_observations = observations[:, None].expand(
            -1, GRID_POINTS, -1, -1
        ).reshape(batch * GRID_POINTS, 40, 12)
        repeated_previous = previous[:, None].expand(
            -1, GRID_POINTS, -1, -1
        ).reshape(batch * GRID_POINTS, 40, 1)
        repeated_valid = valid[:, None].expand(-1, GRID_POINTS, -1).reshape(
            batch * GRID_POINTS, 40
        )
        candidate_actions = grid[None, :, None].expand(batch, -1, -1).reshape(
            batch * GRID_POINTS, 1
        )
        with torch.no_grad():
            tracking_first, tracking_second = _critic_last_values(
                learner.tracking_critics,
                repeated_observations,
                repeated_previous,
                repeated_valid,
                candidate_actions,
            )
            value_first, value_second = _critic_last_values(
                learner.therapeutic_critics,
                repeated_observations,
                repeated_previous,
                repeated_valid,
                candidate_actions,
            )
            actor_action, _ = learner._actor_action(
                observations, previous, valid, deterministic=True
            )
            actor_tracking_first, actor_tracking_second = _critic_last_values(
                learner.tracking_critics,
                observations,
                previous,
                valid,
                actor_action,
            )
        tracking = torch.maximum(tracking_first, tracking_second).reshape(
            batch, GRID_POINTS
        )
        therapeutic = torch.minimum(value_first, value_second).reshape(
            batch, GRID_POINTS
        )
        feasible = tracking <= 0.0
        masked = torch.where(
            feasible, therapeutic, torch.full_like(therapeutic, -torch.inf)
        )
        selected = torch.argmax(masked, dim=1)
        actor_feasible = torch.maximum(
            actor_tracking_first, actor_tracking_second
        ) <= 0.0
        for offset, replay_index in enumerate(batch_indices):
            records.append(
                {
                    "cell": str(arrays["cell_keys"][replay_index]),
                    "grid_selected_index": int(selected[offset]),
                    "maximum_grid_feasible": bool(feasible[offset, -1]),
                    "therapeutic_q_max_minus_min": float(
                        therapeutic[offset, -1] - therapeutic[offset, 0]
                    ),
                    "feasible_action_count": int(torch.sum(feasible[offset])),
                    "actor_normalized_action": float(actor_action[offset]),
                    "actor_tracking_feasible": bool(actor_feasible[offset]),
                }
            )

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "state_count": len(rows),
            "critic_grid_selects_exact_maximum_fraction": float(
                np.mean([row["grid_selected_index"] == GRID_POINTS - 1 for row in rows])
            ),
            "maximum_action_tracking_feasible_fraction": float(
                np.mean([row["maximum_grid_feasible"] for row in rows])
            ),
            "mean_therapeutic_q_max_minus_min": float(
                np.mean([row["therapeutic_q_max_minus_min"] for row in rows])
            ),
            "mean_feasible_action_count_of_65": float(
                np.mean([row["feasible_action_count"] for row in rows])
            ),
            "actor_normalized_action_mean": float(
                np.mean([row["actor_normalized_action"] for row in rows])
            ),
            "actor_above_0p9_fraction": float(
                np.mean([row["actor_normalized_action"] >= 0.9 for row in rows])
            ),
            "actor_tracking_feasible_fraction": float(
                np.mean([row["actor_tracking_feasible"] for row in rows])
            ),
        }

    result = {"all": summarize(records)}
    for ability in ("0.20", "0.50", "0.80"):
        result[f"ability_{ability}"] = summarize(
            [row for row in records if f"ability={ability}" in row["cell"]]
        )
    return result


def run(output: Path) -> dict[str, Any]:
    if output.exists():
        raise FileExistsError(output)
    if not torch.cuda.is_available():
        raise RuntimeError("the frozen network audit requires CUDA")
    resume = torch.load(RESUME, map_location="cpu", weights_only=False)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    arrays = resume["replay"]["arrays"]
    if len(arrays["actions"]) != EPOCHS * TRANSITIONS_PER_EPOCH:
        raise RuntimeError("unexpected complete replay size")
    epoch_rows = _epoch_distributions(arrays)
    result = {
        "scope": "read-only complete 10 Hz B endpoint-collapse diagnosis",
        "network_updates": 0,
        "simulation_sessions": 0,
        "checkpoint_modified": False,
        "source_resume": str(RESUME.resolve()),
        "source_resume_sha256": _sha256(RESUME),
        "source_checkpoint": str(CHECKPOINT.resolve()),
        "source_checkpoint_sha256": _sha256(CHECKPOINT),
        "epoch_therapy_action_distribution": epoch_rows,
        "randomized_epoch1_measured_reward_by_action": _randomized_epoch_returns(arrays),
        "frozen_final_network": _network_audit(arrays, checkpoint),
        "implementation_trace": {
            "deployed_therapy_action": "65-action feasible-grid argmax of therapeutic Critics",
            "bellman_next_therapy_action": "65-action feasible-grid argmax of target therapeutic Critics",
            "actor_output_used_as_deployed_therapy_action": False,
            "actor_output_used_as_bellman_next_therapy_action": False,
            "bellman_entropy_log_probability_for_selected_grid_action": 0.0,
            "source": "src/v10_candidates/continuous_task_first_sac.py:629,723",
        },
    }
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    result = run(args.output.resolve())
    print(
        json.dumps(
            {
                "epoch_therapy_action_distribution": result[
                    "epoch_therapy_action_distribution"
                ],
                "randomized_epoch1_measured_reward_by_action": result[
                    "randomized_epoch1_measured_reward_by_action"
                ],
                "frozen_final_network": result["frozen_final_network"],
                "implementation_trace": result["implementation_trace"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
