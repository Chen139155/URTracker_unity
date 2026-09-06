"""Bounded saved-replay validation of the repaired 10 Hz SAC Actor route."""

from __future__ import annotations

from dataclasses import asdict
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
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    _critic_last_values,
    continuous_recovery_search,
)
from v10_policy.outer_10hz_replay import Outer10HzLevelReplay  # noqa: E402


SOURCE = ROOT / "reports" / "V10_10HZ_FINAL_B_CORRECT_CONFIG_20260814" / "resume_state.pt"
OUTPUT = ROOT / "reports" / "V10_10HZ_ACTOR_ROUTE_SAVED_REPLAY_20260814" / "report.json"
EPOCH_TRANSITIONS = 17_712
UPDATES = 576
THERAPY_MODE = 2
FAILED_EPOCH2_EXACT_MAXIMUM_FRACTION = 0.937607


def _json_default(value: Any):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value).__name__)


def _first_epoch_replay(state: dict[str, Any]) -> Outer10HzLevelReplay:
    arrays = state["replay"]["arrays"]
    levels = tuple(dict.fromkeys(str(value) for value in arrays["cell_keys"][:EPOCH_TRANSITIONS]))
    if len(levels) != 72:
        raise RuntimeError(f"expected 72 first-epoch levels, got {len(levels)}")
    replay = Outer10HzLevelReplay(
        12,
        levels,
        condition="B",
        seed=final_b.legacy72.TRAIN_SEED,
        capacity=EPOCH_TRANSITIONS,
    )
    truncated = {
        "condition": "B",
        "cursor": 0,
        "size": EPOCH_TRANSITIONS,
        "rng_state": replay._rng.bit_generator.state,
        "sample_cycles": {},
        "role_offsets": {level: 0 for level in levels},
        "arrays": {
            name: values[:EPOCH_TRANSITIONS].copy()
            for name, values in arrays.items()
        },
    }
    replay.load_serializable_state(truncated)
    replay.reset_sample_cycles()
    return replay


def _evaluation_indices(arrays: dict[str, np.ndarray]) -> np.ndarray:
    selected: list[int] = []
    for ability in ("0.20", "0.50", "0.80"):
        for branch in ("stable", "challenge_responsive", "persistent_low"):
            candidates = np.asarray(
                [
                    index
                    for index in range(EPOCH_TRANSITIONS)
                    if arrays["modes"][index] == THERAPY_MODE
                    and f"ability={ability}" in str(arrays["cell_keys"][index])
                    and f"branch={branch}" in str(arrays["cell_keys"][index])
                ],
                dtype=np.int64,
            )
            if candidates.size < 48:
                raise RuntimeError("first epoch lacks 48 therapy states for a patient cell")
            selected.extend(candidates[np.linspace(0, candidates.size - 1, 48, dtype=int)])
    return np.asarray(selected, dtype=np.int64)


def _audit(learner: Any, arrays: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for start in range(0, indices.size, 72):
        chosen = indices[start : start + 72]
        observations = torch.as_tensor(arrays["observations"][chosen], device="cuda")
        previous = torch.as_tensor(arrays["previous_actions"][chosen], device="cuda")
        valid = torch.as_tensor(arrays["valid"][chosen], device="cuda")
        with torch.no_grad():
            actor, _ = learner._actor_action(
                observations, previous, valid, deterministic=True
            )
            recovery = continuous_recovery_search(
                learner.tracking_critics, observations, previous, valid
            ).actions
            first, second = _critic_last_values(
                learner.tracking_critics, observations, previous, valid, actor
            )
            feasible = torch.maximum(first, second) <= 0.0
            selected = torch.where(feasible[:, None], actor, recovery)
        for offset, replay_index in enumerate(chosen):
            records.append(
                {
                    "cell": str(arrays["cell_keys"][replay_index]),
                    "actor": float(actor[offset]),
                    "actor_feasible": bool(feasible[offset]),
                    "selected": float(selected[offset]),
                    "selection_branch": (
                        "qualified_continuous_actor"
                        if bool(feasible[offset])
                        else "therapy_tracking_override"
                    ),
                }
            )

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        actor = np.asarray([row["actor"] for row in rows])
        selected = np.asarray([row["selected"] for row in rows])
        return {
            "state_count": len(rows),
            "actor_mean": float(np.mean(actor)),
            "actor_median": float(np.median(actor)),
            "actor_above_0p9_fraction": float(np.mean(actor >= 0.9)),
            "actor_feasible_fraction": float(np.mean([row["actor_feasible"] for row in rows])),
            "selected_exact_maximum_fraction": float(np.mean(np.isclose(selected, 1.0))),
            "selection_branch_counts": {
                branch: sum(row["selection_branch"] == branch for row in rows)
                for branch in ("qualified_continuous_actor", "therapy_tracking_override")
            },
        }

    result = {"all": summarize(records)}
    for ability in ("0.20", "0.50", "0.80"):
        result[f"ability_{ability}"] = summarize(
            [row for row in records if f"ability={ability}" in row["cell"]]
        )
    return result


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    state = torch.load(SOURCE, map_location="cpu", weights_only=False)
    replay = _first_epoch_replay(state)
    arrays = replay.serializable_state()["arrays"]
    indices = _evaluation_indices(arrays)
    learner = final_b._new_b(final_b.no_gaze._no_gaze_config(), device="cuda")
    before = _audit(learner, arrays, indices)
    snapshots = []
    for update_index in range(1, UPDATES + 1):
        update = learner.update(replay.sample_equal(1))
        if not update.all_finite:
            raise RuntimeError(f"non-finite update at {update_index}")
        if update_index in (1, 288, UPDATES):
            snapshots.append({"update": update_index, **asdict(update)})
    after = _audit(learner, arrays, indices)
    gates = {
        "source_is_true_no_gaze_B": state["condition"] == "B",
        "exact_first_epoch_replay": len(replay) == EPOCH_TRANSITIONS,
        "exact_72_equal_levels": len(replay.declared_cells) == 72,
        "zero_gaze_roles": replay.counts_by_role()["gaze_actionable"] == 0
        and replay.counts_by_role()["gaze_consequence"] == 0,
        "exact_finite_updates": learner.update_count == UPDATES,
        "actor_route_reached_in_holdout": after["all"]["selection_branch_counts"][
            "qualified_continuous_actor"
        ]
        > 0,
        "below_observed_failed_epoch2_endpoint_fraction": after["all"][
            "actor_above_0p9_fraction"
        ]
        < FAILED_EPOCH2_EXACT_MAXIMUM_FRACTION,
    }
    report = {
        "scope": "bounded saved-replay validation of repaired Actor/Bellman route",
        "source": str(SOURCE.resolve()),
        "simulation_sessions": 0,
        "updates": UPDATES,
        "before": before,
        "after": after,
        "update_snapshots": snapshots,
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=False)
    OUTPUT.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=_json_default) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"after": after, "gates": gates, "all_passed": report["all_passed"]}, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
