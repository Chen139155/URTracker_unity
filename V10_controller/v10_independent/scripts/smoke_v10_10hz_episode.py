"""One zero-update process-local smoke for the isolated 10 Hz episode path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402


class TransitionCollector:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def add(self, **kwargs) -> None:
        self.rows.append(dict(kwargs))


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"smoke output already exists: {output}")
    output.mkdir(parents=True)
    config = legacy72.approved_simulation_config("A")
    scenario = legacy72.declared_training_scenarios(0)[0]
    seed = legacy72._seed(legacy72.SCHEDULER_SEED, 10, 0)
    env = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=seed,
        allowed_gaze_trials=legacy72.TRAIN_GAZE,
        record=True,
    )
    episode_root = output / "episode"
    episode_root.mkdir()
    recorder = mechanism.RunRecorder(root=episode_root)
    replay = TransitionCollector()
    try:
        episode = common.run_episode(
            env=env,
            config=config,
            learner=None,
            replay=replay,
            recorder=recorder,
            episode_index=0,
            split="stage0_zero_update_smoke",
            exploration_targets=common.persistent_exploration_targets(0),
            deterministic=False,
            reset_seed=seed,
        )
    finally:
        env.close()
        recorder.close()
    with np.load(recorder.decision_npz, allow_pickle=False) as decisions:
        recorded_indices = decisions["decision_index"].astype(int)
    with np.load(recorder.physical_npz, allow_pickle=False) as physical:
        physical_count = int(len(physical["time_seconds"]))
    margins = np.asarray(
        [row["tracking_signed_margin"] for row in replay.rows], dtype=float
    )
    gates = {
        "exact_250_decisions": recorded_indices.tolist() == list(range(250)),
        "exact_1250_physical_samples": physical_count == 1250,
        "exact_246_replay_transitions": len(replay.rows) == 246,
        "all_tracking_targets_finite": bool(
            margins.shape == (246,) and np.isfinite(margins).all()
        ),
        "history_is_40_steps": bool(all(
            np.asarray(row["observations"]).shape[0] == 40 for row in replay.rows
        )),
        "episode_summary_matches": int(episode["decision_count"]) == 250
        and int(episode["physical_step_count"]) == 1250
        and int(episode["replay_transition_count"]) == 246,
    }
    report = {
        "scope": "10 Hz zero-update complete-episode smoke",
        "timing": common.TIMING.manifest(),
        "learner_updates": 0,
        "episode": mechanism._compact_episode(episode),
        "replay_transition_count": len(replay.rows),
        "gates": gates,
        "all_passed": all(gates.values()),
    }
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.output.resolve())
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
