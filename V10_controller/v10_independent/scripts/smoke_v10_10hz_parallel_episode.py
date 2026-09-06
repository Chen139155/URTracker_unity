"""One spawned-worker smoke for the 10 Hz collection path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import collect_v10_10hz_parallel as parallel  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.device_continuous_task_first_sac import (  # noqa: E402
    DeviceContinuousTaskFirstSAC,
)
from v10_policy.outer_10hz_replay import Outer10HzLevelReplay  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    config = legacy72.approved_simulation_config("A")
    scenario = legacy72.declared_training_scenarios(0)[0]
    probe = common.single_scenario_env(
        config,
        scenario,
        scheduler_seed=legacy72.SCHEDULER_SEED,
        allowed_gaze_trials=legacy72.TRAIN_GAZE,
        record=False,
    )
    observation_dim = int(probe.observation_space.shape[0])
    probe.close()
    learner = DeviceContinuousTaskFirstSAC(
        observation_dim,
        action_contract=ActionContract(config.action_profile, parameter_mapping=config.impedance_parameter_mapping),
        seed=legacy72.TRAIN_SEED,
        gamma=common.TIMING.learner_gamma,
        hidden_dim=48,
        device="cpu",
    )
    level = legacy72.level_key(scenario)
    replay = Outer10HzLevelReplay(
        observation_dim, (level,), condition="A", seed=legacy72.TRAIN_SEED
    )
    items = parallel.build_work_items(
        scenarios=(scenario,),
        global_episode_start=0,
        shard_root=output / "episode_shards",
        split="stage1_process_smoke",
        exploration=True,
    )
    result = parallel.collect_parallel(
        config=config,
        learner=learner,
        replay=replay,
        items=items,
        allowed_gaze_trials=legacy72.TRAIN_GAZE,
        worker_count=1,
    )
    gates = {
        "one_episode": result["episode_count"] == 1,
        "exact_250_logged_decisions": result["logged_decision_count"] == 250,
        "exact_246_merged_transitions": result["replay_transition_count"] == 246,
        "exact_1250_physical_samples": result["physical_sample_count"] == 1250,
        "replay_has_40_step_history": replay.observations[: len(replay)].shape
        == (246, 40, observation_dim),
    }
    report = {"collection": result, "gates": gates, "all_passed": all(gates.values())}
    (output / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
