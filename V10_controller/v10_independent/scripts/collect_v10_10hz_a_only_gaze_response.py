"""Expanded matched natural interactions for the A-only gaze response."""

from __future__ import annotations

import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import collect_v10_10hz_matched_complete_exploration as base  # noqa: E402
import train_v10_10hz_common as common  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402


SCHEDULES = tuple(range(12))
CONTRACT = ROOT / "docs" / "V10_10HZ_A_ONLY_GAZE_RESPONSE_CONTRACT.md"
ORIGINAL_ANALYZE = base._analyze


def _specs():
    specs = []
    episode = 0
    for context in base.CONTEXTS:
        for ability_index, ability in enumerate(base.ABILITIES):
            for schedule in SCHEDULES:
                schedule_index = (
                    15_000
                    + 1_000 * int(context["context"])
                    + 100 * ability_index
                    + schedule
                )
                targets = common.persistent_exploration_targets(schedule_index)
                environment_seed = legacy72._seed(
                    legacy72.SCENARIO_SEED,
                    15,
                    int(context["context"]),
                    ability_index,
                    schedule,
                )
                for branch in base.BRANCHES:
                    specs.append(
                        {
                            "episode_index": episode,
                            "context": dict(context),
                            "ability": ability,
                            "ability_index": ability_index,
                            "schedule": schedule,
                            "schedule_index": schedule_index,
                            "environment_seed": environment_seed,
                            "branch": branch,
                            "exploration_targets": targets.tolist(),
                        }
                    )
                    episode += 1
    return specs


def _analyze(completed, before_hash):
    report = ORIGINAL_ANALYZE(completed, before_hash)
    report["scope"] = "expanded matched natural interactions for A-only gaze response"
    report["contract"] = str(CONTRACT.resolve())
    report["gates"].pop("exact_36_complete_finite_sessions", None)
    report["gates"]["exact_144_complete_finite_sessions"] = (
        len(report["sessions"]) == 144
        and all(
            row["decision_count"] == common.TIMING.episode_decisions
            and row["episode"]["finite"]
            for row in report["sessions"]
        )
    )
    report["gates"]["at_least_six_responsive_consequences_each_ability"] = all(
        int(count) >= 6
        for count in report["responsive_response_counts_by_ability"].values()
    )
    report["gates"]["at_least_eight_qualified_gaze_sessions_each_cell"] = all(
        int(value["qualified_actionable_sessions"]) >= 8
        for value in report["cell_coverage"].values()
    )
    report["planned_training_exposure"] = {
        "sampler": "eight equal-cell shuffled passes",
        "per_cell_per_minibatch": 16,
        "exposure_per_transition": 8,
        "minimum_consequence_presentations_per_ability": {
            str(ability): int(count) * 8
            for ability, count in report[
                "responsive_response_counts_by_ability"
            ].items()
        },
        "role_weighting_or_duplication": False,
    }
    report["all_passed"] = all(report["gates"].values())
    return report


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    base.SCHEDULES = SCHEDULES
    base.CONTRACT = CONTRACT
    base._specs = _specs
    base._analyze = _analyze
    report = base.run(args.output.resolve(), args.workers)
    print(
        json.dumps(
            {
                "roles": report["replay_role_totals"],
                "responses": report["responsive_response_counts_by_ability"],
                "planned_exposure": report["planned_training_exposure"],
                "gates": report["gates"],
                "all_passed": report["all_passed"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
