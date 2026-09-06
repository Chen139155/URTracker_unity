"""Run the preregistered Stage 5 training suite with bounded parallelism."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _log(message: str) -> None:
    try:
        print(message, flush=True)
    except BrokenPipeError:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=(
            ROOT
            / "experiments"
            / "E1_training"
            / "stage5"
            / "experiment_manifest.json"
        ),
    )
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()
    if args.max_workers <= 0:
        raise ValueError("max-workers must be positive")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage_directory = args.manifest.parent
    status_path = stage_directory / "training_suite_status.json"
    training = manifest["training"]
    pending: list[dict[str, Any]] = []
    for condition_name, condition in manifest["conditions"].items():
        for seed in training["training_seeds"]:
            run_directory = (
                stage_directory / condition_name / f"seed_{seed}"
            )
            model_name = f"v10_{condition_name}_seed{seed}"
            completed_files = (
                run_directory / f"{model_name}.zip",
                run_directory / f"{model_name}.metadata.json",
                run_directory / f"{model_name}.config.json",
                run_directory / f"{model_name}.training.json",
            )
            pending.append(
                {
                    "condition": condition_name,
                    "seed": int(seed),
                    "condition_config": condition,
                    "directory": run_directory,
                    "model_name": model_name,
                    "completed_files": completed_files,
                }
            )

    status: dict[str, Any] = {
        "manifest": str(args.manifest),
        "started_at_utc": _utc_now(),
        "max_workers": args.max_workers,
        "runs": [],
    }
    active: list[dict[str, Any]] = []
    queue = pending.copy()
    failed = False

    while queue or active:
        while queue and len(active) < args.max_workers:
            run = queue.pop(0)
            run_directory: Path = run["directory"]
            run_directory.mkdir(parents=True, exist_ok=True)
            if all(path.exists() for path in run["completed_files"]):
                record = {
                    "condition": run["condition"],
                    "seed": run["seed"],
                    "status": "already_complete",
                    "directory": str(run_directory),
                    "finished_at_utc": _utc_now(),
                }
                status["runs"].append(record)
                _log(f"SKIP {run['condition']} seed={run['seed']}")
                continue

            condition = run["condition_config"]
            stdout_path = run_directory / "train.stdout.log"
            stderr_path = run_directory / "train.stderr.log"
            stdout_handle = stdout_path.open("w", encoding="utf-8")
            stderr_handle = stderr_path.open("w", encoding="utf-8")
            command = [
                sys.executable,
                str(ROOT / "scripts" / "train_v10.py"),
                "--timesteps",
                str(training["timesteps"]),
                "--seed",
                str(run["seed"]),
                "--episode-seconds",
                str(training["episode_seconds"]),
                "--output",
                str(run_directory),
                "--model-name",
                run["model_name"],
                "--training-profile",
                training["profile"],
                "--observation-profile",
                condition["observation_profile"],
                "--action-profile",
                condition["action_profile"],
                "--replay-prefill-steps",
                str(condition["replay_prefill_steps"]),
                "--quiet",
            ]
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=stdout_handle,
                stderr=stderr_handle,
            )
            active.append(
                {
                    **run,
                    "process": process,
                    "stdout_handle": stdout_handle,
                    "stderr_handle": stderr_handle,
                    "started_monotonic": time.monotonic(),
                    "started_at_utc": _utc_now(),
                    "command": command,
                }
            )
            _log(
                f"START {run['condition']} seed={run['seed']} "
                f"pid={process.pid}"
            )

        time.sleep(2.0)
        for run in active.copy():
            return_code = run["process"].poll()
            if return_code is None:
                continue
            run["stdout_handle"].close()
            run["stderr_handle"].close()
            duration = time.monotonic() - run["started_monotonic"]
            record = {
                "condition": run["condition"],
                "seed": run["seed"],
                "status": "complete" if return_code == 0 else "failed",
                "return_code": return_code,
                "directory": str(run["directory"]),
                "model_name": run["model_name"],
                "started_at_utc": run["started_at_utc"],
                "finished_at_utc": _utc_now(),
                "duration_seconds": duration,
                "command": run["command"],
            }
            status["runs"].append(record)
            active.remove(run)
            failed = failed or return_code != 0
            _log(
                f"{record['status'].upper()} {run['condition']} "
                f"seed={run['seed']} duration={duration:.1f}s"
            )
            _write_status(status_path, status)

    status["finished_at_utc"] = _utc_now()
    status["all_runs_complete"] = not failed and len(status["runs"]) == len(
        pending
    )
    _write_status(status_path, status)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
