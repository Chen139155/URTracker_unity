"""Evaluate every completed Stage 5 policy under the registered protocol."""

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
sys.path.insert(0, str(ROOT / "src"))

from v10_bridge.versions import (
    ACTION_CONTRACT_VERSION,
    OBSERVATION_CONTRACT_VERSION,
)
from v10_policy.model_metadata import ModelMetadata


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
    parser.add_argument("--bootstrap-resamples", type=int, default=5000)
    args = parser.parse_args()
    if args.max_workers <= 0:
        raise ValueError("max-workers must be positive")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    stage_directory = args.manifest.parent
    training = manifest["training"]
    evaluation = manifest["evaluation"]
    runs: list[dict[str, Any]] = []
    for condition_name, condition in manifest["conditions"].items():
        for seed in training["training_seeds"]:
            directory = stage_directory / condition_name / f"seed_{seed}"
            model_name = f"v10_{condition_name}_seed{seed}"
            model_path = directory / f"{model_name}.zip"
            metadata_path = directory / f"{model_name}.metadata.json"
            config_path = directory / f"{model_name}.config.json"
            if not model_path.exists():
                raise FileNotFoundError(
                    f"training output is missing: {model_path}"
                )
            runs.append(
                {
                    "condition": condition_name,
                    "seed": int(seed),
                    "directory": directory,
                    "model_name": model_name,
                    "model_path": model_path,
                    "metadata_path": metadata_path,
                    "config_path": config_path,
                    "output": directory / "stage5_evaluation.json",
                    "scope": "registered_stage5_finite_budget_simulation",
                    "endpoint": "final_10000_steps",
                }
            )
            config_mapping = json.loads(config_path.read_text(encoding="utf-8"))
            for checkpoint_steps in training["diagnostic_checkpoint_steps"]:
                checkpoint_name = f"{model_name}_{checkpoint_steps}_steps"
                checkpoint_path = (
                    directory / "checkpoints" / f"{checkpoint_name}.zip"
                )
                if not checkpoint_path.exists():
                    raise FileNotFoundError(
                        f"diagnostic checkpoint is missing: {checkpoint_path}"
                    )
                checkpoint_metadata_path = (
                    directory
                    / "checkpoints"
                    / f"{checkpoint_name}.metadata.json"
                )
                checkpoint_metadata = ModelMetadata.create(
                    model_path=checkpoint_path,
                    config=config_mapping,
                    observation_contract_version=(
                        OBSERVATION_CONTRACT_VERSION
                    ),
                    observation_profile=condition["observation_profile"],
                    action_contract_version=ACTION_CONTRACT_VERSION,
                    action_profile=condition["action_profile"],
                )
                checkpoint_metadata_path.write_text(
                    json.dumps(
                        checkpoint_metadata.to_dict(),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                runs.append(
                    {
                        "condition": condition_name,
                        "seed": int(seed),
                        "directory": directory,
                        "model_name": checkpoint_name,
                        "model_path": checkpoint_path,
                        "metadata_path": checkpoint_metadata_path,
                        "config_path": config_path,
                        "output": (
                            directory
                            / (
                                "stage5_checkpoint_"
                                f"{checkpoint_steps}_evaluation.json"
                            )
                        ),
                        "scope": (
                            "registered_stage5_training_course_diagnostic_"
                            f"{checkpoint_steps}_steps"
                        ),
                        "endpoint": f"checkpoint_{checkpoint_steps}_steps",
                    }
                )

    status_path = stage_directory / "evaluation_suite_status.json"
    status: dict[str, Any] = {
        "manifest": str(args.manifest),
        "started_at_utc": _utc_now(),
        "max_workers": args.max_workers,
        "runs": [],
    }
    queue = runs.copy()
    active: list[dict[str, Any]] = []
    failed = False
    while queue or active:
        while queue and len(active) < args.max_workers:
            run = queue.pop(0)
            if run["output"].exists():
                status["runs"].append(
                    {
                        "condition": run["condition"],
                        "seed": run["seed"],
                        "endpoint": run["endpoint"],
                        "status": "already_complete",
                        "output": str(run["output"]),
                    }
                )
                continue
            stdout_path = run["directory"] / "evaluation.stdout.log"
            stderr_path = run["directory"] / "evaluation.stderr.log"
            stdout_handle = stdout_path.open("w", encoding="utf-8")
            stderr_handle = stderr_path.open("w", encoding="utf-8")
            command = [
                sys.executable,
                str(ROOT / "scripts" / "evaluate_pilot_v10.py"),
                "--directory",
                str(run["directory"]),
                "--model-name",
                run["model_name"],
                "--model-path",
                str(run["model_path"]),
                "--metadata-path",
                str(run["metadata_path"]),
                "--config-path",
                str(run["config_path"]),
                "--output-name",
                run["output"].name,
                "--scope",
                run["scope"],
                "--episode-seconds",
                str(evaluation["episode_seconds"]),
                "--design",
                evaluation["design"],
                "--seeds",
                *[str(seed) for seed in evaluation["evaluation_seeds"]],
                "--bootstrap-resamples",
                str(args.bootstrap_resamples),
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
                    "started": time.monotonic(),
                    "command": command,
                }
            )
            _log(
                f"START {run['condition']} seed={run['seed']} "
                f"endpoint={run['endpoint']} pid={process.pid}"
            )

        time.sleep(1.0)
        for run in active.copy():
            return_code = run["process"].poll()
            if return_code is None:
                continue
            run["stdout_handle"].close()
            run["stderr_handle"].close()
            record = {
                "condition": run["condition"],
                "seed": run["seed"],
                "endpoint": run["endpoint"],
                "status": "complete" if return_code == 0 else "failed",
                "return_code": return_code,
                "output": str(run["output"]),
                "duration_seconds": time.monotonic() - run["started"],
                "command": run["command"],
            }
            status["runs"].append(record)
            active.remove(run)
            failed = failed or return_code != 0
            _write_status(status_path, status)
            _log(
                f"{record['status'].upper()} {run['condition']} "
                f"seed={run['seed']} endpoint={run['endpoint']}"
            )

    status["finished_at_utc"] = _utc_now()
    status["all_runs_complete"] = not failed and len(status["runs"]) == len(
        runs
    )
    _write_status(status_path, status)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
