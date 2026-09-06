"""Run the approved offline A/B audit of the Actor loss path."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_task_first_discrete_closed_loop_pilot_v10 as base  # noqa: E402
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import (  # noqa: E402
    TaskFirstDiscreteSAC,
)
from v10_policy.evaluation_guard import (  # noqa: E402
    assert_patient_specific_primary_gates,
)


CONTRACT = ROOT / "docs" / "V10_K30_QUALIFIED_ONLY_ACTOR_OFFLINE_AB_CONTRACT.md"
SOURCE_REPORT = (
    ROOT
    / "reports"
    / "E1_K30_THERAPEUTIC_RETURN_RESPONSE_COVERAGE_PILOT.json"
)
SOURCE_CHECKPOINT = (
    ROOT
    / "reports"
    / "E1_K30_THERAPEUTIC_RETURN_RESPONSE_COVERAGE_PILOT.checkpoint.pt"
)
REPORT = ROOT / "reports" / "E1_K30_QUALIFIED_ONLY_ACTOR_LOSS_PATH_AUDIT.json"

SEED = 2026080916
OBSERVATION_DIM = 13
ACTION_COUNT = 8
HISTORY_STEPS = 8
EPOCHS = 5
BATCH_SIZE = 64
LEARNING_RATE = 3e-4
EXPECTED_TRAINING_STATES = 1800
EXPECTED_VALIDATION_STATES = 450
MAXIMUM_ACTION_INDEX = 7


@dataclass(frozen=True)
class HistoryDataset:
    observations: np.ndarray
    previous_actions: np.ndarray
    valid: np.ndarray
    cells: tuple[str, ...]

    def __len__(self) -> int:
        return int(len(self.observations))

    def tensors(self, indices: np.ndarray | None = None):
        selected = slice(None) if indices is None else indices
        return (
            torch.as_tensor(
                self.observations[selected], dtype=torch.float32
            ),
            torch.as_tensor(
                self.previous_actions[selected], dtype=torch.long
            ),
            torch.as_tensor(self.valid[selected], dtype=torch.float32),
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_hash(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        array = value.detach().cpu().contiguous().numpy()
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _reconstruct_histories(episodes: list[dict[str, Any]]) -> HistoryDataset:
    observations: list[np.ndarray] = []
    previous_actions: list[np.ndarray] = []
    valid: list[np.ndarray] = []
    cells: list[str] = []
    for episode in episodes:
        trace = episode["decision_trace"]
        if len(trace) != 50:
            raise RuntimeError("source episode does not contain 50 decisions")
        history = OrderedHistory(OBSERVATION_DIM, ACTION_COUNT, HISTORY_STEPS)
        history.append(
            np.asarray(trace[0]["start_observation"], dtype=np.float32), None
        )
        for decision_index, row in enumerate(trace):
            if int(row["decision_index"]) != decision_index:
                raise RuntimeError("source decision order is not contiguous")
            current = np.asarray(row["start_observation"], dtype=np.float32)
            if not np.allclose(
                history.observations[-1], current, rtol=0.0, atol=1e-7
            ):
                raise RuntimeError("ordered history does not match source trace")
            state = history.snapshot()
            observations.append(state[0])
            previous_actions.append(state[1])
            valid.append(state[2])
            cells.append(str(episode["cell_key"]))
            action = row["requested_action_index"]
            if action is None or not 0 <= int(action) < ACTION_COUNT:
                raise RuntimeError("source learned action index is invalid")
            history.append(
                np.asarray(row["next_observation"], dtype=np.float32), int(action)
            )
    return HistoryDataset(
        observations=np.asarray(observations, dtype=np.float32),
        previous_actions=np.asarray(previous_actions, dtype=np.int64),
        valid=np.asarray(valid, dtype=np.float32),
        cells=tuple(cells),
    )


def _load_frozen_learner(checkpoint: dict[str, Any]) -> TaskFirstDiscreteSAC:
    state = checkpoint["learner"]
    learner = TaskFirstDiscreteSAC(
        OBSERVATION_DIM,
        ACTION_COUNT,
        seed=SEED,
        gamma=float(state["decision_discount_gamma"]),
        hidden_dim=48,
        secondary_objective=str(state["secondary_objective"]),
    )
    learner.actor.load_state_dict(state["actor"])
    learner.tracking_critics.load_state_dict(state["tracking_critics"])
    learner.force_critics.load_state_dict(state["force_critics"])
    learner.target_tracking_critics.load_state_dict(
        state["target_tracking_critics"]
    )
    learner.target_force_critics.load_state_dict(state["target_force_critics"])
    with torch.no_grad():
        learner.log_alpha.copy_(state["log_alpha"])
    for module in (
        learner.tracking_critics,
        learner.force_critics,
        learner.target_tracking_critics,
        learner.target_force_critics,
    ):
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    learner.log_alpha.requires_grad_(False)
    return learner


def _actor_step(
    *,
    actor: nn.Module,
    optimizer: torch.optim.Optimizer,
    frozen: TaskFirstDiscreteSAC,
    tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    mode: str,
) -> dict[str, Any]:
    observations, previous_actions, valid = tensors
    logits = actor(observations, previous_actions, valid)
    with torch.no_grad():
        tracking, therapeutic = frozen._policy_values(
            observations, previous_actions, valid, targets=False
        )
    probabilities, log_probabilities, has_feasible, fallback = (
        frozen._masked_policy(logits, tracking, therapeutic)
    )
    qualified_loss = torch.sum(
        probabilities
        * (-therapeutic + frozen.alpha.detach() * log_probabilities),
        dim=-1,
    )
    if mode == "legacy_recovery_cross_entropy":
        fallback_loss = F.cross_entropy(logits, fallback, reduction="none")
        loss = torch.mean(
            torch.where(has_feasible, qualified_loss, fallback_loss)
        )
        update_applied = True
    elif mode == "qualified_only":
        selected = TaskFirstDiscreteSAC._qualified_mean(
            qualified_loss, has_feasible
        )
        update_applied = selected is not None
        loss = logits.sum() * 0.0 if selected is None else selected
    else:
        raise ValueError(f"unknown Actor audit mode: {mode}")

    gradient_norm = 0.0
    if update_applied:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        squared = sum(
            float(torch.sum(parameter.grad.detach() ** 2))
            for parameter in actor.parameters()
            if parameter.grad is not None
        )
        gradient_norm = float(np.sqrt(squared))
        nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        optimizer.step()
    return {
        "loss": float(loss.detach()),
        "gradient_norm": gradient_norm,
        "qualified_fraction": float(torch.mean(has_feasible.float())),
        "update_applied": bool(update_applied),
        "finite": bool(
            torch.isfinite(loss).all()
            and np.isfinite(gradient_norm)
            and all(
                torch.isfinite(parameter).all()
                for parameter in actor.parameters()
            )
        ),
    }


def _subset_summary(
    selected: np.ndarray,
    best: np.ndarray,
    feasible: np.ndarray,
    fallback: np.ndarray,
    therapeutic: np.ndarray,
    probabilities: np.ndarray,
    indices: np.ndarray,
) -> dict[str, Any]:
    local_feasible = feasible[indices]
    qualified = np.any(local_feasible, axis=1)
    local_selected = selected[indices]
    local_best = best[indices]
    local_fallback = fallback[indices]
    local_therapeutic = therapeutic[indices]
    local_probabilities = probabilities[indices]
    rows = np.arange(len(indices))
    qualified_rows = np.flatnonzero(qualified)
    selected_values = local_therapeutic[rows, local_selected]
    best_values = local_therapeutic[rows, local_best]
    regret = best_values[qualified] - selected_values[qualified]
    chosen_feasible = local_feasible[rows, local_selected]
    entropy = -np.sum(
        local_probabilities
        * np.log(np.maximum(local_probabilities, np.finfo(float).tiny)),
        axis=1,
    )
    return {
        "state_count": int(len(indices)),
        "qualified_state_count": int(np.sum(qualified)),
        "recovery_state_count": int(np.sum(~qualified)),
        "qualified_actor_critic_argmax_agreement_count": int(
            np.sum(local_selected[qualified] == local_best[qualified])
        ),
        "qualified_actor_critic_argmax_agreement_rate": (
            float(np.mean(local_selected[qualified] == local_best[qualified]))
            if len(qualified_rows)
            else None
        ),
        "qualified_mean_therapeutic_q_regret": (
            float(np.mean(regret)) if len(regret) else None
        ),
        "qualified_maximum_therapeutic_q_regret": (
            float(np.max(regret)) if len(regret) else None
        ),
        "qualified_maximum_action_count": int(
            np.sum(local_selected[qualified] == MAXIMUM_ACTION_INDEX)
        ),
        "qualified_maximum_action_fraction": (
            float(np.mean(local_selected[qualified] == MAXIMUM_ACTION_INDEX))
            if len(qualified_rows)
            else None
        ),
        "qualified_mean_entropy": (
            float(np.mean(entropy[qualified])) if len(qualified_rows) else None
        ),
        "infeasible_selected_count": int(
            np.sum(qualified & ~chosen_feasible)
        ),
        "recovery_fallback_mismatch_count": int(
            np.sum(local_selected[~qualified] != local_fallback[~qualified])
        ),
        "selected_action_counts": {
            str(float(base.RESIDUAL_GRID[action])): int(
                np.sum(local_selected == action)
            )
            for action in range(ACTION_COUNT)
        },
    }


def _evaluate_actor(
    actor: nn.Module,
    frozen: TaskFirstDiscreteSAC,
    dataset: HistoryDataset,
) -> dict[str, Any]:
    observations, previous_actions, valid = dataset.tensors()
    with torch.no_grad():
        logits = actor(observations, previous_actions, valid)
        tracking, therapeutic = frozen._policy_values(
            observations, previous_actions, valid, targets=False
        )
        probabilities, _, has_feasible, fallback = frozen._masked_policy(
            logits, tracking, therapeutic
        )
        selected = torch.where(
            has_feasible,
            torch.argmax(probabilities, dim=-1),
            fallback,
        )
        feasible = frozen.feasible_mask(tracking)
        masked_q = therapeutic.masked_fill(~feasible, -torch.inf)
        best = torch.where(
            has_feasible,
            torch.argmax(masked_q, dim=-1),
            fallback,
        )
    arrays = {
        "selected": selected.cpu().numpy(),
        "best": best.cpu().numpy(),
        "feasible": feasible.cpu().numpy(),
        "fallback": fallback.cpu().numpy(),
        "therapeutic": therapeutic.cpu().numpy(),
        "probabilities": probabilities.cpu().numpy(),
    }
    all_indices = np.arange(len(dataset), dtype=np.int64)
    by_cell = {
        cell: _subset_summary(
            **arrays,
            indices=np.flatnonzero(np.asarray(dataset.cells) == cell),
        )
        for cell in sorted(set(dataset.cells))
    }
    return {
        "overall": _subset_summary(**arrays, indices=all_indices),
        "by_cell": by_cell,
    }


def _train_actor_pair(
    frozen: TaskFirstDiscreteSAC,
    training: HistoryDataset,
    validation: HistoryDataset,
) -> dict[str, Any]:
    actor_before = base._snapshot(frozen.actor)
    legacy_actor = copy.deepcopy(frozen.actor)
    qualified_actor = copy.deepcopy(frozen.actor)
    legacy_optimizer = torch.optim.Adam(
        legacy_actor.parameters(), lr=LEARNING_RATE
    )
    qualified_optimizer = torch.optim.Adam(
        qualified_actor.parameters(), lr=LEARNING_RATE
    )
    rng = np.random.default_rng(SEED)
    epoch_batches = []
    for _ in range(EPOCHS):
        permutation = rng.permutation(len(training))
        epoch_batches.append(
            [
                permutation[start : start + BATCH_SIZE]
                for start in range(0, len(training), BATCH_SIZE)
            ]
        )

    initial_hash = _module_hash(frozen.actor)
    rows: list[dict[str, Any]] = [
        {
            "epoch": 0,
            "legacy_training": _evaluate_actor(
                legacy_actor, frozen, training
            ),
            "legacy_validation": _evaluate_actor(
                legacy_actor, frozen, validation
            ),
            "qualified_training": _evaluate_actor(
                qualified_actor, frozen, training
            ),
            "qualified_validation": _evaluate_actor(
                qualified_actor, frozen, validation
            ),
        }
    ]
    update_rows = {
        "legacy_recovery_cross_entropy": [],
        "qualified_only": [],
    }
    for epoch_index, batches in enumerate(epoch_batches, start=1):
        epoch_updates = {key: [] for key in update_rows}
        for indices in batches:
            tensors = training.tensors(indices)
            legacy = _actor_step(
                actor=legacy_actor,
                optimizer=legacy_optimizer,
                frozen=frozen,
                tensors=tensors,
                mode="legacy_recovery_cross_entropy",
            )
            qualified = _actor_step(
                actor=qualified_actor,
                optimizer=qualified_optimizer,
                frozen=frozen,
                tensors=tensors,
                mode="qualified_only",
            )
            update_rows["legacy_recovery_cross_entropy"].append(legacy)
            update_rows["qualified_only"].append(qualified)
            epoch_updates["legacy_recovery_cross_entropy"].append(legacy)
            epoch_updates["qualified_only"].append(qualified)
        row = {
            "epoch": epoch_index,
            "updates": {
                mode: {
                    "batch_count": len(values),
                    "applied_update_count": int(
                        sum(value["update_applied"] for value in values)
                    ),
                    "mean_loss": float(
                        np.mean([value["loss"] for value in values])
                    ),
                    "mean_gradient_norm": float(
                        np.mean([value["gradient_norm"] for value in values])
                    ),
                    "all_finite": all(value["finite"] for value in values),
                }
                for mode, values in epoch_updates.items()
            },
            "legacy_training": _evaluate_actor(legacy_actor, frozen, training),
            "legacy_validation": _evaluate_actor(legacy_actor, frozen, validation),
            "qualified_training": _evaluate_actor(
                qualified_actor, frozen, training
            ),
            "qualified_validation": _evaluate_actor(
                qualified_actor, frozen, validation
            ),
        }
        rows.append(row)
    return {
        "initial_actor_hash": initial_hash,
        "legacy_final_actor_hash": _module_hash(legacy_actor),
        "qualified_final_actor_hash": _module_hash(qualified_actor),
        "legacy_actor_max_parameter_change": base._maximum_change(
            actor_before, legacy_actor
        ),
        "qualified_actor_max_parameter_change": base._maximum_change(
            actor_before, qualified_actor
        ),
        "epoch_summaries": rows,
        "update_integrity": {
            mode: {
                "batch_count": len(values),
                "applied_update_count": int(
                    sum(value["update_applied"] for value in values)
                ),
                "all_finite": all(value["finite"] for value in values),
            }
            for mode, values in update_rows.items()
        },
    }


def run() -> dict[str, Any]:
    if REPORT.exists():
        raise FileExistsError("refusing to overwrite Actor loss-path audit report")
    torch.set_num_threads(1)
    started = time.perf_counter()
    with SOURCE_REPORT.open("r", encoding="utf-8") as handle:
        source = json.load(handle)
    checkpoint = torch.load(
        SOURCE_CHECKPOINT, map_location="cpu", weights_only=False
    )
    training = _reconstruct_histories(source["training"]["episodes"])
    validation = _reconstruct_histories(
        source["validation"]["learned"]["episodes"]
    )
    if len(training) != EXPECTED_TRAINING_STATES:
        raise RuntimeError("training history count differs from contract")
    if len(validation) != EXPECTED_VALIDATION_STATES:
        raise RuntimeError("validation history count differs from contract")
    frozen = _load_frozen_learner(checkpoint)
    critic_hashes_before = {
        "tracking": _module_hash(frozen.tracking_critics),
        "therapeutic": _module_hash(frozen.force_critics),
        "target_tracking": _module_hash(frozen.target_tracking_critics),
        "target_therapeutic": _module_hash(frozen.target_force_critics),
    }
    alpha_before = float(frozen.alpha.detach())
    comparison = _train_actor_pair(frozen, training, validation)
    critic_hashes_after = {
        "tracking": _module_hash(frozen.tracking_critics),
        "therapeutic": _module_hash(frozen.force_critics),
        "target_tracking": _module_hash(frozen.target_tracking_critics),
        "target_therapeutic": _module_hash(frozen.target_force_critics),
    }
    alpha_after = float(frozen.alpha.detach())
    final = comparison["epoch_summaries"][-1]
    legacy = final["legacy_validation"]
    qualified = final["qualified_validation"]
    cell_regret_not_higher = {
        cell: bool(
            qualified["by_cell"][cell]["qualified_mean_therapeutic_q_regret"]
            <= legacy["by_cell"][cell]["qualified_mean_therapeutic_q_regret"]
            + 1e-12
        )
        for cell in sorted(legacy["by_cell"])
    }
    integrity_gates = {
        "exact_training_history_count": len(training)
        == EXPECTED_TRAINING_STATES,
        "exact_validation_history_count": len(validation)
        == EXPECTED_VALIDATION_STATES,
        "training_history_shape": training.observations.shape
        == (EXPECTED_TRAINING_STATES, HISTORY_STEPS, OBSERVATION_DIM),
        "validation_history_shape": validation.observations.shape
        == (EXPECTED_VALIDATION_STATES, HISTORY_STEPS, OBSERVATION_DIM),
        "nine_cells_in_both_splits": len(set(training.cells)) == 9
        and len(set(validation.cells)) == 9,
        "initial_actors_identical": comparison["initial_actor_hash"]
        == _module_hash(frozen.actor),
        "frozen_critics_unchanged": critic_hashes_before
        == critic_hashes_after,
        "frozen_alpha_unchanged": alpha_before == alpha_after,
        "exact_145_legacy_updates": comparison["update_integrity"][
            "legacy_recovery_cross_entropy"
        ]["applied_update_count"]
        == 145,
        "qualified_updates_do_not_exceed_145": comparison[
            "update_integrity"
        ]["qualified_only"]["applied_update_count"]
        <= 145,
        "all_actor_updates_finite": all(
            row["all_finite"]
            for row in comparison["update_integrity"].values()
        ),
    }
    mechanism_gates = {
        "qualified_actor_agreement_higher": qualified["overall"][
            "qualified_actor_critic_argmax_agreement_rate"
        ]
        > legacy["overall"]["qualified_actor_critic_argmax_agreement_rate"],
        "qualified_actor_regret_lower": qualified["overall"][
            "qualified_mean_therapeutic_q_regret"
        ]
        < legacy["overall"]["qualified_mean_therapeutic_q_regret"],
        "qualified_actor_maximum_action_fraction_lower": qualified["overall"][
            "qualified_maximum_action_fraction"
        ]
        < legacy["overall"]["qualified_maximum_action_fraction"],
        "every_patient_cell_regret_not_higher": all(
            cell_regret_not_higher.values()
        ),
        "legacy_never_selects_infeasible_action": legacy["overall"][
            "infeasible_selected_count"
        ]
        == 0,
        "qualified_actor_never_selects_infeasible_action": qualified[
            "overall"
        ]["infeasible_selected_count"]
        == 0,
        "legacy_recovery_fallback_exact": legacy["overall"][
            "recovery_fallback_mismatch_count"
        ]
        == 0,
        "qualified_actor_recovery_fallback_exact": qualified["overall"][
            "recovery_fallback_mismatch_count"
        ]
        == 0,
    }
    assert_patient_specific_primary_gates(mechanism_gates)
    report = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "offline Actor loss-path mechanism audit; no simulation and no deployable model",
        "contract": str(CONTRACT.resolve()),
        "source_report": str(SOURCE_REPORT.resolve()),
        "source_checkpoint": str(SOURCE_CHECKPOINT.resolve()),
        "source_hashes": {
            "contract_sha256": _sha256(CONTRACT),
            "source_report_sha256": _sha256(SOURCE_REPORT),
            "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
            "runner_sha256": _sha256(Path(__file__)),
        },
        "compatibility": {
            "configuration_revision": checkpoint["configuration_revision"],
            "observation_contract": checkpoint["observation_contract"],
            "observation_profile": checkpoint["observation_profile"],
            "action_contract": checkpoint["action_contract"],
            "action_profile": checkpoint["action_profile"],
        },
        "configuration": {
            "seed": SEED,
            "training_states": len(training),
            "validation_states": len(validation),
            "observation_dimension": OBSERVATION_DIM,
            "history_steps": HISTORY_STEPS,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "batches_per_epoch": 29,
            "actor_update_opportunities_per_group": 145,
            "learning_rate": LEARNING_RATE,
            "frozen_alpha": alpha_before,
            "critic_update_count": 0,
            "environment_step_count": 0,
        },
        "frozen_parameter_hashes_before": critic_hashes_before,
        "frozen_parameter_hashes_after": critic_hashes_after,
        "comparison": comparison,
        "final_validation_comparison": {
            "legacy_recovery_cross_entropy": legacy,
            "qualified_only": qualified,
            "cell_regret_not_higher": cell_regret_not_higher,
        },
        "integrity_gates": integrity_gates,
        "mechanism_gates": mechanism_gates,
        "all_integrity_gates_passed": all(integrity_gates.values()),
        "all_mechanism_gates_passed": all(mechanism_gates.values()),
        "all_gates_passed": all(integrity_gates.values())
        and all(mechanism_gates.values()),
        "runtime_seconds": float(time.perf_counter() - started),
        "model_retained_for_deployment": False,
        "next_step_policy": "full closed-loop rerun requires a separate approved contract",
    }
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    report = run()
    legacy = report["final_validation_comparison"][
        "legacy_recovery_cross_entropy"
    ]["overall"]
    qualified = report["final_validation_comparison"]["qualified_only"][
        "overall"
    ]
    print(
        json.dumps(
            {
                "all_gates_passed": report["all_gates_passed"],
                "failed_integrity_gates": [
                    name
                    for name, value in report["integrity_gates"].items()
                    if not value
                ],
                "failed_mechanism_gates": [
                    name
                    for name, value in report["mechanism_gates"].items()
                    if not value
                ],
                "legacy_agreement": legacy[
                    "qualified_actor_critic_argmax_agreement_rate"
                ],
                "qualified_only_agreement": qualified[
                    "qualified_actor_critic_argmax_agreement_rate"
                ],
                "legacy_regret": legacy[
                    "qualified_mean_therapeutic_q_regret"
                ],
                "qualified_only_regret": qualified[
                    "qualified_mean_therapeutic_q_regret"
                ],
                "legacy_maximum_action_fraction": legacy[
                    "qualified_maximum_action_fraction"
                ],
                "qualified_only_maximum_action_fraction": qualified[
                    "qualified_maximum_action_fraction"
                ],
                "report": str(REPORT),
            },
            indent=2,
        )
    )
    return 0 if report["all_gates_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
