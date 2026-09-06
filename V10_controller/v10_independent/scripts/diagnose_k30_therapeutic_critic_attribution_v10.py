"""Read-only attribution of the frozen therapeutic-return twin critics."""

from __future__ import annotations

from datetime import datetime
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

import audit_k30_qualified_only_actor_loss_path_v10 as actor_audit  # noqa: E402
from v10_candidates.discrete_recurrent_sac import OrderedHistory  # noqa: E402
from v10_candidates.task_first_discrete_sac import compute_therapeutic_reward  # noqa: E402


CONTRACT = ROOT / "docs" / "V10_K30_THERAPEUTIC_CRITIC_ATTRIBUTION_CONTRACT.md"
SOURCE_REPORT = actor_audit.SOURCE_REPORT
SOURCE_CHECKPOINT = actor_audit.SOURCE_CHECKPOINT
REPORT = ROOT / "reports" / "E1_K30_THERAPEUTIC_CRITIC_ATTRIBUTION.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    if len(first) < 2 or float(np.std(first)) == 0.0 or float(np.std(second)) == 0.0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _distribution(values: np.ndarray) -> dict[str, float | int | None]:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if len(finite) == 0:
        return {"count": 0, "mean": None, "median": None, "p90": None, "maximum": None}
    return {
        "count": int(len(finite)),
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "p90": float(np.quantile(finite, 0.90)),
        "maximum": float(np.max(finite)),
    }


def _reconstruct(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    current_observations: list[np.ndarray] = []
    current_previous_actions: list[np.ndarray] = []
    current_valid: list[np.ndarray] = []
    next_observations: list[np.ndarray] = []
    next_previous_actions: list[np.ndarray] = []
    next_valid: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    terminated: list[float] = []
    cells: list[str] = []

    for episode in episodes:
        trace = episode["decision_trace"]
        previous_executed_delta_k = 0.0
        history = OrderedHistory(
            actor_audit.OBSERVATION_DIM,
            actor_audit.ACTION_COUNT,
            actor_audit.HISTORY_STEPS,
        )
        history.append(np.asarray(trace[0]["start_observation"], dtype=np.float32), None)
        for decision_index, row in enumerate(trace):
            if int(row["decision_index"]) != decision_index:
                raise RuntimeError("non-contiguous decision trace")
            state = history.snapshot()
            current_observations.append(state[0])
            current_previous_actions.append(state[1])
            current_valid.append(state[2])
            action = int(row["requested_action_index"])
            history.append(np.asarray(row["next_observation"], dtype=np.float32), action)
            next_state = history.snapshot()
            next_observations.append(next_state[0])
            next_previous_actions.append(next_state[1])
            next_valid.append(next_state[2])
            actions.append(action)
            recomputed_reward = compute_therapeutic_reward(
                patient_task_support_impulse_n_s=float(
                    row["block_patient_active_task_support_impulse_n_s"]
                ),
                robot_task_support_impulse_n_s=float(
                    row["block_robot_task_support_impulse_n_s"]
                ),
                executed_delta_k=float(row["executed_delta_k"]),
                previous_executed_delta_k=previous_executed_delta_k,
            )
            if "therapeutic_reward" in row and not np.isclose(
                float(row["therapeutic_reward"]),
                recomputed_reward,
                rtol=0.0,
                atol=1e-12,
            ):
                raise RuntimeError("recorded therapeutic reward does not reproduce")
            rewards.append(recomputed_reward)
            previous_executed_delta_k = float(row["executed_delta_k"])
            terminated.append(float(decision_index == len(trace) - 1))
            cells.append(str(episode["cell_key"]))

    return {
        "observations": torch.as_tensor(np.asarray(current_observations), dtype=torch.float32),
        "previous_actions": torch.as_tensor(np.asarray(current_previous_actions), dtype=torch.long),
        "valid": torch.as_tensor(np.asarray(current_valid), dtype=torch.float32),
        "next_observations": torch.as_tensor(np.asarray(next_observations), dtype=torch.float32),
        "next_previous_actions": torch.as_tensor(np.asarray(next_previous_actions), dtype=torch.long),
        "next_valid": torch.as_tensor(np.asarray(next_valid), dtype=torch.float32),
        "actions": torch.as_tensor(actions, dtype=torch.long),
        "rewards": torch.as_tensor(rewards, dtype=torch.float32),
        "terminated": torch.as_tensor(terminated, dtype=torch.float32),
        "cells": np.asarray(cells, dtype=object),
    }


def _evaluate_split(learner, data: dict[str, Any]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    with torch.no_grad():
        first, second = learner.force_critics(
            data["observations"], data["previous_actions"], data["valid"]
        )
        action_column = data["actions"].unsqueeze(-1)
        chosen_first = first.gather(1, action_column).squeeze(-1)
        chosen_second = second.gather(1, action_column).squeeze(-1)
        chosen_minimum = torch.minimum(chosen_first, chosen_second)

        next_logits = learner.actor(
            data["next_observations"],
            data["next_previous_actions"],
            data["next_valid"],
        )
        next_tracking, next_return = learner._policy_values(
            data["next_observations"],
            data["next_previous_actions"],
            data["next_valid"],
            targets=True,
        )
        next_probabilities, _, _, _ = learner._masked_policy(
            next_logits, next_tracking, next_return
        )
        expected_next = torch.sum(next_probabilities * next_return, dim=-1)
        immediate = (1.0 - learner.gamma) * data["rewards"]
        bootstrap = learner.gamma * (1.0 - data["terminated"]) * expected_next
        target = immediate + bootstrap

    arrays = {
        "q1": chosen_first.cpu().numpy(),
        "q2": chosen_second.cpu().numpy(),
        "qmin": chosen_minimum.cpu().numpy(),
        "target": target.cpu().numpy(),
        "reward": data["rewards"].cpu().numpy(),
        "immediate": immediate.cpu().numpy(),
        "bootstrap": bootstrap.cpu().numpy(),
        "twin_disagreement": torch.abs(chosen_first - chosen_second).cpu().numpy(),
        "actions": data["actions"].cpu().numpy(),
        "cells": data["cells"],
    }

    def metrics(indices: np.ndarray) -> dict[str, Any]:
        if len(indices) == 0:
            return {"count": 0, "available": False}
        target_values = arrays["target"][indices]
        result: dict[str, Any] = {"count": int(len(indices)), "available": True}
        for name in ("q1", "q2", "qmin"):
            predicted = arrays[name][indices]
            residual = predicted - target_values
            result[f"{name}_mae"] = float(np.mean(np.abs(residual)))
            result[f"{name}_rmse"] = float(np.sqrt(np.mean(residual ** 2)))
            result[f"{name}_bias"] = float(np.mean(residual))
            result[f"{name}_target_correlation"] = _safe_correlation(predicted, target_values)
        result["executed_twin_disagreement"] = _distribution(arrays["twin_disagreement"][indices])
        result["target_standard_deviation"] = float(np.std(target_values))
        result["immediate_component_standard_deviation"] = float(np.std(arrays["immediate"][indices]))
        result["bootstrap_component_standard_deviation"] = float(np.std(arrays["bootstrap"][indices]))
        result["target_immediate_correlation"] = _safe_correlation(
            target_values, arrays["immediate"][indices]
        )
        result["target_bootstrap_correlation"] = _safe_correlation(
            target_values, arrays["bootstrap"][indices]
        )
        return result

    all_indices = np.arange(len(arrays["target"]), dtype=np.int64)
    summary: dict[str, Any] = {
        "overall": metrics(all_indices),
        "by_action": {},
        "by_cell": {},
    }
    for action in range(actor_audit.ACTION_COUNT):
        indices = np.flatnonzero(arrays["actions"] == action)
        summary["by_action"][str(action)] = metrics(indices)
    for cell in sorted(set(arrays["cells"].tolist())):
        indices = np.flatnonzero(arrays["cells"] == cell)
        summary["by_cell"][cell] = metrics(indices)
    return summary, arrays


def _qualified_landscape(learner, data: dict[str, Any]) -> dict[str, Any]:
    with torch.no_grad():
        first, second = learner.force_critics(
            data["observations"], data["previous_actions"], data["valid"]
        )
        tracking, conservative = learner._policy_values(
            data["observations"], data["previous_actions"], data["valid"], targets=False
        )
        feasible = learner.feasible_mask(tracking)
        has_feasible = torch.any(feasible, dim=-1)

    gaps: list[float] = []
    top_disagreements: list[float] = []
    top_probabilities: list[float] = []
    ideal_entropies: list[float] = []
    feasible_counts: list[int] = []
    twin_argmax_agreements = 0
    disagreement_above_gap = 0
    comparable_rows = 0

    alpha = float(learner.alpha.detach())
    for row_index in torch.nonzero(has_feasible, as_tuple=False).flatten().tolist():
        indices = torch.nonzero(feasible[row_index], as_tuple=False).flatten()
        values = conservative[row_index, indices]
        q1_values = first[row_index, indices]
        q2_values = second[row_index, indices]
        q1_best = int(indices[torch.argmax(q1_values)])
        q2_best = int(indices[torch.argmax(q2_values)])
        twin_argmax_agreements += int(q1_best == q2_best)
        top_local = int(torch.argmax(values))
        top_index = int(indices[top_local])
        top_disagreement = float(torch.abs(first[row_index, top_index] - second[row_index, top_index]))
        top_disagreements.append(top_disagreement)
        feasible_counts.append(int(len(indices)))

        probabilities = torch.softmax(values / alpha, dim=0)
        top_probabilities.append(float(torch.max(probabilities)))
        ideal_entropies.append(float(-torch.sum(probabilities * torch.log(probabilities))))

        if len(values) > 1:
            ordered, _ = torch.sort(values, descending=True)
            gap = float(ordered[0] - ordered[1])
            gaps.append(gap)
            comparable_rows += 1
            disagreement_above_gap += int(top_disagreement > gap)

    qualified_count = int(torch.sum(has_feasible))
    return {
        "state_count": int(len(has_feasible)),
        "qualified_state_count": qualified_count,
        "current_alpha": alpha,
        "feasible_action_count": _distribution(np.asarray(feasible_counts)),
        "conservative_top_second_gap": _distribution(np.asarray(gaps)),
        "top_action_twin_disagreement": _distribution(np.asarray(top_disagreements)),
        "twin_feasible_argmax_agreement_count": int(twin_argmax_agreements),
        "twin_feasible_argmax_agreement_rate": (
            float(twin_argmax_agreements / qualified_count) if qualified_count else None
        ),
        "top_disagreement_above_top_second_gap_count": int(disagreement_above_gap),
        "top_disagreement_above_top_second_gap_fraction": (
            float(disagreement_above_gap / comparable_rows) if comparable_rows else None
        ),
        "ideal_soft_policy_top_probability": _distribution(np.asarray(top_probabilities)),
        "ideal_soft_policy_entropy": _distribution(np.asarray(ideal_entropies)),
        "maximum_eight_action_entropy": float(np.log(actor_audit.ACTION_COUNT)),
    }


def main() -> int:
    torch.set_num_threads(1)
    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    checkpoint = torch.load(SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
    learner = actor_audit._load_frozen_learner(checkpoint)
    training_data = _reconstruct(source["training"]["episodes"])
    validation_data = _reconstruct(source["validation"]["learned"]["episodes"])
    training_summary, _ = _evaluate_split(learner, training_data)
    validation_summary, _ = _evaluate_split(learner, validation_data)
    landscape = _qualified_landscape(learner, validation_data)

    result = {
        "project": "V10",
        "created_at": datetime.now().astimezone().isoformat(),
        "scope": "read_only_therapeutic_critic_attribution",
        "configuration_revision": source["configuration_revision"],
        "observation_contract": source["observation_contract"],
        "observation_profile": source["observation_profile"],
        "action_contract": source["action_contract"],
        "action_profile": source["action_profile"],
        "random_seeds": source["random_seeds"],
        "contract": str(CONTRACT.relative_to(ROOT)),
        "source_report": str(SOURCE_REPORT.relative_to(ROOT)),
        "source_checkpoint": str(SOURCE_CHECKPOINT.relative_to(ROOT)),
        "source_hashes": {
            "contract_sha256": _sha256(CONTRACT),
            "runner_sha256": _sha256(Path(__file__)),
            "source_report_sha256": _sha256(SOURCE_REPORT),
            "source_checkpoint_sha256": _sha256(SOURCE_CHECKPOINT),
        },
        "configuration": {
            "training_transition_count": int(len(training_data["actions"])),
            "validation_transition_count": int(len(validation_data["actions"])),
            "observation_dimension": actor_audit.OBSERVATION_DIM,
            "history_steps": actor_audit.HISTORY_STEPS,
            "action_count": actor_audit.ACTION_COUNT,
            "gamma": float(learner.gamma),
            "alpha": float(learner.alpha.detach()),
        },
        "bellman_target": "(1-gamma)*therapeutic_reward + gamma*(1-terminated)*target_policy_expected_return",
        "training": training_summary,
        "held_out_validation": validation_summary,
        "held_out_qualified_action_landscape": landscape,
        "integrity": {
            "exact_training_transition_count": len(training_data["actions"]) == 1800,
            "exact_validation_transition_count": len(validation_data["actions"]) == 450,
            "environment_steps": 0,
            "actor_updates": 0,
            "critic_updates": 0,
            "alpha_updates": 0,
            "model_retained_for_deployment": False,
        },
    }
    REPORT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "report": str(REPORT),
        "training": training_summary["overall"],
        "validation": validation_summary["overall"],
        "qualified_landscape": landscape,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
