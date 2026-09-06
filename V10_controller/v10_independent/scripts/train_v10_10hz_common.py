"""Shared isolated 10 Hz episode path for final A/B training."""

from __future__ import annotations

from dataclasses import asdict, replace
import copy
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_k30_continuous_nine_cell_reproduction_v10 as mechanism  # noqa: E402
import train_v10_final_balanced_72_level_rehabilitation as legacy72  # noqa: E402
from v10_bridge.action_contract import ActionContract  # noqa: E402
from v10_candidates.action_conditioned_training import (  # noqa: E402
    ActionConditionedPatientScenarioEnv,
    ActionConditionedScenario,
)
from v10_candidates.continuous_task_first import (  # noqa: E402
    MeasuredTaskModeSupervisor,
    TaskMode,
)
from v10_candidates.continuous_task_first_sac import (  # noqa: E402
    ContinuousOrderedHistory,
    ContinuousPolicyDecision,
    qualified_block_therapeutic_reward,
)
from v10_candidates.cost_bearing_replay import (  # noqa: E402
    TrackingCostActionRepeatWrapper,
)
from v10_env.macro_action import micro_discount_from_decision_discount  # noqa: E402
from v10_policy.outer_timing import (  # noqa: E402
    OUTER_10HZ_HISTORY_4S_OUTCOME_0P5S,
    OuterTimingProfile,
)


TIMING = OUTER_10HZ_HISTORY_4S_OUTCOME_0P5S
TOLERANCE_M = 0.020


class AssistanceReductionHold:
    """Keep a therapy reduction stable for one physical response window."""

    def __init__(self, decisions: int) -> None:
        if decisions <= 0:
            raise ValueError("challenge hold decisions must be positive")
        self.decisions = int(decisions)
        self.target_residual: float | None = None
        self.remaining = 0

    def apply(
        self,
        *,
        mode: TaskMode,
        proposed_residual: float,
        current_applied_residual: float,
        allow_stronger_reduction_restart: bool = False,
    ) -> tuple[float, str]:
        proposed = float(proposed_residual)
        current = float(current_applied_residual)
        if not np.isfinite((proposed, current)).all():
            raise ValueError("challenge hold residuals must be finite")
        if mode is not TaskMode.THERAPY:
            self.target_residual = None
            self.remaining = 0
            return proposed, "inactive"
        if self.target_residual is not None:
            if proposed > self.target_residual + 1e-12:
                self.target_residual = None
                self.remaining = 0
                return proposed, "interrupted_by_assistance_increase"
            if (
                allow_stronger_reduction_restart
                and proposed < self.target_residual - 1e-12
            ):
                self.target_residual = proposed
                self.remaining = self.decisions - 1
                if self.remaining == 0:
                    self.target_residual = None
                return proposed, "restarted_stronger_reduction"
            held = self.target_residual
            self.remaining -= 1
            if self.remaining <= 0:
                self.target_residual = None
                self.remaining = 0
            return held, "holding_reduction"
        if proposed < current - 1e-12:
            self.target_residual = proposed
            self.remaining = self.decisions - 1
            if self.remaining == 0:
                self.target_residual = None
            return proposed, "started_reduction"
        return proposed, "inactive"


def gaze_role_updates(
    physical_rows: Iterable[dict[str, Any]],
    *,
    reaction_delay_seconds: float,
    response_triggered: Iterable[bool] = (),
) -> tuple[float | None, bool]:
    """Return the causal gaze-onset deadline and response-consequence flag.

    The measured generator emits one onset when a normal interval first turns
    non-normal.  It may be graded mild at that instant and become severe while
    the same event continues; waiting for a second ``severe`` onset would lose
    the advance cue because no such onset event is emitted.
    """

    rows = tuple(physical_rows)
    onset_times = [
        float(row["time_seconds"])
        for row in rows
        if bool(row.get("gaze_event_onset", False))
    ]
    deadline = (
        None
        if not onset_times
        else max(onset_times) + float(reaction_delay_seconds)
    )
    consequence = any(bool(value) for value in response_triggered) or any(
        bool(row.get("candidate_response_triggered", False)) for row in rows
    )
    return deadline, consequence


def config_for_timing(config: Any, timing: OuterTimingProfile = TIMING) -> Any:
    """Change only the elapsed-time discount represented by one policy step."""

    if not np.isclose(config.outer_hz, timing.physical_hz):
        raise ValueError("10 Hz policy profile requires the frozen 50 Hz simulator")
    if not np.isclose(config.episode_seconds, timing.episode_seconds):
        raise ValueError("episode duration does not match the timing profile")
    return replace(
        config,
        reward_discount_gamma_per_decision=timing.environment_gamma,
    )


def single_scenario_env(
    config: Any,
    scenario: ActionConditionedScenario,
    *,
    scheduler_seed: int,
    allowed_gaze_trials: Iterable[int],
    record: bool,
    timing: OuterTimingProfile = TIMING,
) -> TrackingCostActionRepeatWrapper:
    timed = config_for_timing(config, timing)
    wrapped = ActionConditionedPatientScenarioEnv(
        timed,
        scheduler_seed=scheduler_seed,
        scenarios=(scenario,),
        allowed_gaze_trials=set(int(value) for value in allowed_gaze_trials),
    )
    repeat_steps = timing.physical_samples_per_decision
    return TrackingCostActionRepeatWrapper(
        wrapped,
        repeat_steps=repeat_steps,
        micro_discount_gamma=micro_discount_from_decision_discount(
            timed.reward_discount_gamma_per_decision, repeat_steps
        ),
        record_paper_physical_trace=record,
    )


def persistent_exploration_targets(
    episode_index: int,
    *,
    timing: OuterTimingProfile = TIMING,
) -> np.ndarray:
    rng = np.random.default_rng(legacy72._seed(legacy72.EXPLORATION_SEED, episode_index))
    count = int(np.ceil(timing.episode_decisions / timing.exploration_hold_decisions))
    targets = rng.uniform(-1.0, 1.0, size=count)
    return np.repeat(targets, timing.exploration_hold_decisions)[
        : timing.episode_decisions
    ].astype(np.float64)


def _policy_row(
    *,
    decision_index: int,
    state: tuple[np.ndarray, np.ndarray, np.ndarray],
    next_history: ContinuousOrderedHistory,
    requested_normalized: float,
    current_applied_normalized: float,
    next_applied_normalized: float,
    therapeutic_reward: float,
    mode: TaskMode,
    next_mode: TaskMode,
    terminated: bool,
    cell_key: str,
    replay_role: str,
) -> dict[str, Any]:
    return {
        "decision_index": int(decision_index),
        "observations": state[0],
        "previous_actions": state[1],
        "valid": state[2],
        "action": float(requested_normalized),
        "current_applied_action": float(current_applied_normalized),
        "next_observations": next_history.observations.copy(),
        "next_previous_actions": next_history.previous_actions.copy(),
        "next_valid": next_history.valid.copy(),
        "next_applied_action": float(next_applied_normalized),
        "therapeutic_reward": float(therapeutic_reward),
        "mode": mode,
        "next_mode": next_mode,
        "terminated": bool(terminated),
        "cell_key": str(cell_key),
        "replay_role": str(replay_role),
    }


def run_episode(
    *,
    env: Any,
    config: Any,
    learner: Any,
    replay: Any | None,
    recorder: Any,
    episode_index: int,
    split: str,
    exploration_targets: np.ndarray | None,
    deterministic: bool,
    reset_seed: int | None,
    timing: OuterTimingProfile = TIMING,
    gaze_observation_delay_decisions: int = 0,
) -> dict[str, Any]:
    """Run one causal 10 Hz episode and finalize delayed tracking labels."""

    observation, reset_info = env.reset(seed=reset_seed)
    cell = mechanism._cell_key(
        float(reset_info["episode_initial_ability"]),
        str(reset_info["training_response_branch"]),
        reset_info.get("training_response_confirmation_seconds"),
    )
    delay = int(gaze_observation_delay_decisions)
    if delay < 0:
        raise ValueError("gaze observation delay must be non-negative")
    if delay and int(env.observation_space.shape[0]) != 13:
        raise ValueError("shifted gaze is defined only for condition A")
    gaze_delay_buffer: list[float] = []

    def learner_observation(value: np.ndarray) -> np.ndarray:
        result = np.asarray(value, dtype=np.float64).copy()
        if delay:
            gaze_delay_buffer.append(float(result[0]))
            source = max(0, len(gaze_delay_buffer) - 1 - delay)
            result[0] = gaze_delay_buffer[source]
        return result

    history = ContinuousOrderedHistory(
        int(env.observation_space.shape[0]), timing.history_steps
    )
    history.append(learner_observation(observation), None)
    supervisor = MeasuredTaskModeSupervisor(TOLERANCE_M)
    contract = ActionContract(
        config.action_profile,
        parameter_mapping=config.impedance_parameter_mapping,
    )
    current_applied_residual = 0.0
    previous_executed_residual = 0.0
    confirmation_residual: float | None = None
    evidence_errors: list[float] = []
    pending: list[dict[str, Any]] = []
    trace_payloads: list[tuple[dict[str, Any], dict[str, Any]]] = []
    requested_actions: list[float] = []
    gaze_actionable_deadline_seconds = -np.inf
    gaze_consequence_next = False
    patient_response_seen = False
    reduction_hold = AssistanceReductionHold(timing.evidence_decisions)
    terminated = False
    truncated = False

    if exploration_targets is not None:
        exploration_targets = np.asarray(exploration_targets, dtype=np.float64)
        if exploration_targets.shape != (timing.episode_decisions,):
            raise ValueError("exploration target count does not match timing profile")

    for decision_index in range(timing.episode_decisions):
        decision_start_seconds = decision_index * timing.decision_seconds
        if gaze_consequence_next:
            replay_role = "gaze_consequence"
            gaze_consequence_next = False
        elif decision_start_seconds <= gaze_actionable_deadline_seconds + 1e-12:
            replay_role = "gaze_actionable"
        else:
            replay_role = "ordinary_closed_loop"
        state = history.snapshot()
        start_observation = np.asarray(observation, dtype=np.float64).copy()
        mode = supervisor.mode
        policy_decision: ContinuousPolicyDecision | None = None
        if exploration_targets is not None:
            requested_normalized = float(exploration_targets[decision_index])
            selection_mode = "balanced_continuous_exploration"
        else:
            decision_current = (
                confirmation_residual
                if mode is TaskMode.CONFIRM and confirmation_residual is not None
                else current_applied_residual
            )
            policy_decision = learner.decide(
                *state,
                mode=mode,
                current_applied_residual=decision_current,
                deterministic=deterministic,
            )
            requested_normalized = policy_decision.selected_normalized_target
            selection_mode = policy_decision.selection_branch

        proposed_residual = float(
            contract.normalized_to_residual([requested_normalized])[0]
        )
        requested_residual, hold_status = reduction_hold.apply(
            mode=mode,
            proposed_residual=proposed_residual,
            current_applied_residual=current_applied_residual,
            allow_stronger_reduction_restart=bool(
                policy_decision is not None
                and getattr(policy_decision, "processed_gaze_present", False)
                and not getattr(policy_decision, "B_fallback_used", True)
                and policy_decision.selection_branch
                == "qualified_delayed_feasible_gaze_candidate"
            ),
        )
        requested_normalized = float(
            contract.residual_to_normalized([requested_residual])[0]
        )
        if hold_status == "holding_reduction":
            selection_mode = "therapy_reduction_hold"
        elif hold_status == "started_reduction":
            selection_mode = f"{selection_mode}_reduction_started"
        elif hold_status == "interrupted_by_assistance_increase":
            selection_mode = f"{selection_mode}_increase_interrupt"
        elif hold_status == "restarted_stronger_reduction":
            selection_mode = f"{selection_mode}_stronger_reduction_restart"

        next_observation, _, terminated, truncated, info = env.step(
            np.asarray([requested_normalized], dtype=np.float32)
        )
        physical_rows = list(info.get("macro_paper_physical_trace", ()))
        onset_deadline, response_triggered = gaze_role_updates(
            physical_rows,
            reaction_delay_seconds=config.visual_motor.event_reaction_delay_seconds,
            response_triggered=info.get(
                "macro_candidate_response_triggered", ()
            ),
        )
        if onset_deadline is not None:
            gaze_actionable_deadline_seconds = onset_deadline
        if response_triggered and not patient_response_seen:
            gaze_consequence_next = True
            patient_response_seen = True
        block_errors = np.asarray(info["macro_tracking_errors_m"], dtype=float)
        if block_errors.shape != (timing.physical_samples_per_decision,):
            raise RuntimeError("decision did not produce the declared physical samples")
        evidence_errors.extend(float(value) for value in block_errors)
        executed_residual = float(np.asarray(info["policy_action"])[0])
        current_applied_normalized = float(
            contract.residual_to_normalized([current_applied_residual])[0]
        )
        next_applied_normalized = float(
            contract.residual_to_normalized([executed_residual])[0]
        )
        immediate_median = float(np.median(block_errors))
        therapeutic_reward, reward_components = qualified_block_therapeutic_reward(
            block_median_error_m=immediate_median,
            patient_support_impulse_n_s=float(
                info["macro_patient_active_task_support_impulse_n_s"]
            ),
            robot_support_impulse_n_s=float(
                info["macro_robot_task_support_impulse_n_s"]
            ),
            executed_residual=executed_residual,
            previous_executed_residual=previous_executed_residual,
        )

        next_mode = mode
        evidence_boundary = (decision_index + 1) % timing.evidence_decisions == 0
        evidence_median: float | None = None
        if evidence_boundary:
            if len(evidence_errors) != timing.evidence_physical_samples:
                raise RuntimeError("evidence block has the wrong physical length")
            evidence_median = float(np.median(evidence_errors))
            transition = supervisor.observe_completed_block(evidence_median)
            next_mode = transition.current_mode
            if mode is TaskMode.RECOVERY and next_mode is TaskMode.CONFIRM:
                confirmation_residual = executed_residual
            elif mode is TaskMode.CONFIRM or next_mode is not TaskMode.CONFIRM:
                confirmation_residual = None
            evidence_errors.clear()

        next_history = copy.deepcopy(history)
        next_history.append(learner_observation(next_observation), requested_normalized)
        replay_payload = _policy_row(
            decision_index=decision_index,
            state=state,
            next_history=next_history,
            requested_normalized=requested_normalized,
            current_applied_normalized=current_applied_normalized,
            next_applied_normalized=next_applied_normalized,
            therapeutic_reward=therapeutic_reward,
            mode=mode,
            next_mode=next_mode,
            terminated=bool(terminated),
            cell_key=cell,
            replay_role=replay_role,
        )
        pending.append(
            {
                "payload": replay_payload,
                "errors": block_errors.copy(),
            }
        )
        requested_actions.append(float(requested_normalized))

        row = mechanism._continuous_trace_row(
            config=config,
            decision_index=decision_index,
            start_observation=start_observation,
            next_observation=next_observation,
            requested_normalized=requested_normalized,
            therapeutic_reward=therapeutic_reward,
            reward_components=reward_components,
            info=info,
            mode=mode,
            next_mode=next_mode,
            selection_mode=selection_mode,
            policy_decision=policy_decision,
        )
        row.update(
            {
                "timing_profile": timing.name,
                "start_time_seconds": float(decision_index * timing.decision_seconds),
                "end_time_seconds": float(
                    (decision_index + 1) * timing.decision_seconds
                ),
                "evidence_block_boundary": bool(evidence_boundary),
                "completed_evidence_median_tracking_error_m": evidence_median,
                "tracking_target_replay_eligible": False,
                "tracking_target_signed_margin": None,
                "tracking_target_following_decision_indices": [],
                "tracking_target_following_requested_actions": [],
                "replay_role": replay_role,
                "gaze_observation_delay_decisions": delay,
                "reduction_hold_status": hold_status,
                "reduction_hold_remaining_decisions": reduction_hold.remaining,
            }
        )
        trace_payloads.append((row, replay_payload))

        # The oldest pending action now has its own decision interval plus four
        # subsequent intervals: exactly one complete 0.5-second target window.
        if len(pending) >= timing.evidence_decisions:
            target_index = decision_index - timing.evidence_decisions + 1
            target_errors = np.concatenate(
                [item["errors"] for item in pending[: timing.evidence_decisions]]
            )
            if target_errors.shape != (timing.evidence_physical_samples,):
                raise RuntimeError("delayed tracking target has the wrong horizon")
            target_margin = float(np.median(target_errors) / TOLERANCE_M - 1.0)
            target_payload = pending.pop(0)["payload"]
            target_payload["tracking_signed_margin"] = target_margin
            if replay is not None:
                replay.add(
                    **{
                        key: value
                        for key, value in target_payload.items()
                        if key != "decision_index"
                    }
                )
            target_row = trace_payloads[target_index][0]
            target_row["tracking_target_replay_eligible"] = True
            target_row["tracking_target_signed_margin"] = target_margin
            target_row["tracking_target_following_decision_indices"] = list(
                range(target_index + 1, target_index + timing.evidence_decisions)
            )
            target_row["tracking_target_following_requested_actions"] = requested_actions[
                target_index + 1 : target_index + timing.evidence_decisions
            ]

        history = next_history
        observation = next_observation
        current_applied_residual = executed_residual
        previous_executed_residual = executed_residual
        if terminated or truncated:
            break

    if len(trace_payloads) != timing.episode_decisions:
        raise RuntimeError("10 Hz episode ended before the declared 250 decisions")
    if len(pending) != timing.evidence_decisions - 1:
        raise RuntimeError("unexpected number of trace-only trailing decisions")

    trace: list[dict[str, Any]] = []
    for row, _ in trace_payloads:
        trace.append(
            recorder.append_decision(
                row,
                split=split,
                episode_index=episode_index,
                cell_key=cell,
            )
        )
    episode = mechanism._episode_summary(
        episode_index=episode_index,
        reset_info=reset_info,
        trace=trace,
        terminated=terminated,
        truncated=truncated,
    )
    episode.update(
        {
            "timing_profile": timing.name,
            "replay_transition_count": timing.replay_decisions,
            "trace_only_trailing_decision_count": timing.evidence_decisions - 1,
        }
    )
    recorder.episodes.append({"split": split, **mechanism._compact_episode(episode)})
    return episode
