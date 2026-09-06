"""Frozen outer-loop timing profiles for complete-session training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class OuterTimingProfile:
    """Derive every policy/evidence count from physical-time semantics."""

    name: str
    physical_hz: float
    policy_hz: float
    episode_seconds: float
    history_seconds: float
    evidence_seconds: float
    exploration_hold_seconds: float
    legacy_learner_gamma: float = 0.95
    legacy_environment_gamma: float = 0.99
    legacy_period_seconds: float = 0.5

    def __post_init__(self) -> None:
        values = (
            self.physical_hz,
            self.policy_hz,
            self.episode_seconds,
            self.history_seconds,
            self.evidence_seconds,
            self.exploration_hold_seconds,
            self.legacy_period_seconds,
        )
        if not all(math.isfinite(value) and value > 0.0 for value in values):
            raise ValueError("timing values must be finite and positive")
        for name, value in (
            ("physical samples per decision", self.physical_hz / self.policy_hz),
            ("history steps", self.history_seconds * self.policy_hz),
            ("evidence decisions", self.evidence_seconds * self.policy_hz),
            ("episode decisions", self.episode_seconds * self.policy_hz),
            ("exploration hold decisions", self.exploration_hold_seconds * self.policy_hz),
        ):
            if not math.isclose(value, round(value), abs_tol=1e-9, rel_tol=0.0):
                raise ValueError(f"{name} must be an integer")
        if self.evidence_decisions > self.episode_decisions:
            raise ValueError("evidence horizon cannot exceed the episode")

    @property
    def decision_seconds(self) -> float:
        return 1.0 / self.policy_hz

    @property
    def physical_samples_per_decision(self) -> int:
        return int(round(self.physical_hz / self.policy_hz))

    @property
    def history_steps(self) -> int:
        return int(round(self.history_seconds * self.policy_hz))

    @property
    def evidence_decisions(self) -> int:
        return int(round(self.evidence_seconds * self.policy_hz))

    @property
    def evidence_physical_samples(self) -> int:
        return self.evidence_decisions * self.physical_samples_per_decision

    @property
    def episode_decisions(self) -> int:
        return int(round(self.episode_seconds * self.policy_hz))

    @property
    def physical_samples_per_episode(self) -> int:
        return self.episode_decisions * self.physical_samples_per_decision

    @property
    def replay_decisions(self) -> int:
        return self.episode_decisions - self.evidence_decisions + 1

    @property
    def replay_decision_indices(self) -> tuple[int, ...]:
        return tuple(range(self.replay_decisions))

    @property
    def exploration_hold_decisions(self) -> int:
        return int(round(self.exploration_hold_seconds * self.policy_hz))

    def elapsed_time_gamma(self, legacy_gamma: float) -> float:
        gamma = float(legacy_gamma)
        if not 0.0 < gamma <= 1.0:
            raise ValueError("discount must lie in (0, 1]")
        return gamma ** (self.decision_seconds / self.legacy_period_seconds)

    @property
    def learner_gamma(self) -> float:
        return self.elapsed_time_gamma(self.legacy_learner_gamma)

    @property
    def environment_gamma(self) -> float:
        return self.elapsed_time_gamma(self.legacy_environment_gamma)

    def manifest(self) -> dict[str, object]:
        result = asdict(self)
        result.update(
            {
                "decision_seconds": self.decision_seconds,
                "physical_samples_per_decision": self.physical_samples_per_decision,
                "history_steps": self.history_steps,
                "evidence_decisions": self.evidence_decisions,
                "evidence_physical_samples": self.evidence_physical_samples,
                "episode_decisions": self.episode_decisions,
                "physical_samples_per_episode": self.physical_samples_per_episode,
                "replay_decisions": self.replay_decisions,
                "exploration_hold_decisions": self.exploration_hold_decisions,
                "learner_gamma": self.learner_gamma,
                "environment_gamma": self.environment_gamma,
            }
        )
        return result


OUTER_10HZ_HISTORY_4S_OUTCOME_0P5S = OuterTimingProfile(
    name="outer10hz_history4s_outcome0p5s",
    physical_hz=50.0,
    policy_hz=10.0,
    episode_seconds=25.0,
    history_seconds=4.0,
    evidence_seconds=0.5,
    exploration_hold_seconds=2.0,
)
