"""V10 policy metadata and inference helpers."""

from .model_metadata import ModelMetadata, sha256_file
from .controllers import (
    ConstantResidualController,
    FixedController,
    RuleAANController,
    SACController,
)
from .evaluation import EpisodeMetrics, evaluate_controllers, evaluate_episode
from .inference import actual_model_parity, load_validated_sac
from .paired_analysis import (
    PairedEstimate,
    paired_bootstrap_estimate,
    paired_controller_summary,
)
from .real_robot_comparison_conditions import (
    ErrorReductionRuleImpedance,
    FixedReferenceImpedance,
    RuleImpedanceDecision,
)
from .scenarios import (
    EvaluationScenario,
    full_factorial_scenarios,
    one_factor_scenarios,
)
from .training import SACTrainingConfig, TrainingResult, train_sac

__all__ = [
    "ConstantResidualController",
    "EpisodeMetrics",
    "FixedController",
    "EvaluationScenario",
    "ErrorReductionRuleImpedance",
    "FixedReferenceImpedance",
    "ModelMetadata",
    "PairedEstimate",
    "RuleAANController",
    "RuleImpedanceDecision",
    "SACTrainingConfig",
    "SACController",
    "TrainingResult",
    "actual_model_parity",
    "evaluate_controllers",
    "evaluate_episode",
    "full_factorial_scenarios",
    "load_validated_sac",
    "one_factor_scenarios",
    "paired_bootstrap_estimate",
    "paired_controller_summary",
    "sha256_file",
    "train_sac",
]
