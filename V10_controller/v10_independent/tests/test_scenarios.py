from v10_policy.scenarios import (
    ABILITY_LEVELS,
    ATTENTION_LEVELS,
    ENGAGEMENT_LEVELS,
    TRAJECTORY_PERIOD_LEVELS,
    ability_engagement_factorial_scenarios,
    ability_engagement_attention_factorial_scenarios,
    full_factorial_scenarios,
    one_factor_scenarios,
    scenarios_for_design,
)


def test_ability_engagement_attention_factorial_has_all_combinations() -> None:
    scenarios = ability_engagement_attention_factorial_scenarios()
    assert len(scenarios) == 27
    combinations = {
        (scenario.ability, scenario.engagement_level, scenario.attention_level)
        for scenario in scenarios
    }
    assert len(combinations) == 27


def test_one_factor_design_changes_only_the_declared_factor() -> None:
    scenarios = {scenario.name: scenario for scenario in one_factor_scenarios()}
    reference = scenarios["reference"]
    assert len(scenarios) == 9

    for name, scenario in scenarios.items():
        if name == "reference":
            continue
        changed = {
            field
            for field in (
                "ability",
                "engagement_level",
                "attention_level",
                "trajectory_period_seconds",
            )
            if getattr(scenario, field) != getattr(reference, field)
        }
        expected = {
            "ability": "ability",
            "engagement": "engagement_level",
            "attention": "attention_level",
            "task_speed": "trajectory_period_seconds",
        }[scenario.changed_factor]
        assert changed == {expected}


def test_full_factorial_design_contains_every_level_combination() -> None:
    scenarios = full_factorial_scenarios()
    assert len(scenarios) == 81
    combinations = {
        (
            scenario.ability,
            scenario.engagement_level,
            scenario.attention_level,
            scenario.trajectory_period_seconds,
        )
        for scenario in scenarios
    }
    assert len(combinations) == 81


def test_ability_engagement_factorial_covers_all_matched_combinations() -> None:
    scenarios = ability_engagement_factorial_scenarios()
    assert len(scenarios) == 9
    combinations = {
        (scenario.ability, scenario.engagement_level)
        for scenario in scenarios
    }
    assert combinations == {
        (ability, engagement)
        for ability in ABILITY_LEVELS.values()
        for engagement in ENGAGEMENT_LEVELS.values()
    }
    assert all(
        scenario.attention_level == ATTENTION_LEVELS["reference"]
        and scenario.trajectory_period_seconds
        == TRAJECTORY_PERIOD_LEVELS["reference"]
        for scenario in scenarios
    )


def test_ability_engagement_factorial_contains_decisive_patient_states() -> None:
    names = {
        scenario.name for scenario in ability_engagement_factorial_scenarios()
    }
    assert {
        "ability_low__engagement_high",
        "ability_high__engagement_low",
        "ability_high__engagement_high",
    } <= names
    assert scenarios_for_design("ability_engagement_factorial") == (
        ability_engagement_factorial_scenarios()
    )


def test_low_engagement_is_a_low_but_task_responsive_state() -> None:
    assert ENGAGEMENT_LEVELS == {
        "low": 0.50,
        "reference": 0.70,
        "high": 0.95,
    }
