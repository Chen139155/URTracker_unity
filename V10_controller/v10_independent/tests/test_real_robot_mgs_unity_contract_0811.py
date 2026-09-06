from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
UNITY_SCRIPTS = WORKSPACE_ROOT / "URTracker_unity" / "Assets" / "Scripts"
UNITY_SCENE = WORKSPACE_ROOT / "URTracker_unity" / "Assets" / "Scenes" / "GameScene.unity"
UNITY_TIME_SETTINGS = (
    WORKSPACE_ROOT / "URTracker_unity" / "ProjectSettings" / "TimeManager.asset"
)
MAIN_0811 = (
    WORKSPACE_ROOT / "URTracker_unity" / "Unity_py_comunicate" / "main_test_0811.py"
)


def test_new_unity_receiver_is_versioned_and_does_not_use_old_blackout_phases() -> None:
    receiver = (UNITY_SCRIPTS / "ExperimentCueReceiver0811.cs").read_text(encoding="utf-8")
    assert "class ExperimentCueReceiver0811" in receiver
    assert 'CueTopic = "v10_experiment_cue_0811"' in receiver
    assert 'topic = "V10ExperimentCueAck0811"' in receiver
    assert "acceleration_window_variable_speed_180s_0816" in receiver
    assert "event_G_peripheral_marker" not in receiver  # phase arrives from the frozen Python schedule
    assert "vision_off" not in receiver
    assert "blackout" not in receiver.lower()
    assert 'cue.marker_mode == "peripheral"' in receiver
    assert 'cue.marker_mode == "concentric"' in receiver
    assert "SelectPeripheralViewport(" in receiver
    assert "case \"left\": return new Vector2(0.08f, 0.50f)" in receiver
    assert "case \"right\": return new Vector2(0.92f, 0.50f)" in receiver
    assert "viewport.x * Screen.width" in receiver
    assert "viewport.y * Screen.height" in receiver
    assert "eventMarkerRect.sizeDelta = new Vector2(120f, 120f)" in receiver
    assert 'marker_color_rgba = "#FF5814FF"' in receiver
    assert "marker_pixel_x = markerPixelPosition.x" in receiver
    assert "marker_viewport_x = appliedMarkerViewport.x" in receiver
    assert "ResolveDisplayCamera()" in receiver
    assert "candidate.targetDisplay == 0 && candidate.targetTexture == null" in receiver
    assert "Camera camera = Camera.main;" not in receiver
    assert receiver.count('new GameObject("Instruction")') == 1
    assert "LayoutInstruction(cue)" in receiver
    assert 'appliedInstructionLayout = "marker_below"' in receiver
    assert 'appliedInstructionLayout = "marker_above"' in receiver
    assert "private const float InstructionVisibleSeconds = 2f" in receiver
    assert "Time.realtimeSinceStartup - phaseAppliedAt < visibleSeconds" in receiver
    assert "float squareRadius = Mathf.Max(Mathf.Abs(dx), Mathf.Abs(dy))" in receiver
    assert 'marker_shape = "square_outline"' in receiver
    assert "actual_target_phase_degrees = taskController != null" in receiver
    assert 'cue.visual_trigger_mode == "speed_minimum_window"' in receiver
    assert 'StartVisualTrigger("eligible_trigger", offset)' in receiver
    assert 'StartVisualTrigger("deadline_trigger", offset)' in receiver
    assert "actual_speed_phase_from_minimum_s" in receiver
    assert "actual_target_speed_increasing" in receiver
    assert "acknowledged: !windowedVisualCue || visualTriggerOccurred" in receiver
    assert "? Mathf.Repeat(" in receiver
    assert "instructionText.fontSize = 46" in receiver
    assert "instructionText.fontStyle = FontStyle.Bold" in receiver
    assert "instructionOutline.effectDistance = new Vector2(2.5f, -2.5f)" in receiver
    assert "instruction_layout = appliedInstructionLayout" in receiver
    assert "instruction_currently_visible = instructionText != null && instructionText.enabled" in receiver
    assert "instruction_visible_seconds = EffectiveInstructionVisibleSeconds(cue)" in receiver
    assert "instruction_font_size = instructionText != null ? instructionText.fontSize : 0" in receiver
    assert "SelectVisiblePeripheralOffset" not in receiver
    assert "taskController.RadiusUnits" not in receiver
    assert 'ShowOnlyUIPanel("GameUI")' in receiver
    start_body = receiver.split("private void Start()", 1)[1].split(
        "private void Update()", 1
    )[0]
    assert "SuppressLegacyParticipantUi();" in start_body
    assert start_body.index("SuppressLegacyParticipantUi();") < start_body.index(
        "new SubscriberSocket()"
    )
    suppression_body = receiver.split(
        "private void SuppressLegacyParticipantUi()", 1
    )[1].split("private void Update()", 1)[0]
    assert "Destroy(historical.gameObject);" in suppression_body
    assert "stageFlowManager.stageNameText.enabled = false" in suppression_body
    assert "stageFlowManager.timerText.enabled = false" in suppression_body
    assert "HideLegacyEvaluationUi();" in suppression_body
    assert "stageFlowManager.stageNameText.enabled = false" in receiver
    assert "stageFlowManager.timerText.enabled = false" in receiver
    assert "zmqManager.metricsBar_e_c.gameObject" in receiver
    assert "zmqManager.metricsBar_e_m.gameObject" in receiver
    assert "zmqManager.mctsActionText.gameObject" in receiver
    assert "FindObjectsOfType<TimerUI>" not in receiver
    assert "legacyTimer.timerText.gameObject" not in receiver
    assert 'statusText.text = currentCue.phase == "startup_hold"' in receiver
    assert '"上肢康复训练\\n预备阶段"' in receiver
    assert "public bool TryStartPreparedTrial()" in receiver
    assert "PublishOperatorStartAck();" in receiver
    assert "sequence = OperatorStartAckSequence" in receiver
    assert "DisableLegacyAudioTask();" in receiver
    assert "legacyAudioTask.enableAudioTask = false" in receiver
    assert "legacyAudioTask.enabled = false" in receiver
    assert '"上肢康复训练"' in receiver
    assert '$"V10 试次 | {currentCue.phase}' not in receiver

    scene = UNITY_SCENE.read_text(encoding="utf-8")
    audio_component = scene.split("m_Name: AudioTaskController", 1)[1].split(
        "--- !u!4 &1454175966", 1
    )[0]
    assert "enableAudioTask: 0" in audio_component
    script_block = audio_component.split("MonoBehaviour:", 1)[1]
    assert "m_Enabled: 0" in script_block


def test_versioned_task_uses_fixed_radius_and_phase_balanced_variable_speed() -> None:
    task = (UNITY_SCRIPTS / "V10ExperimentTask0811.cs").read_text(encoding="utf-8")
    assert "class V10ExperimentTask0811" in task
    assert 'MotionProfileId = "legacy_cosine_mean_aligned_phase_balanced"' in task
    assert "SpeedModulationPeriodSeconds = 3.5f" in task
    assert "SpeedModulationAmplitudeRatio = 22f / 30f" in task
    assert "StartupHalfCycleSeconds = 2f" in task
    assert "MechanicalDemandRampSeconds = 1f" in task
    assert "Mathf.PI + Mathf.PI * trialElapsedSeconds / StartupHalfCycleSeconds" in task
    assert "trialElapsedSeconds - StartupHalfCycleSeconds" in task
    assert "ComputeAngularSpeedDegreesPerSecond()" in task
    assert "MechanicalDemandEnvelope(" in task
    assert "currentAngularSpeedDegreesPerSecond = ComputeAngularSpeedDegreesPerSecond();" in task
    assert "SpeedPhaseFromMinimumSeconds" in task
    assert "TargetSpeedIncreasing" in task
    assert "angleDegrees -= currentAngularSpeedDegreesPerSecond * Time.deltaTime" in task
    assert "legacy.enableRadiusChange = false" in task
    assert "secondaryObject.transform.position" in task

    receiver = (UNITY_SCRIPTS / "ExperimentCueReceiver0811.cs").read_text(
        encoding="utf-8"
    )
    assert "taskController.ApplyMotionPhase(" in receiver
    assert 'cue.phase == "event_M_mechanical_demand"' in receiver
    assert "actual_target_angular_speed_degrees_s" in receiver
    assert "mechanical_demand_envelope_active" in receiver


def test_runtime_render_cap_preserves_fixed_physics_timestep() -> None:
    receiver = (UNITY_SCRIPTS / "ExperimentCueReceiver0811.cs").read_text(
        encoding="utf-8"
    )
    assert "private const int RuntimeTargetFrameRate = 120;" in receiver

    start_body = receiver.split("private void Start()", 1)[1].split(
        "private void SuppressLegacyParticipantUi()", 1
    )[0]
    assert "QualitySettings.vSyncCount = 0;" in start_body
    assert "Application.targetFrameRate = RuntimeTargetFrameRate;" in start_body

    time_settings = UNITY_TIME_SETTINGS.read_text(encoding="utf-8")
    assert "Fixed Timestep: 0.02" in time_settings


def test_top_timer_supports_external_countdown_and_trial_timing() -> None:
    timer = (UNITY_SCRIPTS / "TimerUI.cs").read_text(encoding="utf-8")
    timer_start = timer.split("void Start()", 1)[1].split("void Update()", 1)[0]
    assert "StartTimer();" not in timer_start
    assert 'timerText.text = "00:00";' in timer_start
    assert "public void StartCountdown(float seconds)" in timer
    assert "timerText.text = displayedSeconds.ToString();" in timer
    assert 'string.Format("准备 {0}", displayedSeconds)' not in timer

    menu = (UNITY_SCRIPTS / "MainMenuController.cs").read_text(encoding="utf-8")
    click_body = menu.split("public void OnPlayButtonClicked()", 1)[1].split(
        "public void OnSettingButtonClicked", 1
    )[0]
    assert "public TimerUI trialTimer;" in menu
    assert "formalReceiver.TryStartPreparedTrial()" in click_body
    assert "trialTimer.StartTimer();" in click_body

    receiver = (UNITY_SCRIPTS / "ExperimentCueReceiver0811.cs").read_text(
        encoding="utf-8"
    )
    assert "trialTimer.StartCountdown(currentCue.duration_seconds);" in receiver
    assert "trialTimer.StartTimer();" in receiver
    assert "trialTimer.StopTimer();" in receiver

    scene = UNITY_SCENE.read_text(encoding="utf-8")
    menu_component = scene.split("--- !u!114 &1061956223", 1)[1].split(
        "--- !u!1 &1071762190", 1
    )[0]
    assert "trialTimer: {fileID: 362034411}" in menu_component


def test_current_0811_robot_entry_exposes_only_explicit_new_protocol() -> None:
    source = MAIN_0811.read_text(encoding="utf-8")
    assert 'choices=["none", "paper-180"]' in source
    assert "Versioned 180 s phase-balanced 2G/2S/1M paper protocol" in source
    assert "MGSProtocolRuntime0811" in source
    assert "runtime_stream_timeout_30s" in source
    assert "parameter_receipt_timeout_30s" in source
    assert "robot target remains at its startup state until trial time zero" in source
    assert "MGS_OPERATOR_START_ACK_SEQUENCE" in source
    assert "startup_deadline_seconds = None" in source
    assert "mgs_acknowledgement_details" in source
    assert "evaluate_visual_trigger_eligibility_0816(" in source
    assert "recent_tracking_errors_m=[row[1] for row in recent_rows]" in source
    assert "acknowledgement_details=mgs_acknowledgement_details" in source
    assert "visual_trigger_eligibility=trigger_eligibility" in source
