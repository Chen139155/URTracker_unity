using System;
using System.Collections.Generic;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Versioned Unity endpoint for the V10 180 s phase-balanced M/G/S human experiment.
/// It listens on a new topic, so the historical closed-eye experiment remains
/// available until this protocol is explicitly started by Python.
/// </summary>
public sealed class ExperimentCueReceiver0811 : MonoBehaviour
{
    private const string ProtocolId = "v10_real_robot_gs2m_gaze2p5s_acceleration_window_variable_speed_180s_0816";
    private const string CueTopic = "v10_experiment_cue_0811";
    private const int OperatorStartAckSequence = -999;
    private const float InstructionVisibleSeconds = 2f;
    private const int RuntimeTargetFrameRate = 120;

    [Serializable]
    private sealed class ExperimentCue0811
    {
        public string protocol_id;
        public int sequence;
        public string phase;
        public float duration_seconds;
        public float target_frequency_hz = 0.10f;
        public string event_code;
        public int? event_position;
        public string marker_mode = "none";
        public bool marker_visible;
        public string marker_direction = "auto";
        public int start_quadrant;
        public string event_order;
        public string instruction;
        public string visual_trigger_mode = "immediate";
        public float visual_trigger_window_half_width_seconds;
        public bool visual_trigger_force_at_deadline;
        public bool trigger_eligible;
        public Dictionary<string, object> trigger_eligibility;
    }

    private SubscriberSocket subscriber;
    private PublisherSocket publisher;
    private bool netMqAcquired;
    private bool activated;
    private bool preparedForOperatorStart;
    private bool operatorStartAccepted;
    private bool visualTriggerArmed;
    private bool visualTriggerWindowEntered;
    private bool visualTriggerOccurred;
    private string visualTriggerType = "none";
    private float visualTriggerOffsetFromMinimumSeconds;
    private bool visualTriggerEligibleAtOnset;
    private Dictionary<string, object> visualTriggerEligibilityAtOnset;
    private int lastAppliedSequence = int.MinValue;
    private float phaseAppliedAt;
    private ExperimentCue0811 currentCue;
    private StageFlowManager stageFlowManager;
    private TimerUI trialTimer;
    private TargetControl legacyTargetControl;
    private V10ExperimentTask0811 taskController;
    private Canvas overlayCanvas;
    private GameObject eventMarker;
    private RectTransform eventMarkerRect;
    private Texture2D eventMarkerTexture;
    private Sprite eventMarkerSprite;
    private RectTransform instructionRect;
    private Text instructionText;
    private Text statusText;
    private string appliedInstructionLayout = "bottom_center";
    private string appliedMarkerDirection = "none";
    private Vector2 appliedMarkerViewport = new Vector2(0.5f, 0.5f);
    private Vector3 appliedMarkerWorldPosition = Vector3.zero;
    private bool legacyStageUiCaptured;
    private bool legacyStageNameEnabled;
    private bool legacyTimerEnabled;
    private string legacyStageNameText;
    private string legacyTimerText;
    private readonly List<GameObject> legacyEvaluationUiObjects = new List<GameObject>();
    private readonly List<bool> legacyEvaluationUiActiveStates = new List<bool>();

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void Bootstrap()
    {
        if (FindObjectOfType<ExperimentCueReceiver0811>() != null)
        {
            return;
        }
        GameObject host = new GameObject("ExperimentCueReceiver0811");
        DontDestroyOnLoad(host);
        host.AddComponent<ExperimentCueReceiver0811>();
    }

    private void Start()
    {
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = RuntimeTargetFrameRate;
        Application.runInBackground = true;
        SuppressLegacyParticipantUi();
        NetMqPlayModeLifecycle.Acquire();
        netMqAcquired = true;

        subscriber = new SubscriberSocket();
        subscriber.Connect("tcp://127.0.0.1:6001");
        subscriber.Subscribe(CueTopic);
        subscriber.Options.ReceiveHighWatermark = 20;
        subscriber.Options.Linger = TimeSpan.Zero;

        publisher = new PublisherSocket();
        publisher.Connect("tcp://127.0.0.1:6005");
        publisher.Options.Linger = TimeSpan.Zero;
        Debug.Log("[V10Experiment0811] M/G/S receiver ready");
    }

    private void SuppressLegacyParticipantUi()
    {
        ExperimentCueReceiver historical = FindObjectOfType<ExperimentCueReceiver>();
        if (historical != null)
        {
            Destroy(historical.gameObject);
        }

        stageFlowManager = FindObjectOfType<StageFlowManager>();
        MainMenuController mainMenuController = FindObjectOfType<MainMenuController>();
        trialTimer = mainMenuController != null ? mainMenuController.trialTimer : null;
        DisableLegacyAudioTask();
        if (stageFlowManager != null && !legacyStageUiCaptured)
        {
            legacyStageUiCaptured = true;
            if (stageFlowManager.stageNameText != null)
            {
                legacyStageNameEnabled = stageFlowManager.stageNameText.enabled;
                legacyStageNameText = stageFlowManager.stageNameText.text;
                stageFlowManager.stageNameText.enabled = false;
            }
            if (stageFlowManager.timerText != null)
            {
                legacyTimerEnabled = stageFlowManager.timerText.enabled;
                legacyTimerText = stageFlowManager.timerText.text;
                stageFlowManager.timerText.enabled = false;
            }
        }
        HideLegacyEvaluationUi();
    }

    private void Update()
    {
        if (subscriber != null)
        {
            List<string> frames = null;
            while (subscriber.TryReceiveMultipartStrings(ref frames))
            {
                if (frames == null || frames.Count < 2 || frames[0] != CueTopic)
                {
                    continue;
                }
                ExperimentCue0811 cue = JsonConvert.DeserializeObject<ExperimentCue0811>(frames[1]);
                if (cue != null && cue.protocol_id == ProtocolId)
                {
                    ApplyCue(cue);
                }
            }
        }
        UpdateVisualTrigger();
        UpdateStatusAndMarker();
    }

    private void ActivateNewProtocol()
    {
        if (activated)
        {
            return;
        }

        SuppressLegacyParticipantUi();
        legacyTargetControl = FindObjectOfType<TargetControl>();
        if (legacyTargetControl == null)
        {
            throw new InvalidOperationException("The primary target has no TargetControl component");
        }
        taskController = legacyTargetControl.gameObject.GetComponent<V10ExperimentTask0811>();
        if (taskController == null)
        {
            taskController = legacyTargetControl.gameObject.AddComponent<V10ExperimentTask0811>();
        }
        taskController.InitializeFromLegacy(legacyTargetControl);
        DisableLegacyAudioTask();
        BuildOverlay();
        BuildEventMarker();
        overlayCanvas.gameObject.SetActive(false);
        activated = true;
    }

    private void DisableLegacyAudioTask()
    {
        AudioTaskController legacyAudioTask = FindObjectOfType<AudioTaskController>();
        if (legacyAudioTask == null)
        {
            return;
        }
        legacyAudioTask.enableAudioTask = false;
        if (legacyAudioTask.audioSource != null)
        {
            legacyAudioTask.audioSource.Stop();
        }
        legacyAudioTask.enabled = false;
    }

    private void ApplyCue(ExperimentCue0811 cue)
    {
        ActivateNewProtocol();
        bool windowedVisualCue = IsWindowedVisualCue(cue);
        if (cue.sequence != lastAppliedSequence)
        {
            lastAppliedSequence = cue.sequence;
            currentCue = cue;
            phaseAppliedAt = Time.realtimeSinceStartup;
            visualTriggerArmed = false;
            visualTriggerWindowEntered = false;
            visualTriggerOccurred = false;
            visualTriggerType = "none";
            visualTriggerOffsetFromMinimumSeconds = 0f;
            visualTriggerEligibleAtOnset = false;
            visualTriggerEligibilityAtOnset = null;

            if (cue.phase == "startup_hold")
            {
                preparedForOperatorStart = true;
                operatorStartAccepted = false;
                taskController.HoldAtStartQuadrant(cue.start_quadrant);
            }
            else if (cue.phase == "finish")
            {
                preparedForOperatorStart = false;
                HideEventMarker();
                taskController.FinishTrial();
                if (trialTimer != null)
                {
                    trialTimer.StopTimer();
                }
                if (stageFlowManager != null)
                {
                    stageFlowManager.FinishExternalExperimentFlow();
                }
            }
            else
            {
                if (currentCue.phase == "initial_establishment")
                {
                    if (trialTimer != null)
                    {
                        trialTimer.StartTimer();
                    }
                    taskController.StartTrial(
                        cue.start_quadrant,
                        cue.target_frequency_hz,
                        cue.duration_seconds);
                }
                else
                {
                    taskController.ApplyMotionPhase(
                        cue.target_frequency_hz,
                        cue.duration_seconds,
                        cue.phase == "event_M_mechanical_demand");
                }
                if (windowedVisualCue)
                {
                    HideEventMarker();
                    visualTriggerArmed = true;
                }
                else
                {
                    ApplyMarker(cue);
                }
            }

            instructionText.text = cue.instruction ?? string.Empty;
            LayoutInstruction(cue);
            UpdateInstructionVisibility();
            Debug.Log(
                $"[V10Experiment0811] sequence={cue.sequence} phase={cue.phase} " +
                $"event={cue.event_code} frequency={cue.target_frequency_hz:F3}Hz " +
                $"marker={cue.marker_mode}/{cue.marker_visible}"
            );
        }
        else if (windowedVisualCue && currentCue != null)
        {
            currentCue.trigger_eligible = cue.trigger_eligible;
            currentCue.trigger_eligibility = cue.trigger_eligibility;
        }
        PublishAck(
            currentCue ?? cue,
            acknowledged: !windowedVisualCue || visualTriggerOccurred,
            triggerOccurred: visualTriggerOccurred,
            triggerType: visualTriggerType,
            triggerOffsetFromMinimumSeconds: visualTriggerOffsetFromMinimumSeconds
        );
        if (operatorStartAccepted && cue.phase == "startup_hold")
        {
            PublishOperatorStartAck();
        }
    }

    private static bool IsWindowedVisualCue(ExperimentCue0811 cue)
    {
        return cue != null
            && cue.marker_visible
            && cue.visual_trigger_mode == "speed_minimum_window";
    }

    private void UpdateVisualTrigger()
    {
        if (!visualTriggerArmed || currentCue == null || taskController == null)
        {
            return;
        }

        float halfWidth = Mathf.Max(
            0f,
            currentCue.visual_trigger_window_half_width_seconds
        );
        float offset = taskController.SpeedPhaseFromMinimumSeconds;
        bool insideWindow = offset >= -halfWidth && offset <= halfWidth;
        if (insideWindow)
        {
            visualTriggerWindowEntered = true;
            if (currentCue.trigger_eligible)
            {
                StartVisualTrigger("eligible_trigger", offset);
                return;
            }
        }
        if (
            visualTriggerWindowEntered
            && currentCue.visual_trigger_force_at_deadline
            && offset >= halfWidth
        )
        {
            StartVisualTrigger("deadline_trigger", offset);
        }
    }

    private void StartVisualTrigger(string triggerType, float offsetFromMinimumSeconds)
    {
        visualTriggerArmed = false;
        visualTriggerOccurred = true;
        visualTriggerType = triggerType;
        visualTriggerOffsetFromMinimumSeconds = offsetFromMinimumSeconds;
        visualTriggerEligibleAtOnset = currentCue.trigger_eligible;
        visualTriggerEligibilityAtOnset = currentCue.trigger_eligibility != null
            ? new Dictionary<string, object>(currentCue.trigger_eligibility)
            : null;
        phaseAppliedAt = Time.realtimeSinceStartup;
        ApplyMarker(currentCue);
        LayoutInstruction(currentCue);
        UpdateInstructionVisibility();
        PublishAck(
            currentCue,
            acknowledged: true,
            triggerOccurred: true,
            triggerType: visualTriggerType,
            triggerOffsetFromMinimumSeconds: visualTriggerOffsetFromMinimumSeconds
        );
        Debug.Log(
            $"[V10Experiment0811] visual onset type={visualTriggerType} " +
            $"speed_phase_from_minimum={visualTriggerOffsetFromMinimumSeconds:F3}s " +
            $"speed={taskController.CurrentAngularSpeedDegreesPerSecond:F2}deg/s"
        );
    }

    public bool TryStartPreparedTrial()
    {
        if (!preparedForOperatorStart || currentCue == null || currentCue.phase != "startup_hold")
        {
            return false;
        }
        if (operatorStartAccepted)
        {
            return true;
        }

        operatorStartAccepted = true;
        if (overlayCanvas != null)
        {
            overlayCanvas.gameObject.SetActive(true);
        }
        if (stageFlowManager != null)
        {
            stageFlowManager.StartExternalExperimentFlow();
        }
        ActivateParticipantFacingUi();
        taskController.HoldAtStartQuadrant(currentCue.start_quadrant);
        if (trialTimer != null)
        {
            trialTimer.StartCountdown(currentCue.duration_seconds);
        }
        PublishOperatorStartAck();
        Debug.Log("[V10Experiment0811] Operator accepted Start; pretrial countdown begins");
        return true;
    }

    private void ApplyMarker(ExperimentCue0811 cue)
    {
        if (!cue.marker_visible || cue.marker_mode == "none")
        {
            HideEventMarker();
            return;
        }
        if (eventMarker == null)
        {
            throw new InvalidOperationException("The event marker was not created");
        }

        Vector3 targetPosition = taskController.CurrentTargetPosition;
        if (cue.marker_mode == "concentric")
        {
            appliedMarkerDirection = "concentric";
            PositionMarkerOnTarget(targetPosition);
        }
        else if (cue.marker_mode == "peripheral")
        {
            Vector2 viewport = SelectPeripheralViewport(
                cue.marker_direction,
                targetPosition,
                out appliedMarkerDirection
            );
            PositionMarkerAtViewport(viewport, targetPosition);
        }
        else
        {
            throw new InvalidOperationException("Unsupported marker mode: " + cue.marker_mode);
        }
        eventMarker.SetActive(true);
    }

    private Vector2 SelectPeripheralViewport(
        string requestedDirection,
        Vector3 targetPosition,
        out string selectedDirection
    )
    {
        string normalized = (requestedDirection ?? "auto").ToLowerInvariant();
        if (normalized != "auto")
        {
            selectedDirection = normalized;
            return PeripheralViewport(normalized);
        }

        Camera camera = ResolveDisplayCamera();
        if (camera == null)
        {
            throw new InvalidOperationException("A main camera is required to place the peripheral marker");
        }
        Vector3 targetViewport3 = camera.WorldToViewportPoint(targetPosition);
        Vector2 targetViewport = new Vector2(targetViewport3.x, targetViewport3.y);
        string[] directions = { "up", "down", "left", "right" };
        float bestDistance = float.NegativeInfinity;
        selectedDirection = "up";
        Vector2 selectedViewport = PeripheralViewport(selectedDirection);
        foreach (string direction in directions)
        {
            Vector2 candidate = PeripheralViewport(direction);
            float distance = (candidate - targetViewport).sqrMagnitude;
            if (distance > bestDistance)
            {
                bestDistance = distance;
                selectedDirection = direction;
                selectedViewport = candidate;
            }
        }
        return selectedViewport;
    }

    private static Vector2 PeripheralViewport(string direction)
    {
        switch ((direction ?? string.Empty).ToLowerInvariant())
        {
            case "up": return new Vector2(0.50f, 0.88f);
            case "down": return new Vector2(0.50f, 0.12f);
            case "left": return new Vector2(0.08f, 0.50f);
            case "right": return new Vector2(0.92f, 0.50f);
            default: throw new InvalidOperationException("Unsupported peripheral marker direction: " + direction);
        }
    }

    private void PositionMarkerAtViewport(Vector2 viewport, Vector3 targetPosition)
    {
        Camera camera = ResolveDisplayCamera();
        if (camera == null || eventMarkerRect == null)
        {
            throw new InvalidOperationException("The camera and screen-space marker must exist");
        }
        Vector3 targetViewport = camera.WorldToViewportPoint(targetPosition);
        appliedMarkerViewport = viewport;
        appliedMarkerWorldPosition = camera.ViewportToWorldPoint(
            new Vector3(viewport.x, viewport.y, targetViewport.z)
        );
        eventMarkerRect.position = new Vector3(
            viewport.x * Screen.width,
            viewport.y * Screen.height,
            0f
        );
    }

    private void PositionMarkerOnTarget(Vector3 targetPosition)
    {
        Camera camera = ResolveDisplayCamera();
        if (camera == null || eventMarkerRect == null)
        {
            throw new InvalidOperationException("The camera and screen-space marker must exist");
        }
        Vector3 screen = camera.WorldToScreenPoint(targetPosition);
        appliedMarkerViewport = new Vector2(
            screen.x / Mathf.Max(1f, Screen.width),
            screen.y / Mathf.Max(1f, Screen.height)
        );
        appliedMarkerWorldPosition = targetPosition;
        eventMarkerRect.position = new Vector3(screen.x, screen.y, 0f);
    }

    private static Camera ResolveDisplayCamera()
    {
        // GameScene contains both a legacy render-texture camera and the camera
        // that actually renders the participant's Game view. Both are tagged
        // MainCamera, so Camera.main is not a reliable screen projection here.
        Camera fallback = null;
        foreach (Camera candidate in Camera.allCameras)
        {
            if (candidate == null || !candidate.enabled || !candidate.gameObject.activeInHierarchy)
            {
                continue;
            }
            if (fallback == null)
            {
                fallback = candidate;
            }
            if (candidate.targetDisplay == 0 && candidate.targetTexture == null)
            {
                return candidate;
            }
        }
        return fallback;
    }

    private void UpdateStatusAndMarker()
    {
        if (!activated || currentCue == null)
        {
            return;
        }
        if (eventMarker != null && eventMarker.activeSelf && currentCue.marker_mode == "peripheral")
        {
            // A gaze cue is defined in screen space, not by a world-space task
            // radius. Keep its normalized peripheral location fixed even if
            // the moving target or Game-view resolution changes.
            PositionMarkerAtViewport(appliedMarkerViewport, taskController.CurrentTargetPosition);
        }
        else if (eventMarker != null && eventMarker.activeSelf && currentCue.marker_mode == "concentric")
        {
            PositionMarkerOnTarget(taskController.CurrentTargetPosition);
            LayoutInstruction(currentCue);
        }

        UpdateInstructionVisibility();

        // Internal phase names, event codes and controller state remain in the
        // acknowledgement/log stream. They are deliberately not shown to the
        // participant because they can reveal the experimental manipulation.
        statusText.text = currentCue.phase == "startup_hold"
            ? "上肢康复训练\n预备阶段"
            : "上肢康复训练";
    }

    private void LayoutInstruction(ExperimentCue0811 cue)
    {
        if (instructionRect == null || instructionText == null)
        {
            return;
        }

        instructionText.fontSize = 46;
        instructionText.fontStyle = FontStyle.Bold;
        instructionText.horizontalOverflow = HorizontalWrapMode.Wrap;
        instructionText.verticalOverflow = VerticalWrapMode.Overflow;

        if (cue.marker_visible && (cue.marker_mode == "peripheral" || cue.marker_mode == "concentric"))
        {
            instructionRect.anchorMin = appliedMarkerViewport;
            instructionRect.anchorMax = appliedMarkerViewport;
            instructionRect.sizeDelta = new Vector2(320f, 90f);
            if (appliedMarkerViewport.y < 0.22f)
            {
                instructionRect.pivot = new Vector2(0.5f, 0f);
                instructionRect.anchoredPosition = new Vector2(0f, 80f);
                instructionText.alignment = TextAnchor.LowerCenter;
                appliedInstructionLayout = "marker_above";
            }
            else
            {
                instructionRect.pivot = new Vector2(0.5f, 1f);
                instructionRect.anchoredPosition = new Vector2(0f, -80f);
                instructionText.alignment = TextAnchor.UpperCenter;
                appliedInstructionLayout = "marker_below";
            }
            return;
        }

        instructionRect.anchorMin = new Vector2(0.08f, 0.06f);
        instructionRect.anchorMax = new Vector2(0.92f, 0.20f);
        instructionRect.pivot = new Vector2(0.5f, 0.5f);
        instructionRect.offsetMin = Vector2.zero;
        instructionRect.offsetMax = Vector2.zero;
        instructionText.alignment = TextAnchor.MiddleCenter;
        appliedInstructionLayout = "bottom_center";
    }

    private void UpdateInstructionVisibility()
    {
        if (instructionText == null || currentCue == null)
        {
            return;
        }
        if (string.IsNullOrEmpty(instructionText.text))
        {
            instructionText.enabled = false;
            return;
        }
        if (currentCue.phase == "startup_hold")
        {
            instructionText.enabled = true;
            return;
        }

        float visibleSeconds = EffectiveInstructionVisibleSeconds(currentCue);
        instructionText.enabled = Time.realtimeSinceStartup - phaseAppliedAt < visibleSeconds;
    }

    private static float EffectiveInstructionVisibleSeconds(ExperimentCue0811 cue)
    {
        return cue != null && cue.marker_visible
            ? Mathf.Min(InstructionVisibleSeconds, Mathf.Max(0f, cue.duration_seconds))
            : InstructionVisibleSeconds;
    }

    private void ActivateParticipantFacingUi()
    {
        if (UIManager.Instance == null)
        {
            throw new InvalidOperationException("UIManager is required for the 0811 participant task display");
        }
        UIManager.Instance.ShowOnlyUIPanel("GameUI");

        if (stageFlowManager == null || legacyStageUiCaptured)
        {
            HideLegacyEvaluationUi();
            return;
        }
        legacyStageUiCaptured = true;
        if (stageFlowManager.stageNameText != null)
        {
            legacyStageNameEnabled = stageFlowManager.stageNameText.enabled;
            legacyStageNameText = stageFlowManager.stageNameText.text;
            stageFlowManager.stageNameText.enabled = false;
        }
        if (stageFlowManager.timerText != null)
        {
            legacyTimerEnabled = stageFlowManager.timerText.enabled;
            legacyTimerText = stageFlowManager.timerText.text;
            stageFlowManager.timerText.enabled = false;
        }
        HideLegacyEvaluationUi();
    }

    private void HideLegacyEvaluationUi()
    {
        ZmqManager zmqManager = FindObjectOfType<ZmqManager>();
        if (zmqManager != null)
        {
            CaptureAndHideLegacyUiObject(
                zmqManager.metricsBar_e_c != null ? zmqManager.metricsBar_e_c.gameObject : null
            );
            CaptureAndHideLegacyUiObject(
                zmqManager.metricsBar_e_m != null ? zmqManager.metricsBar_e_m.gameObject : null
            );
            CaptureAndHideLegacyUiObject(
                zmqManager.mctsActionText != null ? zmqManager.mctsActionText.gameObject : null
            );
        }
    }

    private void CaptureAndHideLegacyUiObject(GameObject uiObject)
    {
        if (uiObject == null || legacyEvaluationUiObjects.Contains(uiObject))
        {
            return;
        }
        legacyEvaluationUiObjects.Add(uiObject);
        legacyEvaluationUiActiveStates.Add(uiObject.activeSelf);
        uiObject.SetActive(false);
    }

    private void RestoreLegacyStageUi()
    {
        if (legacyStageUiCaptured && stageFlowManager != null && stageFlowManager.stageNameText != null)
        {
            stageFlowManager.stageNameText.text = legacyStageNameText;
            stageFlowManager.stageNameText.enabled = legacyStageNameEnabled;
        }
        if (legacyStageUiCaptured && stageFlowManager != null && stageFlowManager.timerText != null)
        {
            stageFlowManager.timerText.text = legacyTimerText;
            stageFlowManager.timerText.enabled = legacyTimerEnabled;
        }
        legacyStageUiCaptured = false;

        for (int index = 0; index < legacyEvaluationUiObjects.Count; index++)
        {
            GameObject uiObject = legacyEvaluationUiObjects[index];
            if (uiObject != null)
            {
                uiObject.SetActive(legacyEvaluationUiActiveStates[index]);
            }
        }
        legacyEvaluationUiObjects.Clear();
        legacyEvaluationUiActiveStates.Clear();
    }

    private void HideEventMarker()
    {
        appliedMarkerDirection = "none";
        if (eventMarker != null)
        {
            eventMarker.SetActive(false);
        }
    }

    private void BuildEventMarker()
    {
        if (overlayCanvas == null)
        {
            throw new InvalidOperationException("The experiment overlay canvas must exist before its marker");
        }

        const int textureSize = 128;
        eventMarkerTexture = new Texture2D(textureSize, textureSize, TextureFormat.RGBA32, false);
        eventMarkerTexture.name = "V10ExperimentMarkerTexture0811";
        eventMarkerTexture.filterMode = FilterMode.Bilinear;
        eventMarkerTexture.wrapMode = TextureWrapMode.Clamp;
        Color32 orange = new Color32(255, 88, 20, 255);
        Color32 halo = new Color32(255, 88, 20, 110);
        Color32 clear = new Color32(0, 0, 0, 0);
        Color32[] pixels = new Color32[textureSize * textureSize];
        float center = (textureSize - 1) * 0.5f;
        for (int y = 0; y < textureSize; y++)
        {
            for (int x = 0; x < textureSize; x++)
            {
                float dx = (x - center) / center;
                float dy = (y - center) / center;
                float squareRadius = Mathf.Max(Mathf.Abs(dx), Mathf.Abs(dy));
                Color32 color = clear;
                if (squareRadius >= 0.60f && squareRadius <= 0.86f)
                {
                    color = orange;
                }
                else if (squareRadius > 0.86f && squareRadius <= 1.0f)
                {
                    color = halo;
                }
                pixels[y * textureSize + x] = color;
            }
        }
        eventMarkerTexture.SetPixels32(pixels);
        eventMarkerTexture.Apply(false, false);
        eventMarkerSprite = Sprite.Create(
            eventMarkerTexture,
            new Rect(0f, 0f, textureSize, textureSize),
            new Vector2(0.5f, 0.5f),
            100f
        );
        eventMarkerSprite.name = "V10ExperimentMarkerSprite0811";

        eventMarker = new GameObject("V10ExperimentEventMarker0811");
        eventMarker.transform.SetParent(overlayCanvas.transform, false);
        eventMarkerRect = eventMarker.AddComponent<RectTransform>();
        eventMarkerRect.anchorMin = new Vector2(0.5f, 0.5f);
        eventMarkerRect.anchorMax = new Vector2(0.5f, 0.5f);
        eventMarkerRect.pivot = new Vector2(0.5f, 0.5f);
        eventMarkerRect.sizeDelta = new Vector2(120f, 120f);
        Image markerImage = eventMarker.AddComponent<Image>();
        markerImage.sprite = eventMarkerSprite;
        markerImage.color = Color.white;
        markerImage.raycastTarget = false;
        eventMarker.SetActive(false);
    }

    private void BuildOverlay()
    {
        GameObject canvasObject = new GameObject("V10ExperimentOverlay0811");
        canvasObject.transform.SetParent(transform, false);
        overlayCanvas = canvasObject.AddComponent<Canvas>();
        overlayCanvas.renderMode = RenderMode.ScreenSpaceOverlay;
        overlayCanvas.sortingOrder = 32000;
        CanvasScaler scaler = canvasObject.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920f, 1080f);
        Font font = Font.CreateDynamicFontFromOSFont(
            new[] { "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Arial" }, 36
        );
        if (font == null)
        {
            font = Resources.GetBuiltinResource<Font>("Arial.ttf");
        }

        GameObject instructionObject = new GameObject("Instruction");
        instructionObject.transform.SetParent(canvasObject.transform, false);
        instructionRect = instructionObject.AddComponent<RectTransform>();
        instructionRect.anchorMin = new Vector2(0.12f, 0.08f);
        instructionRect.anchorMax = new Vector2(0.88f, 0.20f);
        instructionRect.offsetMin = Vector2.zero;
        instructionRect.offsetMax = Vector2.zero;
        instructionText = instructionObject.AddComponent<Text>();
        instructionText.font = font;
        instructionText.fontSize = 46;
        instructionText.fontStyle = FontStyle.Bold;
        instructionText.alignment = TextAnchor.MiddleCenter;
        instructionText.color = Color.white;
        instructionText.raycastTarget = false;
        Outline instructionOutline = instructionObject.AddComponent<Outline>();
        instructionOutline.effectColor = new Color(0f, 0f, 0f, 0.95f);
        instructionOutline.effectDistance = new Vector2(2.5f, -2.5f);
        instructionOutline.useGraphicAlpha = true;

        GameObject statusObject = new GameObject("Status");
        statusObject.transform.SetParent(canvasObject.transform, false);
        RectTransform statusRect = statusObject.AddComponent<RectTransform>();
        statusRect.anchorMin = new Vector2(0.02f, 0.86f);
        statusRect.anchorMax = new Vector2(0.42f, 0.98f);
        statusRect.offsetMin = Vector2.zero;
        statusRect.offsetMax = Vector2.zero;
        statusText = statusObject.AddComponent<Text>();
        statusText.font = font;
        statusText.fontSize = 28;
        statusText.alignment = TextAnchor.MiddleLeft;
        statusText.color = Color.white;
        statusText.raycastTarget = false;
    }

    private void PublishAck(
        ExperimentCue0811 cue,
        bool acknowledged,
        bool triggerOccurred,
        string triggerType,
        float triggerOffsetFromMinimumSeconds)
    {
        if (publisher == null)
        {
            return;
        }
        Vector3 markerPixelPosition = eventMarkerRect != null
            ? eventMarkerRect.position
            : Vector3.zero;
        bool reportedTriggerEligible = triggerOccurred
            ? visualTriggerEligibleAtOnset
            : cue.trigger_eligible;
        Dictionary<string, object> reportedTriggerEligibility = triggerOccurred
            ? visualTriggerEligibilityAtOnset
            : cue.trigger_eligibility;
        string message = JsonConvert.SerializeObject(new
        {
            topic = "V10ExperimentCueAck0811",
            protocol_id = ProtocolId,
            sequence = cue.sequence,
            acknowledged = acknowledged,
            phase = cue.phase,
            event_code = cue.event_code,
            event_position = cue.event_position,
            requested_marker_direction = cue.marker_direction,
            applied_marker_direction = appliedMarkerDirection,
            marker_visible = eventMarker != null && eventMarker.activeSelf,
            marker_world_x = appliedMarkerWorldPosition.x,
            marker_world_y = appliedMarkerWorldPosition.y,
            marker_pixel_x = markerPixelPosition.x,
            marker_pixel_y = markerPixelPosition.y,
            marker_viewport_x = appliedMarkerViewport.x,
            marker_viewport_y = appliedMarkerViewport.y,
            marker_size_pixels = 120,
            marker_color_rgba = "#FF5814FF",
            marker_shape = "square_outline",
            visual_trigger_mode = cue.visual_trigger_mode,
            visual_trigger_eligible = reportedTriggerEligible,
            visual_trigger_eligibility = reportedTriggerEligibility,
            visual_trigger_window_half_width_s = cue.visual_trigger_window_half_width_seconds,
            visual_trigger_force_at_deadline = cue.visual_trigger_force_at_deadline,
            visual_trigger_occurred = triggerOccurred,
            visual_trigger_type = triggerType,
            actual_speed_phase_from_minimum_s = triggerOffsetFromMinimumSeconds,
            actual_target_speed_increasing = taskController != null && taskController.TargetSpeedIncreasing,
            instruction_layout = appliedInstructionLayout,
            instruction_display_text = instructionText != null ? instructionText.text : string.Empty,
            instruction_currently_visible = instructionText != null && instructionText.enabled,
            instruction_visible_seconds = EffectiveInstructionVisibleSeconds(cue),
            instruction_font_size = instructionText != null ? instructionText.fontSize : 0,
            instruction_font_style = "bold",
            actual_target_frequency_hz = taskController != null ? taskController.FrequencyHz : 0f,
            motion_profile_id = V10ExperimentTask0811.MotionProfileId,
            actual_target_angular_speed_degrees_s = taskController != null
                ? taskController.CurrentAngularSpeedDegreesPerSecond
                : 0f,
            speed_modulation_period_s = V10ExperimentTask0811.SpeedModulationPeriodSeconds,
            speed_modulation_amplitude_ratio = V10ExperimentTask0811.SpeedModulationAmplitudeRatio,
            speed_modulation_startup_half_cycle_s = V10ExperimentTask0811.StartupHalfCycleSeconds,
            mechanical_demand_ramp_s = V10ExperimentTask0811.MechanicalDemandRampSeconds,
            mechanical_demand_envelope_active = taskController != null && taskController.MechanicalDemandActive,
            actual_target_phase_degrees = taskController != null
                ? Mathf.Repeat(
                    Mathf.Atan2(
                        taskController.CurrentTargetPosition.y,
                        taskController.CurrentTargetPosition.x
                    ) * Mathf.Rad2Deg,
                    360f
                )
                : 0f,
            start_quadrant = cue.start_quadrant,
            unity_realtime_seconds = Time.realtimeSinceStartup,
            unity_frame = Time.frameCount
        });
        publisher.TrySendFrame(message);
    }

    private void PublishOperatorStartAck()
    {
        if (publisher == null)
        {
            return;
        }
        string message = JsonConvert.SerializeObject(new
        {
            topic = "V10ExperimentCueAck0811",
            protocol_id = ProtocolId,
            sequence = OperatorStartAckSequence,
            phase = "operator_start",
            operator_start_accepted = true,
            unity_realtime_seconds = Time.realtimeSinceStartup,
            unity_frame = Time.frameCount
        });
        publisher.TrySendFrame(message);
    }

    private void OnDestroy()
    {
        RestoreLegacyStageUi();
        HideEventMarker();
        if (eventMarker != null)
        {
            Destroy(eventMarker);
        }
        if (eventMarkerSprite != null)
        {
            Destroy(eventMarkerSprite);
        }
        if (eventMarkerTexture != null)
        {
            Destroy(eventMarkerTexture);
        }
        if (taskController != null)
        {
            Destroy(taskController);
        }
        if (subscriber != null)
        {
            subscriber.Dispose();
            subscriber = null;
        }
        if (publisher != null)
        {
            publisher.Dispose();
            publisher = null;
        }
        if (netMqAcquired)
        {
            NetMqPlayModeLifecycle.Release();
            netMqAcquired = false;
        }
    }
}
