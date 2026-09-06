using System;
using System.Collections.Generic;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json;
using UnityEngine;
using UnityEngine.UI;

/// <summary>
/// Receives the Python experiment phase, applies a full-screen visual-feedback
/// blackout when requested, and acknowledges the exact Unity application time.
/// It bootstraps itself so the existing task scene does not need manual wiring.
/// </summary>
public sealed class ExperimentCueReceiver : MonoBehaviour
{
    [Serializable]
    private sealed class ExperimentCue
    {
        public int sequence;
        public int cycle_index;
        public string phase;
        public string condition;
        public string instruction;
        public bool visual_feedback_visible = true;
        public float instruction_seconds = 2f;
        public float duration_seconds;
        public float minimum_seconds;
        public bool operator_advance;
    }

    private SubscriberSocket subscriber;
    private PublisherSocket publisher;
    private Image blackout;
    private Text instructionText;
    private Text statusText;
    private float instructionHideAt;
    private float phaseAppliedAt;
    private int lastAppliedSequence = -1;
    private StageFlowManager stageFlowManager;
    private TargetControl targetControl;
    private ExperimentCue currentCue;
    private bool externalFlowStarted;
    private bool netMqAcquired;
    private bool originalRadiusChangeEnabled;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    private static void Bootstrap()
    {
        if (FindObjectOfType<ExperimentCueReceiver>() != null)
        {
            return;
        }
        GameObject host = new GameObject("ExperimentCueReceiver");
        DontDestroyOnLoad(host);
        host.AddComponent<ExperimentCueReceiver>();
    }

    private void Start()
    {
        // The Python controller and safety watchdog must keep receiving target
        // samples when the operator briefly focuses the terminal.
        Application.runInBackground = true;
        BuildOverlay();
        stageFlowManager = FindObjectOfType<StageFlowManager>();
        targetControl = FindObjectOfType<TargetControl>();
        NetMqPlayModeLifecycle.Acquire();
        netMqAcquired = true;

        subscriber = new SubscriberSocket();
        subscriber.Connect("tcp://127.0.0.1:6001");
        subscriber.Subscribe("experiment_cue");
        subscriber.Options.ReceiveHighWatermark = 20;
        subscriber.Options.Linger = TimeSpan.Zero;

        publisher = new PublisherSocket();
        publisher.Connect("tcp://127.0.0.1:6005");
        publisher.Options.Linger = TimeSpan.Zero;
        Debug.Log("[ExperimentCue] receiver ready");
    }

    private void Update()
    {
        if (subscriber != null)
        {
            List<string> frames = null;
            while (subscriber.TryReceiveMultipartStrings(ref frames))
            {
                if (frames == null || frames.Count < 2 || frames[0] != "experiment_cue")
                {
                    continue;
                }
                ApplyCue(JsonConvert.DeserializeObject<ExperimentCue>(frames[1]));
            }
        }

        if (instructionText != null && instructionText.enabled &&
            instructionHideAt > 0f && Time.realtimeSinceStartup >= instructionHideAt)
        {
            instructionText.enabled = false;
        }

        UpdateStatus();
    }

    private void ApplyCue(ExperimentCue cue)
    {
        if (cue == null)
        {
            return;
        }

        if (cue.sequence != lastAppliedSequence)
        {
            lastAppliedSequence = cue.sequence;
            currentCue = cue;
            phaseAppliedAt = Time.realtimeSinceStartup;
            if (cue.phase == "startup_calibration")
            {
                if (targetControl != null)
                {
                    targetControl.HoldAtInitialPositionForCalibration();
                }
            }
            else if (cue.phase == "finish")
            {
                if (stageFlowManager != null)
                {
                    stageFlowManager.FinishExternalExperimentFlow();
                }
                RestoreTargetSettings();
                externalFlowStarted = false;
            }
            else if (!externalFlowStarted)
            {
                if (stageFlowManager != null)
                {
                    stageFlowManager.StartExternalExperimentFlow();
                }
                if (targetControl != null)
                {
                    originalRadiusChangeEnabled = targetControl.enableRadiusChange;
                    targetControl.enableRadiusChange = false;
                    targetControl.ReleaseCalibrationHold();
                }
                externalFlowStarted = true;
            }
            blackout.enabled = !cue.visual_feedback_visible;
            instructionText.text = cue.instruction ?? string.Empty;
            instructionText.enabled = !string.IsNullOrEmpty(instructionText.text);
            instructionHideAt = Time.realtimeSinceStartup + Mathf.Max(0.25f, cue.instruction_seconds);
            Debug.Log($"[ExperimentCue] sequence={cue.sequence}, phase={cue.phase}, visual={cue.visual_feedback_visible}");
        }

        PublishAck(cue);
    }

    private void PublishAck(ExperimentCue cue)
    {
        if (publisher == null)
        {
            return;
        }
        string message = JsonConvert.SerializeObject(new
        {
            topic = "ExperimentCueAck",
            sequence = cue.sequence,
            cycle_index = cue.cycle_index,
            phase = cue.phase,
            condition = cue.condition,
            visual_feedback_visible = cue.visual_feedback_visible,
            unity_realtime_seconds = Time.realtimeSinceStartup,
            unity_frame = Time.frameCount
        });
        publisher.TrySendFrame(message);
    }

    private void UpdateStatus()
    {
        if (statusText == null || currentCue == null)
        {
            return;
        }

        float elapsed = Mathf.Max(0f, Time.realtimeSinceStartup - phaseAppliedAt);
        if (currentCue.phase == "familiarization")
        {
            if (!currentCue.operator_advance)
            {
                float familiarizationRemaining = Mathf.Max(0f, currentCue.duration_seconds - elapsed);
                statusText.text = $"熟悉阶段 | 睁眼跟踪\n剩余 {familiarizationRemaining:F1} 秒";
                return;
            }
            float untilReady = currentCue.minimum_seconds - elapsed;
            statusText.text = untilReady > 0f
                ? $"熟悉阶段 | 睁眼跟踪\n{untilReady:F0} 秒后可按空格"
                : "熟悉阶段 | 睁眼跟踪\n请在 Python 命令行按空格进入正式阶段";
            return;
        }

        string phaseName;
        switch (currentCue.phase)
        {
            case "startup_calibration": phaseName = "启动位置配准"; break;
            case "vision_on_baseline": phaseName = "睁眼基线"; break;
            case "vision_off": phaseName = "闭眼 / 视觉反馈关闭"; break;
            case "vision_on_sham": phaseName = "睁眼对照"; break;
            case "vision_on_recovery": phaseName = "重新睁眼恢复"; break;
            case "rest": phaseName = "周期间休息"; break;
            case "finish": phaseName = "实验结束"; break;
            default: phaseName = currentCue.phase ?? "等待阶段"; break;
        }
        float remaining = Mathf.Max(0f, currentCue.duration_seconds - elapsed);
        statusText.text = currentCue.phase == "finish"
            ? phaseName
            : $"{phaseName} | 周期 {currentCue.cycle_index + 1}\n剩余 {remaining:F1} 秒";
    }

    private void RestoreTargetSettings()
    {
        if (targetControl != null)
        {
            targetControl.enableRadiusChange = originalRadiusChangeEnabled;
        }
    }

    private void BuildOverlay()
    {
        GameObject canvasObject = new GameObject("ExperimentVisualFeedbackOverlay");
        canvasObject.transform.SetParent(transform, false);
        Canvas canvas = canvasObject.AddComponent<Canvas>();
        canvas.renderMode = RenderMode.ScreenSpaceOverlay;
        canvas.sortingOrder = 32000;
        CanvasScaler scaler = canvasObject.AddComponent<CanvasScaler>();
        scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
        scaler.referenceResolution = new Vector2(1920f, 1080f);
        Font uiFont = Font.CreateDynamicFontFromOSFont(
            new[] { "Microsoft YaHei UI", "Microsoft YaHei", "SimHei", "Arial" }, 42);
        if (uiFont == null)
        {
            uiFont = Resources.GetBuiltinResource<Font>("Arial.ttf");
        }

        GameObject blackoutObject = new GameObject("Blackout");
        blackoutObject.transform.SetParent(canvasObject.transform, false);
        RectTransform blackoutRect = blackoutObject.AddComponent<RectTransform>();
        blackoutRect.anchorMin = Vector2.zero;
        blackoutRect.anchorMax = Vector2.one;
        blackoutRect.offsetMin = Vector2.zero;
        blackoutRect.offsetMax = Vector2.zero;
        blackout = blackoutObject.AddComponent<Image>();
        blackout.color = Color.black;
        blackout.raycastTarget = false;
        blackout.enabled = false;

        GameObject textObject = new GameObject("Instruction");
        textObject.transform.SetParent(canvasObject.transform, false);
        RectTransform textRect = textObject.AddComponent<RectTransform>();
        textRect.anchorMin = new Vector2(0.1f, 0.35f);
        textRect.anchorMax = new Vector2(0.9f, 0.65f);
        textRect.offsetMin = Vector2.zero;
        textRect.offsetMax = Vector2.zero;
        instructionText = textObject.AddComponent<Text>();
        instructionText.font = uiFont;
        instructionText.fontSize = 42;
        instructionText.alignment = TextAnchor.MiddleCenter;
        instructionText.color = Color.white;
        instructionText.raycastTarget = false;
        instructionText.enabled = false;

        GameObject statusPanelObject = new GameObject("ExperimentStatusPanel");
        statusPanelObject.transform.SetParent(canvasObject.transform, false);
        RectTransform statusPanelRect = statusPanelObject.AddComponent<RectTransform>();
        statusPanelRect.anchorMin = new Vector2(0.02f, 0.86f);
        statusPanelRect.anchorMax = new Vector2(0.40f, 0.98f);
        statusPanelRect.offsetMin = Vector2.zero;
        statusPanelRect.offsetMax = Vector2.zero;
        Image statusPanel = statusPanelObject.AddComponent<Image>();
        statusPanel.color = new Color(0f, 0f, 0f, 0.72f);
        statusPanel.raycastTarget = false;

        GameObject statusTextObject = new GameObject("ExperimentStatusText");
        statusTextObject.transform.SetParent(statusPanelObject.transform, false);
        RectTransform statusRect = statusTextObject.AddComponent<RectTransform>();
        statusRect.anchorMin = new Vector2(0.04f, 0.08f);
        statusRect.anchorMax = new Vector2(0.96f, 0.92f);
        statusRect.offsetMin = Vector2.zero;
        statusRect.offsetMax = Vector2.zero;
        statusText = statusTextObject.AddComponent<Text>();
        statusText.font = uiFont;
        statusText.fontSize = 30;
        statusText.alignment = TextAnchor.MiddleLeft;
        statusText.color = Color.white;
        statusText.raycastTarget = false;
        statusText.text = "等待 Python 实验阶段";
    }

    private void OnDestroy()
    {
        RestoreTargetSettings();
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
