using UnityEngine;

/// <summary>
/// Target-motion controller for the V10 phase-balanced 180 s M/G/S protocol.
/// It is activated only by ExperimentCueReceiver0811 and leaves the legacy
/// TargetControl component available for historical experiments.
/// </summary>
public sealed class V10ExperimentTask0811 : MonoBehaviour
{
    public const string MotionProfileId = "legacy_cosine_mean_aligned_phase_balanced";
    public const float SpeedModulationPeriodSeconds = 3.5f;
    public const float SpeedModulationAmplitudeRatio = 22f / 30f;
    public const float StartupHalfCycleSeconds = 2f;
    public const float MechanicalDemandRampSeconds = 1f;

    private TargetControl legacyTargetControl;
    private GameObject secondaryObject;
    private bool legacyWasEnabled;
    private bool legacyRadiusChangeEnabled;
    private bool secondaryWasActive;
    private float radiusUnits = 4f;
    private float angleDegrees;
    private float frequencyHz = 0.10f;
    private float trialElapsedSeconds;
    private float phaseElapsedSeconds;
    private float phaseDurationSeconds;
    private float currentAngularSpeedDegreesPerSecond;
    private bool mechanicalDemandActive;
    private bool moving;
    private bool initialized;

    public float RadiusUnits { get { return radiusUnits; } }
    public float FrequencyHz { get { return frequencyHz; } }
    public float CurrentAngularSpeedDegreesPerSecond { get { return currentAngularSpeedDegreesPerSecond; } }
    public float SpeedPhaseFromMinimumSeconds { get { return ComputeSpeedPhaseFromMinimumSeconds(); } }
    public bool TargetSpeedIncreasing
    {
        get
        {
            float offset = ComputeSpeedPhaseFromMinimumSeconds();
            return offset >= 0f && offset < SpeedModulationPeriodSeconds * 0.5f;
        }
    }
    public bool MechanicalDemandActive { get { return mechanicalDemandActive; } }
    public Vector3 CurrentTargetPosition { get { return transform.position; } }

    public void InitializeFromLegacy(TargetControl legacy)
    {
        if (initialized)
        {
            return;
        }
        if (legacy == null)
        {
            throw new System.InvalidOperationException("TargetControl is required for the 0811 experiment task");
        }

        legacyTargetControl = legacy;
        legacyWasEnabled = legacy.enabled;
        legacyRadiusChangeEnabled = legacy.enableRadiusChange;
        secondaryObject = legacy.secondaryObject;
        secondaryWasActive = secondaryObject != null && secondaryObject.activeSelf;
        radiusUnits = legacy.radius;
        legacy.enableRadiusChange = false;
        legacy.enabled = false;
        initialized = true;
        SetSecondaryCenteredAndVisible();
    }

    public void HoldAtStartQuadrant(int startQuadrant)
    {
        EnsureInitialized();
        angleDegrees = NormalizeQuadrant(startQuadrant) * 90f;
        trialElapsedSeconds = 0f;
        phaseElapsedSeconds = 0f;
        phaseDurationSeconds = 0f;
        currentAngularSpeedDegreesPerSecond = 0f;
        mechanicalDemandActive = false;
        moving = false;
        ApplyPosition();
    }

    public void StartTrial(int startQuadrant, float requestedFrequencyHz, float durationSeconds)
    {
        EnsureInitialized();
        angleDegrees = NormalizeQuadrant(startQuadrant) * 90f;
        trialElapsedSeconds = 0f;
        ApplyMotionPhase(requestedFrequencyHz, durationSeconds, false);
        moving = true;
        ApplyPosition();
    }

    public void SetFrequency(float requestedFrequencyHz)
    {
        ApplyMotionPhase(requestedFrequencyHz, 0f, false);
    }

    public void ApplyMotionPhase(
        float requestedFrequencyHz,
        float durationSeconds,
        bool isMechanicalDemand)
    {
        if (float.IsNaN(requestedFrequencyHz) || float.IsInfinity(requestedFrequencyHz) || requestedFrequencyHz <= 0f)
        {
            throw new System.ArgumentOutOfRangeException("requestedFrequencyHz");
        }
        if (float.IsNaN(durationSeconds) || float.IsInfinity(durationSeconds) || durationSeconds < 0f)
        {
            throw new System.ArgumentOutOfRangeException("durationSeconds");
        }
        frequencyHz = requestedFrequencyHz;
        phaseElapsedSeconds = 0f;
        phaseDurationSeconds = durationSeconds;
        mechanicalDemandActive = isMechanicalDemand;
        currentAngularSpeedDegreesPerSecond = ComputeAngularSpeedDegreesPerSecond();
    }

    public void FinishTrial()
    {
        moving = false;
        currentAngularSpeedDegreesPerSecond = 0f;
        mechanicalDemandActive = false;
        SetSecondaryCenteredAndVisible();
    }

    private void Update()
    {
        if (!initialized || !moving)
        {
            return;
        }
        trialElapsedSeconds += Time.deltaTime;
        phaseElapsedSeconds += Time.deltaTime;
        currentAngularSpeedDegreesPerSecond = ComputeAngularSpeedDegreesPerSecond();
        angleDegrees -= currentAngularSpeedDegreesPerSecond * Time.deltaTime;
        angleDegrees = Mathf.Repeat(angleDegrees, 360f);
        ApplyPosition();
    }

    private float ComputeAngularSpeedDegreesPerSecond()
    {
        float normalMeanSpeed = 360f * 0.10f;
        float modulationAmplitude = normalMeanSpeed * SpeedModulationAmplitudeRatio;
        float modulationPhase = trialElapsedSeconds < StartupHalfCycleSeconds
            ? Mathf.PI + Mathf.PI * trialElapsedSeconds / StartupHalfCycleSeconds
            : 2f * Mathf.PI * (trialElapsedSeconds - StartupHalfCycleSeconds) / SpeedModulationPeriodSeconds;
        float speed = normalMeanSpeed + modulationAmplitude * Mathf.Cos(modulationPhase);

        if (mechanicalDemandActive && phaseDurationSeconds > 0f)
        {
            float averageDemandIncrease = 360f * Mathf.Max(0f, frequencyHz - 0.10f);
            float ramp = Mathf.Min(MechanicalDemandRampSeconds, phaseDurationSeconds * 0.5f);
            float areaSeconds = phaseDurationSeconds - ramp;
            float peakIncrease = areaSeconds > 0f
                ? averageDemandIncrease * phaseDurationSeconds / areaSeconds
                : 0f;
            speed += peakIncrease * MechanicalDemandEnvelope(phaseElapsedSeconds, phaseDurationSeconds, ramp);
        }

        return Mathf.Max(0f, speed);
    }

    private float ComputeSpeedPhaseFromMinimumSeconds()
    {
        if (trialElapsedSeconds < StartupHalfCycleSeconds)
        {
            return trialElapsedSeconds - StartupHalfCycleSeconds;
        }
        float repeatingPhase = Mathf.Repeat(
            trialElapsedSeconds - StartupHalfCycleSeconds,
            SpeedModulationPeriodSeconds
        );
        return repeatingPhase - SpeedModulationPeriodSeconds * 0.5f;
    }

    private static float MechanicalDemandEnvelope(float elapsed, float duration, float ramp)
    {
        if (elapsed <= 0f || elapsed >= duration || ramp <= 0f)
        {
            return 0f;
        }
        if (elapsed < ramp)
        {
            return 0.5f - 0.5f * Mathf.Cos(Mathf.PI * elapsed / ramp);
        }
        if (elapsed > duration - ramp)
        {
            float remaining = duration - elapsed;
            return 0.5f - 0.5f * Mathf.Cos(Mathf.PI * remaining / ramp);
        }
        return 1f;
    }

    private void ApplyPosition()
    {
        float radians = angleDegrees * Mathf.Deg2Rad;
        transform.position = new Vector3(
            Mathf.Cos(radians) * radiusUnits,
            Mathf.Sin(radians) * radiusUnits,
            transform.position.z
        );
        SetSecondaryCenteredAndVisible();
    }

    private void SetSecondaryCenteredAndVisible()
    {
        if (secondaryObject == null)
        {
            return;
        }
        secondaryObject.transform.position = new Vector3(
            transform.position.x,
            transform.position.y,
            secondaryObject.transform.position.z
        );
        secondaryObject.SetActive(true);
    }

    private static int NormalizeQuadrant(int value)
    {
        return ((value % 4) + 4) % 4;
    }

    private void EnsureInitialized()
    {
        if (!initialized)
        {
            throw new System.InvalidOperationException("V10ExperimentTask0811 has not been initialized");
        }
    }

    private void OnDestroy()
    {
        if (legacyTargetControl != null)
        {
            legacyTargetControl.enableRadiusChange = legacyRadiusChangeEnabled;
            legacyTargetControl.enabled = legacyWasEnabled;
        }
        if (secondaryObject != null)
        {
            secondaryObject.SetActive(secondaryWasActive);
        }
    }
}
