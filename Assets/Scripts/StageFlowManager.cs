using UnityEngine;
using System.Collections;
using System.Collections.Generic;
using System;
using UnityEngine.UI; // UI 组件
using TMPro;

[System.Serializable]
public class StageInfo
{
    public string stageName;   // 阶段名称
    public float duration;     // 阶段持续时间（秒）
}

public class StageFlowManager : MonoBehaviour
{
    [Header("Stage Flow 配置")]
    public List<StageInfo> stages = new List<StageInfo>();

    [Header("ZMQ 发布管理")]
    public ZmqManager zmqManager; // 在 Inspector 中拖入 ZmqManager

    [Header("UI 显示")]
    public TextMeshProUGUI stageNameText;   // 显示当前 Stage 名称
    public TextMeshProUGUI timerText;       // 显示当前 Stage 的计时（剩余时间或已用时间）

    private Coroutine _stageCoroutine;
    private Coroutine _timerCoroutine; // 专门跑计时的协程
    private int _currentStageIndex = -1;
    private bool _externalProtocolActive = false;

    // 阶段切换事件，订阅的模块可根据 stageName 修改状态
    public event Action<string> OnStageChanged;

    void Update()
    {
        // 按下 PageDown 键跳过当前阶段
        if (Input.GetKeyDown(KeyCode.PageDown))
        {
            SkipToNextStage();
        }
    }

    /// <summary>
    /// 开始阶段流
    /// </summary>
    public void StartStageFlow()
    {
        if (_externalProtocolActive)
        {
            Debug.LogWarning("[StageFlow] 外部实验流程正在控制阶段，忽略内部阶段启动请求");
            return;
        }

        // 立即通知 Python 端 Unity 已启动（不等 IDLE 结束）
        if (zmqManager != null)
        {
            zmqManager.PublishTaskStage("nAnM");
            Debug.Log("[StageFlow] Immediate nAnM signal sent to Python for sync calibration");
        }

        if (_stageCoroutine != null)
        {
            StopCoroutine(_stageCoroutine);
        }
        _stageCoroutine = StartCoroutine(RunStageFlow());
    }

    /// <summary>
    /// 由外部 Python 实验协议接管阶段计时。目标保持标准 nAnM 轨迹，
    /// 不再自动进入旧的四种 60 秒任务条件。
    /// </summary>
    public void StartExternalExperimentFlow()
    {
        _externalProtocolActive = true;
        if (_stageCoroutine != null)
        {
            StopCoroutine(_stageCoroutine);
            _stageCoroutine = null;
        }
        if (_timerCoroutine != null)
        {
            StopCoroutine(_timerCoroutine);
            _timerCoroutine = null;
        }
        _currentStageIndex = -1;
        SwitchStage("nAnM", 0f);
        Debug.Log("[StageFlow] 已切换为外部固定阻抗实验流程");
    }

    /// <summary>
    /// 结束外部实验流程并通知目标控制器停止运动。
    /// </summary>
    public void FinishExternalExperimentFlow()
    {
        if (!_externalProtocolActive)
        {
            return;
        }
        SwitchStage("FINISH", 0f);
        _externalProtocolActive = false;
        Debug.Log("[StageFlow] 外部固定阻抗实验流程结束");
    }

    private IEnumerator RunStageFlow()
    {
        for (int i = 0; i < stages.Count; i++)
        {
            _currentStageIndex = i;
            StageInfo stage = stages[i];

            SwitchStage(stage.stageName, stage.duration);

            if (stage.duration > 0)
            {
                yield return new WaitForSeconds(stage.duration);
            }
        }

        Debug.Log("StageFlow 全部完成");
    }

    private void SwitchStage(string stageName, float duration)
    {
        Debug.Log($"切换到阶段: {stageName}");

        // 更新 UI
        if (stageNameText != null)
        {
            stageNameText.text = $"Stage: {stageName}";
        }

        if (timerText != null)
        {
            timerText.text = $"Time: {duration:F2}s";
        }

        // 启动计时协程
        if (_timerCoroutine != null)
        {
            StopCoroutine(_timerCoroutine);
        }
        if (duration > 0 && timerText != null)
        {
            _timerCoroutine = StartCoroutine(UpdateStageTimer(duration));
        }

        // 发布到 ZMQ
        if (zmqManager != null)
        {
            zmqManager.PublishTaskStage(stageName);
        }

        // 触发事件，通知其他模块
        OnStageChanged?.Invoke(stageName);
    }

    private IEnumerator UpdateStageTimer(float duration)
    {
        float timeLeft = duration;
        while (timeLeft > 0f)
        {
            if (timerText != null)
            {
                timerText.text = $"Time: {timeLeft:F2}s";
            }
            yield return null; // 每帧更新
            timeLeft -= Time.deltaTime;
        }
        if (timerText != null)
        {
            timerText.text = "Time: 0.00s";
        }
    }

    /// <summary>
    /// 跳到下一个阶段（可手动控制）
    /// </summary>
    public void SkipToNextStage()
    {
        if (_externalProtocolActive)
        {
            Debug.LogWarning("[StageFlow] 外部实验流程运行期间不能用 PageDown 切换内部阶段");
            return;
        }

        if (_stageCoroutine != null)
        {
            StopCoroutine(_stageCoroutine);

            if (_currentStageIndex + 1 < stages.Count)
            {
                _stageCoroutine = StartCoroutine(RunStageFlowFrom(_currentStageIndex + 1));
            }
        }
    }

    private IEnumerator RunStageFlowFrom(int startIndex)
    {
        for (int i = startIndex; i < stages.Count; i++)
        {
            _currentStageIndex = i;
            StageInfo stage = stages[i];

            SwitchStage(stage.stageName, stage.duration);

            if (stage.duration > 0)
            {
                yield return new WaitForSeconds(stage.duration);
            }
        }

        Debug.Log("StageFlow 全部完成");
    }
}
