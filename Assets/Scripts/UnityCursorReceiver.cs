// UnityCursorReceiver.cs
using UnityEngine;
using UnityEngine.UI;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json;
using TMPro;

/// <summary>
/// 接收 Python 端 ZMQ PUB (port 6001) 发来的 cursor / metrics 消息。
/// - cursor: 更新光标 GameObject 位置
/// - metrics: 更新难度等级 & 状态标志显示
///
/// 使用方法（无需手动操作）：
/// 1. 把本脚本挂到任意 GameObject（通常是光标 Cube/Sphere）
/// 2. 运行即可 — UI 文字会自动创建在 Canvas 右上角
/// 3. （可选）也可在 Inspector 手动拖入已有的 TextMeshProUGUI 覆盖默认位置
/// </summary>
public class UnityCursorReceiver : MonoBehaviour
{
    public class CursorData
    {
        public float x;
        public float y;
    }

    [Header("UI 显示（留空则自动创建）")]
    public TextMeshProUGUI difficultyText;
    public TextMeshProUGUI stateFlagText;

    private SubscriberSocket _subSocket;
    private bool _isInitialized = false;
    private bool _autoCreatedUI = false; // 标记是否自动创建了 UI

    void Start()
    {
        // 如果 Inspector 没绑定，自动创建 UI 文字
        EnsureUITexts();

        try
        {
            AsyncIO.ForceDotNet.Force();
            _subSocket = new SubscriberSocket();
            _subSocket.Connect("tcp://127.0.0.1:6001");
            _subSocket.SubscribeToAnyTopic();
            _subSocket.Options.ReceiveHighWatermark = 1;
            _isInitialized = true;
        }
        catch (System.Exception e)
        {
            Debug.LogError($"Socket 初始化失败: {e.Message}");
        }
    }

    /// <summary>
    /// 如果 difficultyText / stateFlagText 没在 Inspector 绑定，自动在 Canvas 上创建
    /// </summary>
    void EnsureUITexts()
    {
        // 找一个现成的 Canvas 作为父对象
        Canvas canvas = FindObjectOfType<Canvas>();
        if (canvas == null)
        {
            Debug.LogWarning("[UnityCursorReceiver] 场景中没有 Canvas，无法自动创建 UI。请在 Inspector 手动绑定。");
            return;
        }

        if (difficultyText == null)
        {
            difficultyText = CreateTextAt(canvas, "DifficultyText",
                new Vector2(1, 1),  // 锚点：右上角
                new Vector2(-10, -10), // 偏移
                new Vector2(300, 40),
                "难度: --", 28, TextAlignmentOptions.TopRight);
            _autoCreatedUI = true;
        }

        if (stateFlagText == null)
        {
            stateFlagText = CreateTextAt(canvas, "StateFlagText",
                new Vector2(1, 1),   // 锚点：右上角
                new Vector2(-10, -55), // 排在难度下面
                new Vector2(300, 40),
                "状态: --", 22, TextAlignmentOptions.TopRight);
            _autoCreatedUI = true;
        }
    }

    TextMeshProUGUI CreateTextAt(Canvas canvas, string name,
        Vector2 anchorMinMax, Vector2 anchoredPosition, Vector2 sizeDelta,
        string defaultText, int fontSize, TextAlignmentOptions alignment)
    {
        GameObject go = new GameObject(name);
        go.transform.SetParent(canvas.transform, false);

        RectTransform rt = go.AddComponent<RectTransform>();
        rt.anchorMin = anchorMinMax;
        rt.anchorMax = anchorMinMax;
        rt.anchoredPosition = anchoredPosition;
        rt.sizeDelta = sizeDelta;

        TextMeshProUGUI tmp = go.AddComponent<TextMeshProUGUI>();
        tmp.text = defaultText;
        tmp.fontSize = fontSize;
        tmp.alignment = alignment;
        tmp.color = new Color(1f, 0.85f, 0.3f, 1f); // 金色，显眼

        return tmp;
    }

    void Update()
    {
        if (!_isInitialized) return;
        ProcessMessages();
    }

    void ProcessMessages()
    {
        string pendingTopic = null;

        while (_subSocket.TryReceiveFrameString(out string frame))
        {
            if (pendingTopic == null)
            {
                pendingTopic = frame;
            }
            else
            {
                HandleMessage(pendingTopic, frame);
                pendingTopic = null;
            }
        }
    }

    void HandleMessage(string topic, string body)
    {
        if (string.IsNullOrEmpty(body)) return;

        try
        {
            switch (topic)
            {
                case "cursor":
                    HandleCursor(body);
                    break;
                case "metrics":
                    HandleMetrics(body);
                    break;
            }
        }
        catch (System.Exception e)
        {
            Debug.LogError($"[{topic}] 处理错误: {e.Message}");
        }
    }

    void HandleCursor(string json)
    {
        var data = JsonConvert.DeserializeObject<CursorData>(json);
        if (data != null)
        {
            Vector3 pos = new Vector3(data.x, data.y, 0);
            transform.position = pos;
        }
    }

    void HandleMetrics(string json)
    {
        var obj = Newtonsoft.Json.Linq.JObject.Parse(json);

        string difficulty = obj.Value<string>("mcts_difficulty") ?? "";
        int? stateFlag = obj.Value<int?>("state_flag");

        if (difficultyText != null)
        {
            difficultyText.text = string.IsNullOrEmpty(difficulty)
                ? "难度: --"
                : $"难度: {difficulty}";
        }

        if (stateFlagText != null && stateFlag.HasValue)
        {
            string[] names = { "nAnM(全自主)", "nAaM(运动差·专注)",
                               "aAnM(运动好·分心)", "aAaM(全辅助)" };
            string label = stateFlag.Value >= 0 && stateFlag.Value < names.Length
                ? names[stateFlag.Value]
                : $"状态{stateFlag}";
            stateFlagText.text = $"状态: {label}";
        }
    }

    void OnDestroy()
    {
        _isInitialized = false;
        _subSocket?.Close();
        NetMQConfig.Cleanup();

        // 自动创建的 UI 随脚本销毁
        if (_autoCreatedUI)
        {
            if (difficultyText != null) Destroy(difficultyText.gameObject);
            if (stateFlagText != null) Destroy(stateFlagText.gameObject);
        }
    }

    void OnApplicationQuit()
    {
        _isInitialized = false;
        _subSocket?.Close();
        NetMQConfig.Cleanup();
        Debug.Log("UnityCursorReceiver 资源已清理");
    }
}