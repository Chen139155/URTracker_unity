using UnityEngine;
using TMPro;   // 需要导入TextMeshPro命名空间

public class TimerUI : MonoBehaviour
{
    public TextMeshProUGUI timerText;  // 拖入UI组件
    private float startTime;
    private bool isTiming = false;
    private bool isCountingDown = false;
    private float countdownEndTime;

    void Start()
    {
        isTiming = false;
        if (timerText != null)
            timerText.text = "00:00";
    }

    void Update()
    {
        if (timerText == null)
        {
            return;
        }

        if (isCountingDown)
        {
            float remaining = countdownEndTime - Time.realtimeSinceStartup;
            int displayedSeconds = Mathf.Max(1, Mathf.CeilToInt(remaining));
            timerText.text = displayedSeconds.ToString();
        }
        else if (isTiming)
        {
            float elapsed = Time.realtimeSinceStartup - startTime;

            // 转换成 分:秒 格式
            int minutes = Mathf.FloorToInt(elapsed / 60f);
            int seconds = Mathf.FloorToInt(elapsed % 60f);

            timerText.text = string.Format("{0:00}:{1:00}", minutes, seconds);
        }
    }

    public void StartTimer()
    {
        isCountingDown = false;
        startTime = Time.realtimeSinceStartup;
        isTiming = true;

        if (timerText != null)
            timerText.text = "00:00";
    }

    public void StartCountdown(float seconds)
    {
        isTiming = false;
        isCountingDown = true;
        countdownEndTime = Time.realtimeSinceStartup + Mathf.Max(0f, seconds);

        if (timerText != null)
        {
            int displayedSeconds = Mathf.Max(1, Mathf.CeilToInt(seconds));
            timerText.text = displayedSeconds.ToString();
        }
    }

    public void StopTimer()
    {
        isTiming = false;
        isCountingDown = false;
    }
}
