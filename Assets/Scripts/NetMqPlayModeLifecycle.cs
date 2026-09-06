using NetMQ;
using UnityEngine;

/// <summary>
/// Coordinates NetMQ's process-wide runtime across Unity components.
/// Each client owns and disposes its sockets; the final client performs one
/// non-blocking global cleanup so the next Play Mode run starts cleanly.
/// </summary>
public static class NetMqPlayModeLifecycle
{
    private static int activeClients;

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
    private static void ResetForPlayMode()
    {
        activeClients = 0;
    }

    public static void Acquire()
    {
        if (activeClients == 0)
        {
            AsyncIO.ForceDotNet.Force();
        }
        activeClients++;
    }

    public static void Release()
    {
        if (activeClients <= 0)
        {
            return;
        }

        activeClients--;
        if (activeClients == 0)
        {
            NetMQConfig.Cleanup(false);
        }
    }
}
