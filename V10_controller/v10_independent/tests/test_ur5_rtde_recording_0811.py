from __future__ import annotations

import sys
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = PROJECT_ROOT.parent
UR_ADMITTANCE_ROOT = (
    WORKSPACE_ROOT
    / "URTracker_unity"
    / "Unity_py_comunicate"
    / "UR5_admittance"
)
if str(UR_ADMITTANCE_ROOT) not in sys.path:
    sys.path.insert(0, str(UR_ADMITTANCE_ROOT))

import URBasic  # noqa: E402
from RL_admittance_test_0811 import (  # noqa: E402
    AdmittanceForceMode,
    RTDE_PAPER_RECORDING_CONFIG_0811,
    RTDE_REQUIRED_RECORDING_FIELDS_0811,
    rtde_snapshot_to_record_fields_0811,
    validate_rtde_recording_snapshot_0811,
)


class _StoppedThread:
    def is_alive(self) -> bool:
        return False


class _ShutdownRobotModel:
    forceRemoteActiveFlag = False
    rtcProgramRunning = False


class _ShutdownConnector:
    RobotModel = _ShutdownRobotModel()


class _ShutdownUR:
    def __init__(self, calls: list[str], *, fail_end: bool = False) -> None:
        self.calls = calls
        self.fail_end = fail_end
        self.robotConnector = _ShutdownConnector()

    def end_force_mode(self, wait: bool = False) -> None:
        self.calls.append(f"end_force_mode:{wait}")
        if self.fail_end:
            raise RuntimeError("end failed")

    def close(self) -> None:
        self.calls.append("ur_close")

    def reset_error(self) -> None:
        raise AssertionError("shutdown must not reset robot errors")

    def set_force_remote(self, **kwargs) -> None:
        raise AssertionError("shutdown must not send another force-mode frame")


class _ShutdownSensor:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def close(self) -> None:
        self.calls.append("sensor_close")


class _ResetUR:
    def __init__(self, poses: list[np.ndarray]) -> None:
        self.poses = [np.asarray(pose, dtype=float) for pose in poses]
        self.calls: list[tuple] = []

    def get_actual_tcp_pose(self):
        return self.poses.pop(0)

    def movel(self, **kwargs):
        self.calls.append(("movel", kwargs))


def _shutdown_controller(calls: list[str], *, fail_end: bool = False):
    controller = AdmittanceForceMode.__new__(AdmittanceForceMode)
    controller.running = True
    controller.thread = _StoppedThread()
    controller._force_mode_end_lock = __import__("threading").Lock()
    controller._force_mode_ended = False
    controller._shutdown_error = None
    controller._resources_closed = False
    controller.UR = _ShutdownUR(calls, fail_end=fail_end)
    return controller


def test_admittance_shutdown_ends_force_mode_before_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    controller = _shutdown_controller(calls)
    import RL_admittance_test_0811 as inner_module

    monkeypatch.setattr(inner_module, "hex", _ShutdownSensor(calls))
    assert controller.stop() is True
    assert calls == ["end_force_mode:True", "ur_close", "sensor_close"]
    assert controller._resources_closed is True


def test_admittance_shutdown_refuses_disconnect_when_force_mode_end_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    controller = _shutdown_controller(calls, fail_end=True)
    import RL_admittance_test_0811 as inner_module

    monkeypatch.setattr(inner_module, "hex", _ShutdownSensor(calls))
    with pytest.raises(RuntimeError, match="end failed"):
        controller.stop()
    assert calls == ["end_force_mode:True"]
    assert controller._resources_closed is False


def test_automatic_start_pose_reset_uses_low_speed_movel_and_verifies_pose() -> None:
    target = np.asarray([0.5, -0.06, 0.16, 0.13, 3.12, 0.02])
    before = target + np.asarray([0.05, 0.0, 0.0, 0.0, 0.0, 0.0])
    after = target + np.asarray([0.0002, 0.0, 0.0, 0.001, 0.0, 0.0])
    controller = AdmittanceForceMode.__new__(AdmittanceForceMode)
    controller.desired_pose = target.copy()
    controller.UR = _ResetUR([before, after])

    result = controller._reset_to_task_start_pose()

    assert result["verified"] is True
    assert result["target_pose_m_rad"] == target.tolist()
    name, kwargs = controller.UR.calls[0]
    assert name == "movel"
    assert kwargs == {
        "pose": target.tolist(),
        "a": 0.1,
        "v": 0.05,
        "wait": True,
    }


def test_automatic_start_pose_reset_rejects_failed_verification() -> None:
    target = np.asarray([0.5, -0.06, 0.16, 0.13, 3.12, 0.02])
    controller = AdmittanceForceMode.__new__(AdmittanceForceMode)
    controller.desired_pose = target.copy()
    controller.UR = _ResetUR([target.copy(), target + [0.002, 0, 0, 0, 0, 0]])

    with pytest.raises(RuntimeError, match="translation error"):
        controller._reset_to_task_start_pose()


class _FakeRobotModel:
    def __init__(self) -> None:
        self.dataDir = {
            "timestamp": None,
            **{
                name: None
                for name in RTDE_REQUIRED_RECORDING_FIELDS_0811
                if name != "timestamp"
            },
        }


class _ChunkedSocket:
    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = list(chunks)

    def recv(self, _size: int) -> bytes:
        return self.chunks.pop(0)


def _rtde_packet(command: int, payload: bytes) -> bytes:
    return struct.pack(">HB", 3 + len(payload), command) + payload


def _rtde_receiver_without_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> URBasic.rtde.RTDE:
    monkeypatch.setattr(URBasic.rtde.RTDE, "start", lambda self: None)
    return URBasic.rtde.RTDE(
        _FakeRobotModel(),
        conf_filename=RTDE_PAPER_RECORDING_CONFIG_0811,
    )


def test_rtde_preserves_a_packet_split_across_socket_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receiver = _rtde_receiver_without_thread(monkeypatch)
    payload = bytes(index % 251 for index in range(700))
    packet = _rtde_packet(URBasic.rtde.Command.RTDE_TEXT_MESSAGE, payload)
    socket = _ChunkedSocket([packet[:581], packet[581:]])
    receiver._RTDE__sock = socket
    decoded: list[tuple[int, bytes]] = []
    receiver._RTDE__decodePayload = lambda command, data: decoded.append(
        (command, data)
    )
    monkeypatch.setattr(
        URBasic.rtde.select,
        "select",
        lambda *_args, **_kwargs: ([socket], [], []),
    )

    receiver._RTDE__receive()
    assert decoded == []
    assert receiver._RTDE__receive_buffer == packet[:581]

    receiver._RTDE__receive()
    assert decoded == [(URBasic.rtde.Command.RTDE_TEXT_MESSAGE, payload)]
    assert receiver._RTDE__receive_buffer == b""


def test_rtde_decodes_multiple_packets_from_one_socket_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    receiver = _rtde_receiver_without_thread(monkeypatch)
    packets = [
        _rtde_packet(URBasic.rtde.Command.RTDE_TEXT_MESSAGE, b"first"),
        _rtde_packet(URBasic.rtde.Command.RTDE_TEXT_MESSAGE, b"second"),
    ]
    socket = _ChunkedSocket([b"".join(packets)])
    receiver._RTDE__sock = socket
    decoded: list[tuple[int, bytes]] = []
    receiver._RTDE__decodePayload = lambda command, data: decoded.append(
        (command, data)
    )
    monkeypatch.setattr(
        URBasic.rtde.select,
        "select",
        lambda *_args, **_kwargs: ([socket], [], []),
    )

    receiver._RTDE__receive()

    assert decoded == [
        (URBasic.rtde.Command.RTDE_TEXT_MESSAGE, b"first"),
        (URBasic.rtde.Command.RTDE_TEXT_MESSAGE, b"second"),
    ]
    assert receiver._RTDE__receive_buffer == b""


def _complete_package(timestamp: float = 1.0) -> dict[str, object]:
    package: dict[str, object] = {"timestamp": timestamp}
    for index, name in enumerate(RTDE_REQUIRED_RECORDING_FIELDS_0811):
        if name != "timestamp":
            package[name] = np.arange(6, dtype=float) + index
    return package


def test_rtde_honours_supplied_recipe_and_snapshots_one_packet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(URBasic.rtde.RTDE, "start", lambda self: None)
    model = _FakeRobotModel()
    rtde = URBasic.rtde.RTDE(model, conf_filename=RTDE_PAPER_RECORDING_CONFIG_0811)

    assert Path(rtde.getConfigurationFilename()).resolve() == Path(
        RTDE_PAPER_RECORDING_CONFIG_0811
    ).resolve()
    rtde._RTDE__verifyControllerVersion((5, 23, 0, 12345))
    package = _complete_package()
    rtde._RTDE__updateModel(package)
    snapshot = rtde.getDataSnapshot(RTDE_REQUIRED_RECORDING_FIELDS_0811)

    assert snapshot["timestamp"] == 1.0
    assert snapshot["_rtde_package_counter"] == 1
    assert snapshot["_rtde_controller_version"] == (5, 23, 0, 12345)
    validate_rtde_recording_snapshot_0811(snapshot)
    package["actual_q"][0] = 999.0
    assert snapshot["actual_q"][0] != 999.0


def test_0811_recipe_contains_required_standard_fields_but_not_version_gated_torque() -> None:
    root = ET.parse(RTDE_PAPER_RECORDING_CONFIG_0811).getroot()
    receive_names = {
        item.attrib["name"] for item in root.find("receive")
    }
    assert set(RTDE_REQUIRED_RECORDING_FIELDS_0811) - {"timestamp"} <= receive_names
    assert "actual_current_as_torque" not in receive_names
    assert root.find("send") is not None
    scalar_width = 1  # RTDE adds timestamp to the configured receive recipe.
    for item in root.find("receive"):
        field_type = item.attrib["type"]
        scalar_width += int(field_type[6:-1]) if field_type.startswith("VECTOR") else 1
    assert scalar_width == 92
    assert scalar_width <= 96


def test_missing_current_or_moment_is_rejected_instead_of_zero_filled() -> None:
    snapshot = _complete_package()
    snapshot["actual_current"] = None
    with pytest.raises(RuntimeError, match="actual_current"):
        validate_rtde_recording_snapshot_0811(snapshot)


def test_flattened_joint_record_keeps_current_target_moment_and_actual_torque_distinct() -> None:
    snapshot = _complete_package()
    snapshot.update(
        {
            "_rtde_package_counter": 7,
            "_rtde_controller_version": (3, 15, 8, 1),
            "_rtde_protocol_version": 1,
            "_rtde_configuration_filename": RTDE_PAPER_RECORDING_CONFIG_0811,
            "actual_current_as_torque": None,
        }
    )
    fields = rtde_snapshot_to_record_fields_0811(snapshot, valid=True)

    assert fields["rtde_sample_valid"] is True
    assert fields["joint_base_actual_current_a"] is not None
    assert fields["joint_base_target_moment_nm"] is not None
    assert fields["joint_base_actual_current_as_torque_nm"] is None
    assert fields["actual_joint_torque_status"] == "not_available_not_fabricated"
