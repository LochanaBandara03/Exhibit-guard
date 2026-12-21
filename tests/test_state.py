import pytest

from exhibit_guard.alarm import AlarmState
from exhibit_guard.state import (
    HealthMonitor,
    SystemState,
    SystemStateTracker,
    validate_restart_readiness,
)


def test_state_tracker_recovery_gate_requires_consecutive_healthy_frames():
    t = SystemStateTracker(recovery_frames=3)
    assert t.state == SystemState.STARTING

    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.MONITORING
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=True) == SystemState.DEGRADED

    # First two healthy frames remain in RECOVERY_CHECK; third returns to MONITORING.
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.RECOVERY_CHECK
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.RECOVERY_CHECK
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.MONITORING


def test_state_tracker_interrupted_recovery_resets_to_degraded():
    t = SystemStateTracker(recovery_frames=3)
    t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=True)
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.RECOVERY_CHECK
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=True) == SystemState.DEGRADED
    assert t.healthy_streak == 0


def test_state_tracker_priority_fault_and_alarm_and_calibration():
    t = SystemStateTracker(recovery_frames=2)
    assert t.update(bg_ready=False, alarm_state=AlarmState.IDLE, view_blocked=False, calibration_required=True) == SystemState.CALIBRATION_REQUIRED
    assert t.update(bg_ready=True, alarm_state=AlarmState.ALARM, view_blocked=True) == SystemState.ALARM
    assert t.update(bg_ready=True, alarm_state=AlarmState.ALARM, view_blocked=True, fault_active=True) == SystemState.FAULT
    assert t.update(bg_ready=True, alarm_state=AlarmState.FAULT, view_blocked=False) == SystemState.FAULT


def test_state_tracker_rejects_invalid_recovery_frames():
    with pytest.raises(ValueError):
        SystemStateTracker(recovery_frames=0)


def test_all_11_system_states_defined_and_relocalization_gate():
    expected = {
        "STARTING",
        "CALIBRATION_REQUIRED",
        "SCENE_SETUP",
        "EXHIBIT_SELECTION",
        "VOLUME_CONFIGURATION",
        "RELOCALIZATION_REQUIRED",
        "MONITORING",
        "DEGRADED",
        "ALARM",
        "FAULT",
        "RECOVERY_CHECK",
    }
    assert {s.value for s in SystemState} == expected

    t = SystemStateTracker(recovery_frames=2)
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.MONITORING
    assert (
        t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False, relocalization_required=True)
        == SystemState.RELOCALIZATION_REQUIRED
    )
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.RECOVERY_CHECK
    assert t.update(bg_ready=True, alarm_state=AlarmState.IDLE, view_blocked=False) == SystemState.MONITORING


def test_health_monitor_detects_stale_task_heartbeat():
    now = [0.0]
    hm = HealthMonitor(max_age_s=1.0, clock=lambda: now[0])
    hm.register("capture")
    hm.register("detector")
    now[0] = 0.5
    hm.beat("capture")
    assert hm.is_healthy()

    now[0] = 1.2
    assert hm.stale_tasks() == ["detector"]
    assert not hm.is_healthy()


def test_validate_restart_readiness_order():
    assert validate_restart_readiness(calibration_valid=False, pose_valid=True, volume_valid=True)[0] == SystemState.CALIBRATION_REQUIRED
    assert validate_restart_readiness(calibration_valid=True, pose_valid=False, volume_valid=True)[0] == SystemState.RELOCALIZATION_REQUIRED
    assert validate_restart_readiness(calibration_valid=True, pose_valid=True, volume_valid=False)[0] == SystemState.VOLUME_CONFIGURATION
    assert validate_restart_readiness(calibration_valid=True, pose_valid=True, volume_valid=True)[0] == SystemState.MONITORING
