import pytest

from exhibit_guard.alarm import AlarmState
from exhibit_guard.state import SystemState, SystemStateTracker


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
