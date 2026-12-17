import pytest

from exhibit_guard.alarm import AlarmMachine, AlarmState


def test_single_intrusion_raises_exactly_one_alarm():
    m = AlarmMachine(dwell_ms=200.0, cooldown_s=2.0)
    assert m.update(False, 0.0).state == AlarmState.IDLE

    s1 = m.update(True, 1.0)
    assert s1.state == AlarmState.SUSPECT and not s1.triggered

    s2 = m.update(True, 1.15)
    assert s2.state == AlarmState.SUSPECT and not s2.triggered

    s3 = m.update(True, 1.21)
    assert s3.state == AlarmState.ALARM and s3.triggered
    assert s3.event_start_s == pytest.approx(1.0)

    s4 = m.update(True, 1.5)
    assert s4.state == AlarmState.ALARM and not s4.triggered

    s5 = m.update(False, 1.8)
    assert s5.state == AlarmState.COOLDOWN and s5.ended
    assert s5.event_end_s == pytest.approx(1.8)


def test_one_frame_flicker_does_not_trigger_alarm():
    m = AlarmMachine(dwell_ms=200.0, cooldown_s=2.0)
    assert m.update(True, 1.0).state == AlarmState.SUSPECT
    step = m.update(False, 1.05)
    assert step.state == AlarmState.IDLE and not step.triggered


def test_second_alarm_fires_only_after_cooldown():
    m = AlarmMachine(dwell_ms=100.0, cooldown_s=2.0)
    m.update(True, 0.0)
    assert m.update(True, 0.15).triggered
    assert m.update(False, 0.2).state == AlarmState.COOLDOWN

    # Still in cooldown at 1.5 s
    assert m.update(True, 1.5).state == AlarmState.COOLDOWN
    # Cooldown ends at 2.2 s -> transitions to SUSPECT
    assert m.update(True, 2.25).state == AlarmState.SUSPECT
    # Dwell completes -> second alarm triggers
    assert m.update(True, 2.40).triggered
