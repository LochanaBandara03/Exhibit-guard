import threading
import time

import pytest

from exhibit_guard.alarm import (
    AlarmController,
    AlarmMachine,
    AlarmOutput,
    AlarmState,
    AudibleOutput,
    OutputStatus,
    VisualAlertOutput,
)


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


def test_alarm_machine_fault_state_latches_until_cleared():
    m = AlarmMachine(dwell_ms=100.0, cooldown_s=2.0)
    m.set_fault()
    step = m.update(True, 1.0)
    assert step.state == AlarmState.FAULT
    assert not step.triggered
    m.clear_fault()
    assert m.state == AlarmState.IDLE


def test_audible_output_is_non_blocking_and_reports_errors(capsys):
    done = threading.Event()

    def slow_backend():
        time.sleep(0.15)
        done.set()

    out = AudibleOutput(backend=slow_backend)
    try:
        t0 = time.monotonic()
        status = out.trigger(event_id=1)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.05
        assert status.requested is True
        assert status.acknowledged is False
        assert done.wait(timeout=1.0)
        time.sleep(0.02)
        final = out.get_status()
        assert final.acknowledged is True
        assert final.error is None
    finally:
        out.close()

    def failing_backend():
        raise RuntimeError("speaker disconnected")

    failing = AudibleOutput(backend=failing_backend)
    try:
        failing.trigger(event_id=2)
        deadline = time.monotonic() + 1.0
        while failing.get_status().error is None and time.monotonic() < deadline:
            time.sleep(0.01)
        status = failing.get_status()
        assert status.requested is True
        assert status.acknowledged is False
        assert "speaker disconnected" in (status.error or "")
        assert "ALARM OUTPUT FAULT" in capsys.readouterr().err
    finally:
        failing.close()


def test_alarm_controller_tracks_command_and_feedback_separately():
    class FailingRelay(AlarmOutput):
        name = "relay"

        def trigger(self, event_id: int | None = None) -> OutputStatus:
            raise OSError("gpio busy")

    class AsyncRelay(AlarmOutput):
        name = "async_relay"

        def __init__(self):
            self._status = OutputStatus(name=self.name, requested=False, acknowledged=False)

        def trigger(self, event_id: int | None = None) -> OutputStatus:
            self._status = OutputStatus(name=self.name, requested=True, acknowledged=False)
            return self._status

        def get_status(self) -> OutputStatus:
            return self._status

    visual = VisualAlertOutput()
    async_relay = AsyncRelay()
    ctrl = AlarmController([visual, FailingRelay(), async_relay])
    statuses = ctrl.trigger(event_id=7)
    assert len(statuses) == 3
    assert ctrl.command_active is True
    assert ctrl.any_acknowledged is True
    assert ctrl.has_fault is True
    assert ctrl.last_statuses["relay"].requested is True
    assert ctrl.last_statuses["relay"].acknowledged is False
    assert "gpio busy" in (ctrl.last_statuses["relay"].error or "")
    async_relay._status = OutputStatus(name="async_relay", requested=True, acknowledged=True)
    assert ctrl.refresh_statuses()["async_relay"].acknowledged is True
    ctrl.clear()
    assert ctrl.command_active is False
    assert visual.active is False


def test_alarm_machine_rejects_non_finite_and_backwards_timestamps():
    m = AlarmMachine(dwell_ms=100.0, cooldown_s=1.0)
    with pytest.raises(ValueError, match="finite"):
        m.update(True, float("nan"))
    m.update(False, 2.0)
    with pytest.raises(ValueError, match="monotonic"):
        m.update(True, 1.5)
