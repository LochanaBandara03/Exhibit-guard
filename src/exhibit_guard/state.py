"""Explicit fail-aware system state machine (REQ-RUN-01, §7)."""

from enum import StrEnum

from exhibit_guard.alarm import AlarmState


class SystemState(StrEnum):
    """Top-level system health and operating states (extensible to Phase 3's 11 states)."""

    STARTING = "STARTING"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    MONITORING = "MONITORING"
    DEGRADED = "DEGRADED"
    ALARM = "ALARM"
    FAULT = "FAULT"
    RECOVERY_CHECK = "RECOVERY_CHECK"


class SystemStateTracker:
    """Tracks system-level state transitions with a consecutive-frame recovery gate."""

    def __init__(self, recovery_frames: int = 5) -> None:
        if recovery_frames < 1:
            raise ValueError("recovery_frames must be >= 1")
        self.recovery_frames = int(recovery_frames)
        self.state = SystemState.STARTING
        self.reason: str | None = "initializing"
        self.healthy_streak = 0

    def reset(self, state: SystemState = SystemState.STARTING, reason: str | None = None) -> None:
        self.state = state
        self.reason = reason
        self.healthy_streak = 0

    def transition(self, new_state: SystemState, reason: str | None = None) -> bool:
        if new_state == self.state and reason == self.reason:
            return False
        changed = new_state != self.state
        self.state = new_state
        self.reason = reason
        if new_state != SystemState.RECOVERY_CHECK:
            self.healthy_streak = 0
        return changed

    def update(
        self,
        *,
        bg_ready: bool,
        alarm_state: AlarmState,
        view_blocked: bool,
        fault_active: bool = False,
        calibration_required: bool = False,
        reason: str | None = None,
    ) -> SystemState:
        if fault_active or alarm_state == AlarmState.FAULT:
            self.transition(SystemState.FAULT, reason or "fault active")
            return self.state

        if calibration_required:
            self.transition(SystemState.CALIBRATION_REQUIRED, reason or "calibration required")
            return self.state

        if not bg_ready:
            self.transition(SystemState.STARTING, reason or "learning background")
            return self.state

        if alarm_state == AlarmState.ALARM:
            self.transition(SystemState.ALARM, reason or "intrusion alarm active")
            return self.state

        if view_blocked:
            self.transition(SystemState.DEGRADED, reason or "view blocked or unobservable")
            return self.state

        if self.state in (SystemState.DEGRADED, SystemState.FAULT, SystemState.RECOVERY_CHECK):
            if self.state != SystemState.RECOVERY_CHECK:
                self.transition(SystemState.RECOVERY_CHECK, "verifying recovery")
                self.healthy_streak = 1
            else:
                self.healthy_streak += 1
            if self.healthy_streak >= self.recovery_frames:
                self.transition(SystemState.MONITORING, "recovered")
            return self.state

        self.transition(SystemState.MONITORING, reason)
        return self.state
