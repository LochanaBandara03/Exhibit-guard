"""Full 11-state fail-aware system state machine and task heartbeat monitor (REQ-RUN-01..05, §7)."""

import time
from collections.abc import Callable
from enum import StrEnum

from exhibit_guard.alarm import AlarmState


class SystemState(StrEnum):
    """All 11 system operating and fault states defined in §7."""

    STARTING = "STARTING"
    CALIBRATION_REQUIRED = "CALIBRATION_REQUIRED"
    SCENE_SETUP = "SCENE_SETUP"
    EXHIBIT_SELECTION = "EXHIBIT_SELECTION"
    VOLUME_CONFIGURATION = "VOLUME_CONFIGURATION"
    RELOCALIZATION_REQUIRED = "RELOCALIZATION_REQUIRED"
    MONITORING = "MONITORING"
    DEGRADED = "DEGRADED"
    ALARM = "ALARM"
    FAULT = "FAULT"
    RECOVERY_CHECK = "RECOVERY_CHECK"


def validate_restart_readiness(
    *,
    calibration_valid: bool,
    pose_valid: bool,
    volume_valid: bool,
) -> tuple[SystemState, str | None]:
    """Mandatory post-restart validation before entering MONITORING (REQ-RUN-05)."""
    if not calibration_valid:
        return SystemState.CALIBRATION_REQUIRED, "calibration invalid or missing after restart"
    if not pose_valid:
        return SystemState.RELOCALIZATION_REQUIRED, "camera/exhibit pose unverified after restart"
    if not volume_valid:
        return SystemState.VOLUME_CONFIGURATION, "protected volume unverified after restart"
    return SystemState.MONITORING, "restart checks passed"


class HealthMonitor:
    """Tracks monotonic heartbeats for critical pipeline tasks (REQ-RUN-02)."""

    # Matches RealSenseSource timeout_ms=2000 default; tune in P3.5 runtime tests.
    def __init__(self, max_age_s: float = 2.0, clock: Callable[[], float] = time.monotonic) -> None:
        if max_age_s <= 0:
            raise ValueError("max_age_s must be > 0")
        self.max_age_s = float(max_age_s)
        self._clock = clock
        self._heartbeats: dict[str, float] = {}

    def register(self, task_name: str) -> None:
        self.beat(task_name)

    def beat(self, task_name: str) -> None:
        self._heartbeats[task_name] = self._clock()

    def stale_tasks(self) -> list[str]:
        now = self._clock()
        return [name for name, ts in self._heartbeats.items() if (now - ts) > self.max_age_s]

    def is_healthy(self) -> bool:
        return not self.stale_tasks()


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
        relocalization_required: bool = False,
        reason: str | None = None,
    ) -> SystemState:
        if fault_active or alarm_state == AlarmState.FAULT:
            self.transition(SystemState.FAULT, reason or "fault active")
            return self.state

        if calibration_required:
            self.transition(SystemState.CALIBRATION_REQUIRED, reason or "calibration required")
            return self.state

        if relocalization_required:
            self.transition(SystemState.RELOCALIZATION_REQUIRED, reason or "relocalization required")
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

        if self.state in (
            SystemState.DEGRADED,
            SystemState.FAULT,
            SystemState.RELOCALIZATION_REQUIRED,
            SystemState.RECOVERY_CHECK,
        ):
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


SystemStateManager = SystemStateTracker
