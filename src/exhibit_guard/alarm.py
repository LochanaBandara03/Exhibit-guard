"""Dwell timer and the alarm state machine."""

from dataclasses import dataclass
from enum import Enum


class AlarmState(str, Enum):
    IDLE = "IDLE"
    SUSPECT = "SUSPECT"
    ALARM = "ALARM"
    COOLDOWN = "COOLDOWN"


class AlarmReason(str, Enum):
    NONE = "none"
    INTRUSION = "intrusion"
    OUT_OF_ZONE = "out_of_zone"
    ARTIFACT_LOST = "artifact_lost"


@dataclass(frozen=True)
class AlarmStep:
    state: AlarmState
    triggered: bool
    ended: bool
    event_start_s: float | None
    event_end_s: float | None


class AlarmMachine:
    """Timestamp-driven IDLE -> SUSPECT -> ALARM -> COOLDOWN state machine."""

    def __init__(self, dwell_ms: float, cooldown_s: float):
        if dwell_ms < 0 or cooldown_s < 0:
            raise ValueError("dwell_ms and cooldown_s must be non-negative")
        self.dwell_s = dwell_ms / 1000.0
        self.cooldown_s = float(cooldown_s)
        self.state = AlarmState.IDLE
        self._suspect_since: float | None = None
        self._alarm_start: float | None = None
        self._cooldown_since: float | None = None

    def reset(self) -> None:
        self.state = AlarmState.IDLE
        self._suspect_since = None
        self._alarm_start = None
        self._cooldown_since = None

    def update(self, has_intrusion: bool, timestamp_s: float) -> AlarmStep:
        ts = float(timestamp_s)
        triggered = False
        ended = False
        event_start = self._alarm_start
        event_end = None

        if self.state == AlarmState.IDLE:
            if has_intrusion:
                if self.dwell_s == 0.0:
                    self.state = AlarmState.ALARM
                    self._alarm_start = ts
                    triggered = True
                    event_start = ts
                else:
                    self.state = AlarmState.SUSPECT
                    self._suspect_since = ts

        elif self.state == AlarmState.SUSPECT:
            if not has_intrusion:
                self.state = AlarmState.IDLE
                self._suspect_since = None
            elif ts - self._suspect_since >= self.dwell_s:
                self.state = AlarmState.ALARM
                self._alarm_start = self._suspect_since
                self._suspect_since = None
                triggered = True
                event_start = self._alarm_start

        elif self.state == AlarmState.ALARM:
            if not has_intrusion:
                ended = True
                event_start = self._alarm_start
                event_end = ts
                self._alarm_start = None
                if self.cooldown_s == 0.0:
                    self.state = AlarmState.IDLE
                else:
                    self.state = AlarmState.COOLDOWN
                    self._cooldown_since = ts

        elif self.state == AlarmState.COOLDOWN:
            if ts - self._cooldown_since >= self.cooldown_s:
                self._cooldown_since = None
                if has_intrusion:
                    if self.dwell_s == 0.0:
                        self.state = AlarmState.ALARM
                        self._alarm_start = ts
                        triggered = True
                        event_start = ts
                    else:
                        self.state = AlarmState.SUSPECT
                        self._suspect_since = ts
                else:
                    self.state = AlarmState.IDLE

        return AlarmStep(
            state=self.state,
            triggered=triggered,
            ended=ended,
            event_start_s=event_start,
            event_end_s=event_end,
        )
