"""Dwell timer, alarm state machine, and non-blocking alarm output controller."""

import math
import sys
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum


class AlarmState(StrEnum):
    IDLE = "IDLE"
    SUSPECT = "SUSPECT"
    ALARM = "ALARM"
    COOLDOWN = "COOLDOWN"
    FAULT = "FAULT"


@dataclass(frozen=True)
class AlarmStep:
    state: AlarmState
    triggered: bool
    ended: bool
    event_start_s: float | None
    event_end_s: float | None


@dataclass(frozen=True)
class OutputStatus:
    """Command and feedback status for a single alarm output channel."""

    name: str
    requested: bool
    acknowledged: bool
    error: str | None = None


class AlarmOutput:
    """Base interface for audible, visual, or hardware (GPIO/relay) alarm outputs."""

    name: str = "output"

    def trigger(self, event_id: int | None = None) -> OutputStatus:
        raise NotImplementedError

    def clear(self) -> OutputStatus:
        return OutputStatus(name=self.name, requested=False, acknowledged=True)

    def get_status(self) -> OutputStatus | None:
        return None

    def close(self) -> None:
        pass


class VisualAlertOutput(AlarmOutput):
    """Tracks visual alarm latch state for HUD/status displays."""

    name = "visual"

    def __init__(self) -> None:
        self.active = False

    def trigger(self, event_id: int | None = None) -> OutputStatus:
        self.active = True
        return OutputStatus(name=self.name, requested=True, acknowledged=True)

    def clear(self) -> OutputStatus:
        self.active = False
        return OutputStatus(name=self.name, requested=False, acknowledged=True)


def _default_audible_backend(freq_hz: int = 1000, duration_ms: int = 150) -> None:
    if sys.platform == "win32":
        import winsound

        winsound.Beep(freq_hz, duration_ms)
    else:
        sys.stderr.write("\aALARM: exhibit intrusion detected\n")
        sys.stderr.flush()


class AudibleOutput(AlarmOutput):
    """Non-blocking audible alarm output backed by a single daemon worker thread."""

    name = "audible"

    def __init__(
        self,
        backend: Callable[[], None] | None = None,
        freq_hz: int = 1000,
        duration_ms: int = 150,
    ) -> None:
        self._backend = backend if backend is not None else lambda: _default_audible_backend(freq_hz, duration_ms)
        self._trigger_event = threading.Event()
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._generation = 0
        self.last_status = OutputStatus(name=self.name, requested=False, acknowledged=False)
        self._thread = threading.Thread(target=self._worker, name="exhibit-guard-audio", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop_event.is_set():
            if not self._trigger_event.wait(timeout=0.05):
                continue
            self._trigger_event.clear()
            if self._stop_event.is_set():
                break
            with self._lock:
                gen = self._generation
            try:
                self._backend()
            except Exception as err:
                msg = f"{type(err).__name__}: {err}"
                print(f"ALARM OUTPUT FAULT ({self.name}): {msg}", file=sys.stderr)
                with self._lock:
                    if self._generation == gen:
                        self.last_status = OutputStatus(
                            name=self.name,
                            requested=True,
                            acknowledged=False,
                            error=msg,
                        )
            else:
                with self._lock:
                    if self._generation == gen:
                        self.last_status = OutputStatus(
                            name=self.name,
                            requested=True,
                            acknowledged=True,
                            error=None,
                        )

    def trigger(self, event_id: int | None = None) -> OutputStatus:
        if self._stop_event.is_set():
            status = OutputStatus(
                name=self.name,
                requested=True,
                acknowledged=False,
                error="audible output is closed",
            )
            with self._lock:
                self.last_status = status
            return status
        # Report command as requested immediately; worker updates acknowledged/error asynchronously.
        with self._lock:
            self._generation += 1
            status = OutputStatus(name=self.name, requested=True, acknowledged=False, error=None)
            self.last_status = status
        self._trigger_event.set()
        return status

    def clear(self) -> OutputStatus:
        self._trigger_event.clear()
        with self._lock:
            self._generation += 1
            err = self.last_status.error
            status = OutputStatus(name=self.name, requested=False, acknowledged=err is None, error=err)
            self.last_status = status
        return status

    def get_status(self) -> OutputStatus:
        with self._lock:
            return self.last_status

    def close(self) -> None:
        self._stop_event.set()
        self._trigger_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


class AlarmController:
    """Coordinates multiple alarm outputs and tracks command vs. feedback status separately."""

    def __init__(self, outputs: Iterable[AlarmOutput] = ()) -> None:
        self.outputs: list[AlarmOutput] = list(outputs)
        self.command_active: bool = False
        self.last_statuses: dict[str, OutputStatus] = {}
        self.trigger_count: int = 0

    def _invoke(self, out: AlarmOutput, fn: Callable[[], OutputStatus], requested: bool) -> OutputStatus:
        try:
            status = fn()
        except Exception as err:
            msg = f"{type(err).__name__}: {err}"
            print(f"ALARM OUTPUT FAULT ({out.name}): {msg}", file=sys.stderr)
            status = OutputStatus(name=out.name, requested=requested, acknowledged=False, error=msg)
        self.last_statuses[out.name] = status
        return status

    def trigger(self, event_id: int | None = None) -> list[OutputStatus]:
        self.command_active = True
        self.trigger_count += 1
        return [self._invoke(out, lambda o=out: o.trigger(event_id=event_id), requested=True) for out in self.outputs]

    def clear(self) -> list[OutputStatus]:
        self.command_active = False
        return [self._invoke(out, out.clear, requested=False) for out in self.outputs]

    def refresh_statuses(self) -> dict[str, OutputStatus]:
        for out in self.outputs:
            status = out.get_status()
            if status is not None:
                self.last_statuses[out.name] = status
        return dict(self.last_statuses)

    @property
    def has_fault(self) -> bool:
        self.refresh_statuses()
        return any(s.error is not None for s in self.last_statuses.values())

    @property
    def any_acknowledged(self) -> bool:
        self.refresh_statuses()
        return any(s.acknowledged for s in self.last_statuses.values())

    def close(self) -> None:
        for out in self.outputs:
            try:
                out.close()
            except Exception as err:
                print(f"ALARM OUTPUT CLOSE FAULT ({out.name}): {err}", file=sys.stderr)


class AlarmMachine:
    """Timestamp-driven IDLE -> SUSPECT -> ALARM -> COOLDOWN (with FAULT) state machine."""

    def __init__(self, dwell_ms: float, cooldown_s: float):
        if dwell_ms < 0 or cooldown_s < 0:
            raise ValueError("dwell_ms and cooldown_s must be non-negative")
        self.dwell_s = dwell_ms / 1000.0
        self.cooldown_s = float(cooldown_s)
        self.state = AlarmState.IDLE
        self._suspect_since: float | None = None
        self._alarm_start: float | None = None
        self._cooldown_since: float | None = None
        self._last_ts: float | None = None

    def reset(self) -> None:
        self.state = AlarmState.IDLE
        self._suspect_since = None
        self._alarm_start = None
        self._cooldown_since = None
        self._last_ts = None

    def set_fault(self) -> None:
        self.reset()
        self.state = AlarmState.FAULT

    def clear_fault(self) -> None:
        if self.state == AlarmState.FAULT:
            self.reset()

    def update(self, has_intrusion: bool, timestamp_s: float) -> AlarmStep:
        ts = float(timestamp_s)
        if not math.isfinite(ts):
            raise ValueError("timestamp_s must be finite")
        if self._last_ts is not None and ts < self._last_ts:
            raise ValueError(f"timestamp_s must be monotonic (got {ts} < {self._last_ts})")
        self._last_ts = ts
        triggered = False
        ended = False
        event_start = self._alarm_start
        event_end = None

        if self.state == AlarmState.FAULT:
            return AlarmStep(
                state=self.state,
                triggered=False,
                ended=False,
                event_start_s=None,
                event_end_s=None,
            )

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
