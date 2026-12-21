"""Ray-cast 3-D point picking with ambiguity checks and PIN-gated setup authorization (P3.4)."""

import hashlib
import hmac
import os
from dataclasses import dataclass

import numpy as np

from exhibit_guard import geometry
from exhibit_guard.logger import AuditLogger

# Starting thresholds; tune against real exhibit surface selection (SET-T01..T04).
DEFAULT_PICK_RADIUS_PX = 3
DEFAULT_MAX_DEPTH_SPREAD_M = 0.05
DEFAULT_MAX_AUTH_ATTEMPTS = 5
_PBKDF2_ITERS = 100_000


@dataclass(frozen=True)
class PickResult:
    point_world: np.ndarray | None
    pixel: tuple[float, float]
    valid: bool
    ambiguous: bool
    reason: str | None = None


def pick_3d_point(
    pixel_xy: tuple[float, float],
    depth_m: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    *,
    window_radius_px: int = DEFAULT_PICK_RADIUS_PX,
    max_depth_spread_m: float = DEFAULT_MAX_DEPTH_SPREAD_M,
) -> PickResult:
    """Deproject a clicked pixel into world/exhibit frame, rejecting holes and ambiguous depth edges."""
    u, v = float(pixel_xy[0]), float(pixel_xy[1])
    h, w = depth_m.shape
    ui, vi = int(round(u)), int(round(v))
    if not (0 <= ui < w and 0 <= vi < h):
        return PickResult(None, (u, v), valid=False, ambiguous=False, reason="pixel outside image bounds")

    r = max(0, int(window_radius_px))
    y0, y1 = max(0, vi - r), min(h, vi + r + 1)
    x0, x1 = max(0, ui - r), min(w, ui + r + 1)
    patch = np.asarray(depth_m[y0:y1, x0:x1], dtype=float)
    valid_depths = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid_depths.size == 0:
        return PickResult(None, (u, v), valid=False, ambiguous=False, reason="no valid depth at clicked location")

    spread = float(np.max(valid_depths) - np.min(valid_depths))
    if spread > max_depth_spread_m:
        return PickResult(
            None,
            (u, v),
            valid=False,
            ambiguous=True,
            reason=f"ambiguous depth edge (spread={spread:.3f} m > {max_depth_spread_m:.3f} m)",
        )

    med_depth = float(np.median(valid_depths))
    pt_cam = geometry.deproject_points(np.array([[u, v]]), np.array([med_depth]), K)
    pt_world = geometry.apply_transform(T_world_cam, pt_cam)[0]
    return PickResult(point_world=pt_world, pixel=(u, v), valid=True, ambiguous=False, reason=None)


def hash_pin(pin: str, salt: bytes | None = None) -> tuple[bytes, bytes]:
    """Derive a salted PBKDF2-HMAC-SHA256 digest for a local maintenance PIN."""
    if not pin:
        raise ValueError("PIN must not be empty")
    salt_bytes = os.urandom(16) if salt is None else salt
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt_bytes, _PBKDF2_ITERS)
    return salt_bytes, digest


class SetupAuthorizer:
    """Local PIN-gated authorization with lockout and audit logging (REQ-SET-01, REQ-VOL-09)."""

    def __init__(
        self,
        salt: bytes,
        pin_hash: bytes,
        *,
        max_attempts: int = DEFAULT_MAX_AUTH_ATTEMPTS,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")
        self._salt = bytes(salt)
        self._pin_hash = bytes(pin_hash)
        self.max_attempts = int(max_attempts)
        self.failed_attempts = 0
        self.locked = False
        self.audit = audit_logger

    def _audit(self, event_type: str, message: str, **details: object) -> None:
        if self.audit is not None:
            self.audit.log(event_type, message, **details)

    def authorize(self, pin: str) -> bool:
        if self.locked:
            self._audit("auth_denied", "setup authorization attempted while locked")
            return False
        _, candidate = hash_pin(pin, salt=self._salt) if pin else (self._salt, b"")
        if hmac.compare_digest(candidate, self._pin_hash):
            self.failed_attempts = 0
            self._audit("auth_granted", "setup authorization succeeded")
            return True
        self.failed_attempts += 1
        if self.failed_attempts >= self.max_attempts:
            self.locked = True
            self._audit("auth_locked", "setup authorization locked after repeated failures", attempts=self.failed_attempts)
        else:
            self._audit("auth_denied", "invalid setup authorization PIN", attempts=self.failed_attempts)
        return False
