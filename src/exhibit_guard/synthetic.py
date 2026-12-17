"""Synthetic depth scenes: primitives, scripted motion, depth noise and ground truth.

Uses the frame convention in geometry.py. These scenes prove logic only and are never report evidence.
"""

from dataclasses import dataclass, field

import numpy as np

from exhibit_guard import geometry
from exhibit_guard.config import Intrinsics
from exhibit_guard.sources import EndOfSource, Frame, m_to_mm, mm_to_m

WIDTH = 640
HEIGHT = 480
FPS = 30
SYNTHETIC_INTRINSICS = Intrinsics(
    fx=610.0, fy=610.0, cx=320.0, cy=240.0, width=WIDTH, height=HEIGHT, source="placeholder"
)
PROTECTED_BOX = geometry.Box(centre=(0.0, 0.0, 0.21), size=(0.40, 0.40, 0.40), yaw=0.0)
CAMERA_POSITION = np.array([0.0, -1.1, 1.0])
CAMERA_TARGET = np.array([0.0, 0.0, 0.15])
FLOOR_TOP_Z = -0.1
PERSON_SIZE = (0.45, 0.25, 1.7)
PERSON_CENTRE_Z = FLOOR_TOP_Z + PERSON_SIZE[2] / 2
LIGHT = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
BACKGROUND_BGR = 20.0


def look_at(position, target):
    forward = np.asarray(target, float) - np.asarray(position, float)
    forward /= np.linalg.norm(forward)
    up = np.array([0.0, 0.0, 1.0])
    down = -(up - up @ forward * forward)
    down /= np.linalg.norm(down)
    right = np.cross(down, forward)
    return geometry.make_transform(np.stack([right, down, forward], axis=1), position)


SYNTHETIC_T_WORLD_CAM = look_at(CAMERA_POSITION, CAMERA_TARGET)


@dataclass(frozen=True)
class NoiseModel:
    """Depth noise law: sigma = z^2 * disparity_noise_px / (fx * baseline_m), the stereo relation.

    All values are placeholders until measured on the camera (T-HW3). baseline_m 0.05 is the
    typical D4xx-class baseline; disparity_noise_px 0.08 is a typical subpixel matching error;
    hole_probability and edge_jump_m are starting guesses; colour_sigma is a typical sensor level.
    """

    baseline_m: float = 0.05
    disparity_noise_px: float = 0.08
    hole_probability: float = 0.01
    edge_jump_m: float = 0.03
    colour_sigma: float = 2.0


def _mix_edges(depth, jump_m, rng):
    valid = depth > 0
    lo_src = np.where(valid, depth, np.inf)
    hi_src = np.where(valid, depth, -np.inf)
    lo_pad = np.pad(lo_src, 1, constant_values=np.inf)
    hi_pad = np.pad(hi_src, 1, constant_values=-np.inf)
    h, w = depth.shape
    shifts = [(dy, dx) for dy in range(3) for dx in range(3)]
    lo = np.min([lo_pad[dy : dy + h, dx : dx + w] for dy, dx in shifts], axis=0)
    hi = np.max([hi_pad[dy : dy + h, dx : dx + w] for dy, dx in shifts], axis=0)
    with np.errstate(invalid="ignore"):
        edge = valid & ((hi - lo) > jump_m)
        mixed = lo + rng.random(depth.shape) * (hi - lo)
    return np.where(edge, mixed, depth)


def add_depth_noise(clean_m, fx, noise, rng):
    clean_m = np.asarray(clean_m, dtype=float)
    valid = clean_m > 0
    sigma = clean_m * clean_m * noise.disparity_noise_px / (fx * noise.baseline_m)
    noisy = np.where(valid, clean_m + rng.normal(size=clean_m.shape) * sigma, 0.0)
    noisy = np.where(noisy > 0, noisy, 0.0)
    noisy = _mix_edges(noisy, noise.edge_jump_m, rng)
    holes = rng.random(clean_m.shape) < noise.hole_probability
    noisy[holes] = 0.0
    return noisy


@dataclass(frozen=True)
class BoxSolid:
    lo: tuple
    hi: tuple
    colour: tuple

    def hit(self, origin, directions):
        d = np.where(np.abs(directions) < 1e-12, 1e-12, directions)
        t1 = (np.asarray(self.lo) - origin) / d
        t2 = (np.asarray(self.hi) - origin) / d
        tn = np.minimum(t1, t2)
        tf = np.maximum(t1, t2)
        t_in = tn.max(axis=1)
        ok = (tf.min(axis=1) >= t_in) & (t_in > 0)
        rows = np.arange(len(directions))
        axis = tn.argmax(axis=1)
        normal = np.zeros_like(directions)
        normal[rows, axis] = -np.sign(d[rows, axis])
        return np.where(ok, t_in, np.inf), normal


@dataclass(frozen=True)
class CapsuleSolid:
    a: tuple
    b: tuple
    radius: float
    colour: tuple

    def hit(self, origin, directions):
        a = np.asarray(self.a, float)
        b = np.asarray(self.b, float)
        r = self.radius
        u = b - a
        length2 = u @ u
        D = directions
        w = origin - a
        Dp = D - np.outer(D @ u / length2, u)
        wp = w - (w @ u) / length2 * u
        A = np.einsum("ij,ij->i", Dp, Dp)
        B = 2.0 * (Dp @ wp)
        C = wp @ wp - r * r
        disc = B * B - 4.0 * A * C
        has_root = (disc >= 0) & (A > 1e-18)
        A_safe = np.where(has_root, A, 1.0)
        t_body = (-B - np.sqrt(np.where(has_root, disc, 0.0))) / (2.0 * A_safe)
        p_body = origin + t_body[:, None] * D
        s = ((p_body - a) @ u) / length2
        body_ok = has_root & (t_body > 0) & (s >= 0) & (s <= 1)
        candidates = [np.where(body_ok, t_body, np.inf)]
        for centre in (a, b):
            ow = origin - centre
            A2 = np.einsum("ij,ij->i", D, D)
            B2 = 2.0 * (D @ ow)
            C2 = ow @ ow - r * r
            disc2 = B2 * B2 - 4.0 * A2 * C2
            ok2 = disc2 >= 0
            t_cap = (-B2 - np.sqrt(np.where(ok2, disc2, 0.0))) / (2.0 * A2)
            candidates.append(np.where(ok2 & (t_cap > 0), t_cap, np.inf))
        t = np.min(np.stack(candidates), axis=0)
        hit = np.isfinite(t)
        t_safe = np.where(hit, t, 0.0)
        p = origin + t_safe[:, None] * D
        q = a + np.clip(((p - a) @ u) / length2, 0.0, 1.0)[:, None] * u
        normal = np.where(hit[:, None], (p - q) / r, 0.0)
        return t, normal


def _shade(solid, normal):
    intensity = 0.4 + 0.6 * np.clip(normal @ LIGHT, 0.0, None)
    return np.asarray(solid.colour, float)[None, :] * intensity[:, None]


def _composite(best_t, best_c, solid, origin, directions):
    t, normal = solid.hit(origin, directions)
    closer = t < best_t
    best_t = np.where(closer, t, best_t)
    best_c = np.where(closer[:, None], _shade(solid, normal), best_c)
    return best_t, best_c


def _static_solids():
    return (
        BoxSolid(lo=(-20.0, -20.0, -2.1), hi=(20.0, 20.0, FLOOR_TOP_Z), colour=(110, 110, 110)),
        BoxSolid(lo=(-0.3, -0.3, FLOOR_TOP_Z), hi=(0.3, 0.3, 0.0), colour=(170, 190, 200)),
        BoxSolid(lo=(-0.1, -0.1, 0.0), hi=(0.1, 0.1, 0.2), colour=(60, 140, 200)),
    )


def _at(track, t):
    keys = np.asarray(track, dtype=float)
    return np.array([np.interp(t, keys[:, 0], keys[:, j]) for j in (1, 2, 3)])


def _person_solid(centre):
    half = np.asarray(PERSON_SIZE) / 2.0
    return BoxSolid(lo=tuple(centre - half), hi=tuple(centre + half), colour=(180, 120, 60))


def _arm_solid(arm, t):
    return CapsuleSolid(
        a=tuple(_at(arm.shoulder, t)), b=tuple(_at(arm.fingertip, t)), radius=arm.radius, colour=(120, 160, 220)
    )


@dataclass(frozen=True)
class Arm:
    radius: float
    shoulder: tuple
    fingertip: tuple


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    duration_s: float
    persons: tuple = ()
    arms: tuple = ()
    fps: int = FPS

    @property
    def n_frames(self):
        return round(self.duration_s * self.fps)


def _still(x, y, z, duration):
    return ((0.0, x, y, z), (duration, x, y, z))


def _wave(duration):
    keys = []
    for k in range(int(duration * 2) + 1):
        x, z = (0.38, 1.0) if k % 2 == 0 else (0.40, 1.5)
        keys.append((k * 0.5, x, -0.15, z))
    return tuple(keys)


def _walk(y, x_from, x_to, duration):
    return ((0.0, x_from, y, PERSON_CENTRE_Z), (duration, x_to, y, PERSON_CENTRE_Z))


_BESIDE_X = 0.9
_FRONT_Y = -0.6

SCENARIOS = {
    s.name: s
    for s in (
        Scenario("empty", "Empty scene, no person, no arm.", 10.0),
        Scenario(
            "walk_behind",
            "One person walks left to right behind the exhibit. Must not alarm.",
            12.0,
            persons=(_walk(0.5, -1.0, 1.0, 12.0),),
        ),
        Scenario(
            "wave_beside",
            "A person stands beside the exhibit and waves an arm outside the box. Must not alarm.",
            12.0,
            persons=(((0.0, 0.6, -0.15, PERSON_CENTRE_Z), (12.0, 0.6, -0.15, PERSON_CENTRE_Z)),),
            arms=(Arm(0.05, _still(0.42, -0.15, 1.3, 12.0), _wave(12.0)),),
        ),
        Scenario(
            "reach_front",
            "A person reaches in from the front, slowly. One intrusion.",
            12.0,
            persons=(_still(0.0, _FRONT_Y, PERSON_CENTRE_Z, 12.0),),
            arms=(
                Arm(
                    0.05,
                    _still(0.0, _FRONT_Y, 1.25, 12.0),
                    (
                        (0.0, 0.0, -0.35, 0.9),
                        (4.0, 0.0, -0.35, 0.9),
                        (5.5, 0.0, -0.1, 0.3),
                        (7.0, 0.0, -0.1, 0.3),
                        (8.5, 0.0, -0.35, 0.9),
                        (12.0, 0.0, -0.35, 0.9),
                    ),
                ),
            ),
        ),
        Scenario(
            "poke_side",
            "A quick poke from the side, held for about 0.7 s. One intrusion.",
            12.0,
            persons=(_still(_BESIDE_X, 0.0, PERSON_CENTRE_Z, 12.0),),
            arms=(
                Arm(
                    0.05,
                    _still(0.7, 0.0, 0.95, 12.0),
                    (
                        (0.0, 0.45, 0.0, 0.6),
                        (5.0, 0.45, 0.0, 0.6),
                        (5.2, 0.1, 0.0, 0.25),
                        (5.8, 0.1, 0.0, 0.25),
                        (6.0, 0.45, 0.0, 0.6),
                        (12.0, 0.45, 0.0, 0.6),
                    ),
                ),
            ),
        ),
        Scenario(
            "reach_above",
            "A person reaches in from above the exhibit. One intrusion.",
            12.0,
            persons=(_still(0.0, _FRONT_Y, PERSON_CENTRE_Z, 12.0),),
            arms=(
                Arm(
                    0.05,
                    _still(0.0, _FRONT_Y, 1.5, 12.0),
                    (
                        (0.0, 0.0, -0.35, 0.95),
                        (4.0, 0.0, -0.35, 0.95),
                        (5.5, 0.0, 0.0, 0.35),
                        (7.0, 0.0, 0.0, 0.35),
                        (8.5, 0.0, -0.35, 0.95),
                        (12.0, 0.0, -0.35, 0.95),
                    ),
                ),
            ),
        ),
        Scenario(
            "two_people",
            "One person walks behind while another stands beside and pokes in. One intrusion.",
            14.0,
            persons=(_walk(0.5, -1.0, 1.0, 14.0), _still(_BESIDE_X, 0.0, PERSON_CENTRE_Z, 14.0)),
            arms=(
                Arm(
                    0.05,
                    _still(0.7, 0.0, 0.95, 14.0),
                    (
                        (0.0, 0.45, 0.0, 0.6),
                        (8.8, 0.45, 0.0, 0.6),
                        (9.0, 0.1, 0.0, 0.25),
                        (9.8, 0.1, 0.0, 0.25),
                        (10.0, 0.45, 0.0, 0.6),
                        (14.0, 0.45, 0.0, 0.6),
                    ),
                ),
            ),
        ),
    )
}


def intrusion_intervals(scenario):
    times = np.arange(scenario.n_frames) / scenario.fps
    inside = np.zeros(len(times), dtype=bool)
    for arm in scenario.arms:
        for i, t in enumerate(times):
            inside[i] |= bool(PROTECTED_BOX.contains(_at(arm.fingertip, t)))
    intervals = []
    start = None
    for i, flag in enumerate(inside):
        if flag and start is None:
            start = times[i]
        if not flag and start is not None:
            intervals.append((start, times[i]))
            start = None
    if start is not None:
        intervals.append((start, scenario.duration_s))
    return intervals


def ground_truth(scenario):
    intervals = intrusion_intervals(scenario)
    return {
        "scenario": scenario.name,
        "description": scenario.description,
        "synthetic": True,
        "fps": scenario.fps,
        "duration_s": float(scenario.duration_s),
        "intrusion_count": len(intervals),
        "intrusions": [{"start_s": round(float(s), 3), "end_s": round(float(e), 3)} for s, e in intervals],
    }


@dataclass
class _Layer:
    best_t: np.ndarray
    best_c: np.ndarray


@dataclass
class SyntheticSource:
    scenario: Scenario
    seed: int = 0
    noise: NoiseModel = field(default_factory=NoiseModel)

    def __post_init__(self):
        self.intrinsics = SYNTHETIC_INTRINSICS
        self.T_world_cam = SYNTHETIC_T_WORLD_CAM
        self.fps = self.scenario.fps
        self._rng = np.random.default_rng(self.seed)
        K = SYNTHETIC_INTRINSICS
        v, u = np.indices((K.height, K.width), dtype=float)
        cam_dirs = np.stack([(u - K.cx) / K.fx, (v - K.cy) / K.fy, np.ones_like(u)], axis=-1).reshape(-1, 3)
        self._origin = self.T_world_cam[:3, 3].copy()
        self._dirs = cam_dirs @ self.T_world_cam[:3, :3].T
        static_t = np.full(len(self._dirs), np.inf)
        static_c = np.full((len(self._dirs), 3), BACKGROUND_BGR)
        for solid in _static_solids():
            static_t, static_c = _composite(static_t, static_c, solid, self._origin, self._dirs)
        self._static = _Layer(static_t, static_c)
        self._index = 0

    def _moving_solids(self, t):
        solids = [_person_solid(_at(p, t)) for p in self.scenario.persons]
        solids += [_arm_solid(arm, t) for arm in self.scenario.arms]
        return solids

    def read(self):
        if self._index >= self.scenario.n_frames:
            raise EndOfSource(f"end of synthetic scenario {self.scenario.name}")
        t = self._index / self.fps
        best_t, best_c = self._static.best_t.copy(), self._static.best_c.copy()
        for solid in self._moving_solids(t):
            best_t, best_c = _composite(best_t, best_c, solid, self._origin, self._dirs)
        clean = np.where(np.isfinite(best_t), best_t, 0.0).reshape(self.intrinsics.height, self.intrinsics.width)
        depth_mm = m_to_mm(add_depth_noise(clean, self.intrinsics.fx, self.noise, self._rng))
        colour = best_c + self._rng.normal(0.0, self.noise.colour_sigma, best_c.shape)
        colour = np.clip(np.rint(colour), 0, 255).astype(np.uint8).reshape(self.intrinsics.height, self.intrinsics.width, 3)
        self._index += 1
        return Frame(color=colour, depth_m=mm_to_m(depth_mm), timestamp=t)

    def close(self):
        pass
