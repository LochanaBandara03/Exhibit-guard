"""Screen layout for the OpenCV windows (setup and guard mode).

Every screen has the same three parts so an operator always knows where to look:

    +-----------------------------------------------------------------+
    | header: mode, what is happening now, what to do next, checklist |
    +--------------------------------+--------------------------------+
    | colour view + protected box    | depth view                     |
    +--------------------------------+--------------------------------+
    | footer: the keys that work right now                            |
    +-----------------------------------------------------------------+

Only OpenCV drawing; no state and no camera access.
"""

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
AA = cv2.LINE_AA
HEADER_H = 92
FOOTER_H = 64

# BGR colours.
BAR = (36, 36, 36)
WHITE = (240, 240, 240)
GREY = (160, 160, 160)
GREEN = (90, 200, 90)
YELLOW = (0, 215, 255)
RED = (50, 50, 235)
DARK_RED = (20, 20, 150)
MAGENTA = (220, 70, 220)
ORANGE = (0, 150, 255)
CYAN = (230, 200, 70)


def label_panel(img: np.ndarray, text: str) -> np.ndarray:
    """Return a copy of img with a small dark caption in its top-left corner."""
    out = img.copy()
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 14), (0, 0, 0), -1)
    cv2.putText(out, text, (8, th + 6), FONT, 0.5, WHITE, 1, AA)
    return out


def _tick(canvas: np.ndarray, x: int, y: int, done: bool, colour) -> None:
    """Draw a 14 px checkbox with its top-left corner at (x, y)."""
    cv2.rectangle(canvas, (x, y), (x + 14, y + 14), colour if done else GREY, 1 if not done else -1)
    if done:
        cv2.polylines(canvas, [np.array([(x + 3, y + 7), (x + 6, y + 11), (x + 12, y + 3)])], False, BAR, 2, AA)


def draw_checklist(canvas: np.ndarray, items: list[tuple[str, bool]], right: int, y: int) -> None:
    """Right-aligned row of checkboxes, e.g. [x] 1 Marker  [ ] 2 Exhibit."""
    x = right
    for text, done in reversed(items):
        (tw, _), _ = cv2.getTextSize(text, FONT, 0.5, 1)
        x -= tw
        cv2.putText(canvas, text, (x, y + 12), FONT, 0.5, WHITE if done else GREY, 1, AA)
        x -= 22
        _tick(canvas, x, y, done, GREEN)
        x -= 18


def draw_progress(canvas: np.ndarray, x: int, y: int, w: int, frac: float, colour) -> None:
    frac = float(np.clip(frac, 0.0, 1.0))
    cv2.rectangle(canvas, (x, y), (x + w, y + 10), GREY, 1)
    cv2.rectangle(canvas, (x + 1, y + 1), (x + 1 + int((w - 2) * frac), y + 9), colour, -1)


def draw_keys(canvas: np.ndarray, x: int, y: int, items: list[tuple[str, str]]) -> None:
    """Draw key hints as [KEY] description pairs on one line, starting at (x, y) baseline."""
    for key, desc in items:
        (kw, kh), _ = cv2.getTextSize(key, FONT, 0.48, 1)
        cv2.rectangle(canvas, (x, y - kh - 6), (x + kw + 10, y + 5), (90, 90, 90), -1)
        cv2.putText(canvas, key, (x + 5, y), FONT, 0.48, WHITE, 1, AA)
        x += kw + 16
        cv2.putText(canvas, desc, (x, y), FONT, 0.48, GREY, 1, AA)
        (dw, _), _ = cv2.getTextSize(desc, FONT, 0.48, 1)
        x += dw + 22


def compose(
    left: np.ndarray,
    right: np.ndarray,
    *,
    title: str,
    headline: str,
    detail: str = "",
    accent=GREEN,
    alert: bool = False,
    checklist: list[tuple[str, bool]] | None = None,
    progress: float | None = None,
    keys: list[list[tuple[str, str]]] | None = None,
) -> np.ndarray:
    """Build the full window: header, two views side by side, footer.

    alert fills the header with dark red (used for ALARM). keys is up to two footer lines.
    """
    h = max(left.shape[0], right.shape[0])
    width = left.shape[1] + right.shape[1]
    canvas = np.full((HEADER_H + h + FOOTER_H, width, 3), BAR, dtype=np.uint8)

    if alert:
        canvas[:HEADER_H] = DARK_RED
    cv2.rectangle(canvas, (0, 0), (width - 1, 4), accent, -1)
    cv2.putText(canvas, title, (14, 28), FONT, 0.55, WHITE if alert else GREY, 1, AA)
    cv2.putText(canvas, headline, (14, 60), FONT, 0.8, WHITE if alert else accent, 2, AA)
    if detail:
        cv2.putText(canvas, detail, (14, 84), FONT, 0.5, WHITE, 1, AA)
    if checklist:
        draw_checklist(canvas, checklist, width - 14, 14)
    if progress is not None:
        draw_progress(canvas, width - 274, 50, 260, progress, accent)

    canvas[HEADER_H : HEADER_H + left.shape[0], : left.shape[1]] = left
    canvas[HEADER_H : HEADER_H + right.shape[0], left.shape[1] :] = right
    cv2.line(canvas, (left.shape[1], HEADER_H), (left.shape[1], HEADER_H + h), BAR, 2)

    for i, line in enumerate((keys or [])[:2]):
        draw_keys(canvas, 14, HEADER_H + h + 26 + i * 28, line)
    return canvas


def to_view_coords(x: int, y: int, view_w: int, view_h: int) -> tuple[int, int] | None:
    """Map a click on the composed window to colour-view pixel coords; None if outside it."""
    vy = y - HEADER_H
    if 0 <= x < view_w and 0 <= vy < view_h:
        return x, vy
    return None
