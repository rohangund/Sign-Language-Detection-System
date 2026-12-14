from typing import List, Optional, Sequence, Tuple

import numpy as np


def _direction_changes(values: np.ndarray, min_step: float = 0.015) -> int:
    diffs = np.diff(values)
    signs = np.sign(diffs[np.abs(diffs) >= min_step])
    if len(signs) < 2:
        return 0
    return int(np.sum(signs[1:] != signs[:-1]))


def classify_dynamic_motion(
    wrist_path: Sequence[Tuple[float, float]],
    pose_hint: Optional[str] = None,
) -> Tuple[Optional[str], float]:
    if len(wrist_path) < 12:
        return None, 0.0

    pts = np.asarray(wrist_path, dtype=np.float32)
    xs = pts[:, 0]
    ys = pts[:, 1]

    range_x = float(np.ptp(xs))
    range_y = float(np.ptp(ys))
    net_dx = float(xs[-1] - xs[0])
    net_dy = float(ys[-1] - ys[0])
    total_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
    net_dist = float(np.hypot(net_dx, net_dy))

    if total_len < 0.16:
        return None, 0.0

    x_flips = _direction_changes(xs, min_step=0.018)
    y_flips = _direction_changes(ys, min_step=0.018)

    if pose_hint in ("ATTENTION", "HALT", None) and x_flips >= 2 and range_x > 0.13 and range_x > range_y * 1.2:
        return "WAVE_HELLO", 0.90

    if y_flips >= 2 and range_y > 0.13 and range_y > range_x * 1.2:
        if pose_hint in ("PAUSE", "AFFIRM", "DECLINE"):
            return "NOD_AFFIRM", 0.87
        return "SHAKE_CANCEL", 0.85

    if total_len > 0.42 and net_dist < total_len * 0.35 and range_x > 0.12 and range_y > 0.12:
        return "CONFIRM_CIRCLE", 0.88

    if (net_dist / total_len) > 0.65:
        if abs(net_dx) > abs(net_dy) * 1.3 and abs(net_dx) > 0.18:
            return ("SWIPE_NEXT" if net_dx > 0 else "SWIPE_PREV"), 0.88
        if abs(net_dy) > abs(net_dx) * 1.3 and abs(net_dy) > 0.18:
            return ("SCROLL_DOWN" if net_dy > 0 else "SCROLL_UP"), 0.87

    return None, 0.0


def dynamic_catalog() -> List[str]:
    return [
        "WAVE_HELLO",
        "SWIPE_NEXT",
        "SWIPE_PREV",
        "SCROLL_UP",
        "SCROLL_DOWN",
        "CONFIRM_CIRCLE",
        "NOD_AFFIRM",
        "SHAKE_CANCEL",
    ]
