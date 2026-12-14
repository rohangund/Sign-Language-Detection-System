from typing import Sequence, Tuple

import numpy as np

from .config import KEYFRAME_COUNT

Landmark = Tuple[float, float, float]


def normalize_landmarks(
    landmarks: Sequence[Landmark],
    handedness: str = "Right",
) -> np.ndarray:
    pts = np.asarray(landmarks, dtype=np.float32)
    if pts.shape != (21, 3):
        raise ValueError(f"Expected landmarks shape (21, 3), got {pts.shape}")

    centered = pts - pts[0]
    if handedness.lower().startswith("left"):
        centered[:, 0] *= -1.0

    max_dist = float(np.max(np.linalg.norm(centered, axis=1)))
    if max_dist > 1e-6:
        centered /= max_dist

    return centered.flatten()


def compute_motion_energy(wrist_history: Sequence[Tuple[float, float]]) -> float:
    if len(wrist_history) < 2:
        return 0.0
    pts = np.asarray(wrist_history, dtype=np.float32)
    deltas = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    return float(np.mean(deltas))


def extract_sequence_features(
    frames: Sequence[np.ndarray],
    wrist_path: Sequence[Tuple[float, float]],
    num_keyframes: int = KEYFRAME_COUNT,
) -> np.ndarray:
    if not frames:
        raise ValueError("Sequence must contain at least one frame")

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 63:
        raise ValueError(f"Expected frame array shape (T, 63), got {arr.shape}")

    indices = np.linspace(0, len(arr) - 1, num_keyframes).round().astype(int)
    keyframes = arr[indices].flatten()
    mean_pose = arr.mean(axis=0)
    std_pose = arr.std(axis=0)
    displacement = arr[-1] - arr[0]

    if len(wrist_path) >= 2:
        path = np.asarray(wrist_path, dtype=np.float32)
        step_vecs = np.diff(path, axis=0)
        step_lens = np.linalg.norm(step_vecs, axis=1)
        total_path = float(np.sum(step_lens))
        net_dx = float(path[-1, 0] - path[0, 0])
        net_dy = float(path[-1, 1] - path[0, 1])
        peak_vel = float(np.max(step_lens))
        mean_vel = float(np.mean(step_lens))
        range_x = float(np.ptp(path[:, 0]))
        range_y = float(np.ptp(path[:, 1]))
    else:
        total_path = net_dx = net_dy = peak_vel = mean_vel = range_x = range_y = 0.0

    motion_stats = np.asarray(
        [total_path, net_dx, net_dy, peak_vel, mean_vel, range_x, range_y],
        dtype=np.float32,
    )
    return np.concatenate([keyframes, mean_pose, std_pose, displacement, motion_stats])
