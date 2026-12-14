from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import List, Optional, Tuple
import urllib.request

import cv2
import numpy as np

from .config import (
    HAND_LANDMARKER_MODEL_PATH,
    HAND_LANDMARKER_URL,
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)

logger = logging.getLogger(__name__)
Landmark = Tuple[float, float, float]


@dataclass
class DetectedHand:
    landmarks: List[Landmark]
    handedness: str
    score: float


def _ensure_model(model_path: Path = HAND_LANDMARKER_MODEL_PATH) -> Path:
    if model_path.exists():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading MediaPipe model to %s", model_path)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(model_path))
    return model_path


def decode_jpeg_bytes(data: bytes) -> Optional[np.ndarray]:
    buf = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


class HandTracker:
    def __init__(
        self,
        max_num_hands: int = MAX_NUM_HANDS,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
        model_path: Path = HAND_LANDMARKER_MODEL_PATH,
    ) -> None:
        import mediapipe as mp

        self._mp = mp
        self._backend = "unknown"
        self._landmarker = None
        self._solutions_hands = None
        self._last_timestamp_ms = 0

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._backend = "solutions"
            self._solutions_hands = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision

            self._backend = "tasks"
            resolved = _ensure_model(Path(model_path))
            options = vision.HandLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=str(resolved)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)

    @property
    def backend(self) -> str:
        return self._backend

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: Optional[int] = None) -> List[DetectedHand]:
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        hands: List[DetectedHand] = []

        if self._backend == "solutions" and self._solutions_hands is not None:
            result = self._solutions_hands.process(rgb)
            if not result.multi_hand_landmarks:
                return hands
            handedness_list = result.multi_handedness or []
            for idx, lms in enumerate(result.multi_hand_landmarks):
                pts = [(lm.x, lm.y, lm.z) for lm in lms.landmark]
                label, score = "Right", 1.0
                if idx < len(handedness_list) and handedness_list[idx].classification:
                    cls = handedness_list[idx].classification[0]
                    label, score = cls.label, float(cls.score)
                hands.append(DetectedHand(pts, label, score))
            return hands

        if self._backend == "tasks" and self._landmarker is not None:
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= self._last_timestamp_ms:
                timestamp_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = timestamp_ms

            mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
            if not result.hand_landmarks:
                return hands

            for idx, lms in enumerate(result.hand_landmarks):
                pts = [(lm.x, lm.y, lm.z) for lm in lms]
                label, score = "Right", 1.0
                if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                    cls = result.handedness[idx][0]
                    label, score = cls.category_name, float(cls.score)
                hands.append(DetectedHand(pts, label, score))

        return hands

    def close(self) -> None:
        if self._solutions_hands is not None:
            self._solutions_hands.close()
        if self._landmarker is not None:
            self._landmarker.close()
