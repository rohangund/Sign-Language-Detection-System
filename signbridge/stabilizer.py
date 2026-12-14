from collections import Counter, deque
import time
from typing import Optional, Tuple

from .config import (
    COMMIT_COOLDOWN_SECONDS,
    HOLD_TO_COMMIT_SECONDS,
    MIN_CONFIDENCE,
    MIN_STABLE_RATIO,
    SMOOTHING_WINDOW,
)


class PredictionStabilizer:
    def __init__(
        self,
        window_size: int = SMOOTHING_WINDOW,
        min_stable_ratio: float = MIN_STABLE_RATIO,
        min_confidence: float = MIN_CONFIDENCE,
        hold_seconds: float = HOLD_TO_COMMIT_SECONDS,
        cooldown_seconds: float = COMMIT_COOLDOWN_SECONDS,
    ) -> None:
        self.window_size = window_size
        self.min_stable_ratio = min_stable_ratio
        self.min_confidence = min_confidence
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds

        self._history: deque[Optional[str]] = deque(maxlen=window_size)
        self._active_label: Optional[str] = None
        self._hold_start: float = 0.0
        self._last_commit_time: float = 0.0
        self._committed_current_hold: bool = False

    def reset(self) -> None:
        self._history.clear()
        self._active_label = None
        self._hold_start = 0.0
        self._committed_current_hold = False

    def update(
        self,
        label: Optional[str],
        confidence: float = 0.0,
        now: Optional[float] = None,
    ) -> Tuple[Optional[str], float, Optional[str]]:
        timestamp = time.monotonic() if now is None else now
        self._history.append(label if (label is not None and confidence >= self.min_confidence) else None)

        non_empty = [item for item in self._history if item is not None]
        if not non_empty:
            self._active_label = None
            self._hold_start = 0.0
            self._committed_current_hold = False
            return None, 0.0, None

        top_label, count = Counter(non_empty).most_common(1)[0]
        if count / self.window_size < self.min_stable_ratio:
            return None, 0.0, None

        if top_label != self._active_label:
            self._active_label = top_label
            self._hold_start = timestamp
            self._committed_current_hold = False
            return top_label, 0.0, None

        if self._committed_current_hold:
            return top_label, 1.0, None

        if (timestamp - self._last_commit_time) < self.cooldown_seconds:
            return top_label, 0.0, None

        elapsed = timestamp - self._hold_start
        progress = min(1.0, max(0.0, elapsed / self.hold_seconds))
        committed = None

        if elapsed >= self.hold_seconds:
            committed = top_label
            self._committed_current_hold = True
            self._last_commit_time = timestamp

        return top_label, progress, committed
