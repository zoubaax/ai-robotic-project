"""Simple per-frame count and smoothed processing FPS."""

from collections import deque

from app.detector import Detection


def count_people(detections: list[Detection]) -> int:
    return len(detections)


class FPSMeter:
    def __init__(self, window: int = 20) -> None:
        if window < 1:
            raise ValueError("window must be positive")
        self.samples: deque[float] = deque(maxlen=window)
        self.previous_time: float | None = None

    def update(self, now: float) -> float:
        """Return average application loop FPS, ignoring zero-duration samples."""
        if self.previous_time is not None:
            elapsed = now - self.previous_time
            if elapsed > 0:
                self.samples.append(elapsed)
        self.previous_time = now
        return len(self.samples) / sum(self.samples) if self.samples else 0.0
