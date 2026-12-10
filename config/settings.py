"""Validated settings read from environment variables at startup."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    model_name: str = "yolo11n.pt"
    confidence_threshold: float = 0.40
    image_size: int = 640

    @classmethod
    def from_environment(cls) -> "Settings":
        """Read optional VISIONTRACK_* overrides and reject invalid values."""
        def integer(name: str, default: int, minimum: int) -> int:
            value = int(os.getenv(name, str(default)))
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
            return value

        confidence = float(os.getenv("VISIONTRACK_CONFIDENCE", "0.40"))
        if not 0 < confidence <= 1:
            raise ValueError("VISIONTRACK_CONFIDENCE must be greater than 0 and at most 1")
        model_name = os.getenv("VISIONTRACK_MODEL", "yolo11n.pt").strip()
        if not model_name:
            raise ValueError("VISIONTRACK_MODEL cannot be empty")
        return cls(
            camera_index=integer("VISIONTRACK_CAMERA", 0, 0),
            frame_width=integer("VISIONTRACK_WIDTH", 1280, 1),
            frame_height=integer("VISIONTRACK_HEIGHT", 720, 1),
            model_name=model_name,
            confidence_threshold=confidence,
            image_size=integer("VISIONTRACK_IMAGE_SIZE", 640, 32),
        )
