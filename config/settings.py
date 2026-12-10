"""Validated camera settings read from environment variables."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720

    @classmethod
    def from_environment(cls) -> "Settings":
        def integer(name: str, default: int, minimum: int) -> int:
            value = int(os.getenv(name, str(default)))
            if value < minimum:
                raise ValueError(f"{name} must be at least {minimum}")
            return value

        return cls(
            camera_index=integer("VISIONTRACK_CAMERA", 0, 0),
            frame_width=integer("VISIONTRACK_WIDTH", 1280, 1),
            frame_height=integer("VISIONTRACK_HEIGHT", 720, 1),
        )
