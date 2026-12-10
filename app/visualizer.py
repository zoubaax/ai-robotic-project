"""Draw face boxes and glasses labels on a camera frame."""

import cv2

from app.detector import FaceResult


def draw_frame(frame, faces: list[FaceResult], fps: float) -> None:
    """Annotate the frame in place."""
    for face in faces:
        cv2.rectangle(frame, (face.x, face.y),
                      (face.x + face.width, face.y + face.height), (0, 220, 0), 2)
        cv2.putText(frame, face.glasses, (face.x, max(20, face.y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    cv2.rectangle(frame, (0, 0), (170, 38), (0, 0, 0), -1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
