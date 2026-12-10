"""Draw detections and status over a camera frame."""

import cv2

from app.detector import Detection


def draw_frame(frame, detections: list[Detection], fps: float) -> None:
    """Annotate the frame in place."""
    height, width = frame.shape[:2]
    for detection in detections:
        x1 = max(0, min(width - 1, round(detection.x1)))
        y1 = max(0, min(height - 1, round(detection.y1)))
        x2 = max(0, min(width - 1, round(detection.x2)))
        y2 = max(0, min(height - 1, round(detection.y2)))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(frame, f"Person {detection.confidence:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
    cv2.rectangle(frame, (0, 0), (270, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"People: {len(detections)}", (10, 27),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 57),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
