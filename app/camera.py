"""OpenCV camera lifecycle."""

import cv2


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    """Open a camera and request a resolution when supported."""
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Cannot open camera {index}. Check macOS Camera permission for your terminal, "
            "close other camera apps, or try another VISIONTRACK_CAMERA index."
        )
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return camera
