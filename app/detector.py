"""Detect faces and classify the visible presence of glasses."""

from dataclasses import dataclass

import cv2


@dataclass(frozen=True)
class FaceResult:
    x: int
    y: int
    width: int
    height: int
    glasses: str


class FaceDetector:
    """Load face and glasses models once, then process camera frames."""

    def __init__(self) -> None:
        from glasses_detector import GlassesClassifier

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.face_model = cv2.CascadeClassifier(cascade_path)
        if self.face_model.empty():
            raise RuntimeError(f"Could not load OpenCV face model: {cascade_path}")
        try:
            self.glasses_model = GlassesClassifier(kind="anyglasses", size="small", device="cpu")
        except Exception as exc:
            raise RuntimeError(
                f"Could not load glasses model: {exc}. Check internet access for the first weights download."
            ) from exc

    def detect(self, frame) -> list[FaceResult]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_model.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        results = []
        for x, y, width, height in faces:
            crop = frame[y:y + height, x:x + width]
            if crop.size == 0:
                continue
            rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            try:
                present = self.glasses_model.predict(rgb_crop, format="bool")
            except Exception as exc:
                raise RuntimeError(f"Glasses classification failed: {exc}") from exc
            results.append(FaceResult(int(x), int(y), int(width), int(height),
                                      "Glasses" if present else "No glasses"))
        return results
