"""Convert YOLO output to application-owned person detections."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


def person_class_id(names: dict[int, str] | list[str]) -> int:
    """Find the model's person class without assuming a fixed numeric ID."""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for class_id, name in items:
        if name.lower() == "person":
            return int(class_id)
    raise ValueError("The selected model has no 'person' class; choose a detection model trained on people.")


def extract_people(result: object, person_id: int, threshold: float) -> list[Detection]:
    """Keep only person boxes above the configured confidence threshold."""
    boxes = result.boxes
    if boxes is None:
        return []
    people = []
    for class_id, confidence, coords in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
        if int(class_id) == person_id and confidence >= threshold:
            people.append(Detection(person_id, "person", float(confidence), *map(float, coords)))
    return people


class PersonDetector:
    """Load YOLO once and run it on individual OpenCV frames."""

    def __init__(self, model_name: str, device: str) -> None:
        from ultralytics import YOLO

        try:
            self.model = YOLO(model_name)
            self.person_id = person_class_id(self.model.names)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load model {model_name!r}: {exc}. Check the model name/path and internet access "
                "for the first automatic weights download."
            ) from exc
        self.device = device

    def detect(self, frame: object, threshold: float, image_size: int) -> list[Detection]:
        try:
            result = self._predict(frame, threshold, image_size)
        except Exception as exc:
            if self.device == "mps":
                print(f"MPS inference failed ({exc}); switching to CPU.")
                self.device = "cpu"
                try:
                    result = self._predict(frame, threshold, image_size)
                except Exception as cpu_exc:
                    raise RuntimeError(f"Model inference failed on CPU: {cpu_exc}") from cpu_exc
            else:
                raise RuntimeError(f"Model inference failed on {self.device}: {exc}") from exc
        return extract_people(result, self.person_id, threshold)

    def _predict(self, frame: object, threshold: float, image_size: int):
        return self.model.predict(
            source=frame, conf=threshold, imgsz=image_size,
            classes=[self.person_id], device=self.device, verbose=False,
        )[0]
