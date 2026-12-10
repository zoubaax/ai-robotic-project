"""Camera-free tests for the face and glasses pipeline."""

import numpy as np
import pytest

from app.analytics import FPSMeter
from app.detector import FaceDetector
from config.settings import Settings


class FakeFaceModel:
    def detectMultiScale(self, gray, **kwargs):
        return [(5, 10, 80, 80)]


class FakeGlassesModel:
    def predict(self, image, format):
        assert image.shape == (80, 80, 3)
        assert format == "bool"
        return True


def test_face_result_and_glasses_label():
    detector = FaceDetector.__new__(FaceDetector)
    detector.face_model = FakeFaceModel()
    detector.glasses_model = FakeGlassesModel()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    faces = detector.detect(frame)
    assert len(faces) == 1
    assert faces[0].glasses == "Glasses"
    assert faces[0].x == 5


def test_fps_smoothing_and_zero_elapsed():
    meter = FPSMeter(window=2)
    assert meter.update(1.0) == 0
    assert meter.update(1.0) == 0
    assert meter.update(1.5) == 2
    assert meter.update(2.5) == pytest.approx(2 / 1.5)


def test_invalid_camera_index(monkeypatch):
    monkeypatch.setenv("VISIONTRACK_CAMERA", "-1")
    with pytest.raises(ValueError, match="CAMERA"):
        Settings.from_environment()
