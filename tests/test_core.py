"""Tests for logic that does not require a camera or model weights."""

from types import SimpleNamespace

import pytest

from app.analytics import FPSMeter, count_people
from app.detector import extract_people, person_class_id
from config.settings import Settings


class Values:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


def test_person_filter_and_count():
    result = SimpleNamespace(boxes=SimpleNamespace(
        cls=Values([0, 2, 0]),
        conf=Values([0.9, 0.8, 0.2]),
        xyxy=Values([[1, 2, 30, 40], [3, 4, 50, 60], [5, 6, 70, 80]]),
    ))
    people = extract_people(result, 0, 0.4)
    assert count_people(people) == 1
    assert people[0].x2 == 30


def test_person_class_mapping():
    assert person_class_id({5: "person", 0: "cat"}) == 5
    with pytest.raises(ValueError, match="person"):
        person_class_id({0: "cat"})


def test_fps_smoothing_and_zero_elapsed():
    meter = FPSMeter(window=2)
    assert meter.update(1.0) == 0
    assert meter.update(1.0) == 0
    assert meter.update(1.5) == 2
    assert meter.update(2.5) == pytest.approx(2 / 1.5)
    assert meter.update(3.0) == pytest.approx(2 / 1.5)


def test_invalid_configuration(monkeypatch):
    monkeypatch.setenv("VISIONTRACK_CONFIDENCE", "1.2")
    with pytest.raises(ValueError, match="CONFIDENCE"):
        Settings.from_environment()
