"""Run the local person-detection camera preview."""

import sys
import time

from app.analytics import FPSMeter
from config.settings import Settings


def select_device() -> str:
    """Prefer Apple acceleration when available, otherwise use CPU."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def main() -> int:
    camera = None
    try:
        import cv2

        from app.camera import open_camera
        from app.detector import PersonDetector
        from app.visualizer import draw_frame

        settings = Settings.from_environment()
        device = select_device()
        print(f"Model: {settings.model_name} | device: {device}")
        detector = PersonDetector(settings.model_name, device)
        camera = open_camera(settings.camera_index, settings.frame_width, settings.frame_height)
        fps_meter = FPSMeter()
        failures = 0
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                failures += 1
                if failures >= 10:
                    raise RuntimeError("Camera stopped supplying frames. Check its connection and permissions.")
                continue
            failures = 0
            detections = detector.detect(frame, settings.confidence_threshold, settings.image_size)
            fps = fps_meter.update(time.perf_counter())
            draw_frame(frame, detections, fps)
            cv2.imshow("VisionTrack AI (q or Esc to quit)", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        return 0
    except KeyboardInterrupt:
        return 0
    except (ValueError, RuntimeError, ImportError) as exc:
        print(f"VisionTrack AI: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
        try:
            import cv2
            cv2.destroyAllWindows()
        except ImportError:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
