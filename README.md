# VisionTrack AI: faces and glasses TP

This beginner-friendly Python project opens a local webcam, detects faces, draws a box around each face, and labels whether glasses appear to be present. It also displays approximate application FPS. It does not count people or identify anyone.

`Camera → OpenCV face detector → cropped face → glasses classifier → preview`

## Architecture diagram

![VisionTrack AI face and glasses workflow](docs/visiontrack-architecture.png)

Open the [interactive HTML diagram](docs/visiontrack-architecture.html) for a larger view. Read it left to right: the webcam provides a frame, OpenCV locates a face, the app crops that face and converts it to RGB, TinyClsNet predicts glasses present or absent, and OpenCV draws the label and FPS in the preview window. The classifier is pretrained; this project does not train it.

The face detector is OpenCV's bundled frontal-face cascade. The glasses classifier is a small pretrained model from `glasses-detector`. Models load once at startup. Frames stay on the computer and are not saved or uploaded. The glasses model's weights download automatically on first use, so internet access is needed then.

## Run on macOS

Use Python 3.12–3.14, a webcam, and a desktop session:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.main
```

If your supported Python has another executable name, use it in the first command. Allow your terminal access in **System Settings → Privacy & Security → Camera**. Close other apps using the webcam. Press **q** or **Esc** to quit.

Optional camera settings:

```bash
VISIONTRACK_CAMERA=1 VISIONTRACK_WIDTH=640 VISIONTRACK_HEIGHT=480 python -m app.main
```

The default camera index is `0`, requested width is `1280`, and requested height is `720`. Some cameras ignore resolution requests.

## Test and limitations

Run unit tests without a webcam using `python -m pytest`. For a manual check, try one face with and without glasses, multiple faces, poor lighting, and a turned head. Then check that `q` releases the camera and an unavailable camera index gives a helpful error.

The frontal-face cascade can miss side views, small faces, and faces in poor light. The glasses label may be wrong, especially with reflections, hair, low resolution, sunglasses, or occlusion. FPS depends on the actual machine and number of faces. This is a learning prototype, not a basis for important decisions. Use the camera with permission and notice.

The project does not infer gender identity or other personal attributes from a face.
