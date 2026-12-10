# VisionTrack AI — project guide

This guide describes the current face and glasses TP. The older [project context](PROJECT_CONTEXT_VisionTrack_AI.md) records an earlier person-counting plan. The code and this guide describe what the project currently does.

## Goal

Running `python -m app.main` opens a live camera window. The program draws a box around each detected face and labels it **Glasses** or **No glasses**. It also displays approximate application FPS. It does not identify a person or infer gender.

![Architecture and workflow](visiontrack-architecture.png)

Open the [HTML diagram](visiontrack-architecture.html) in a browser for a larger view.

## What happens to one camera frame

1. **Capture:** OpenCV reads a color frame from the webcam.
2. **Find faces:** The OpenCV frontal-face cascade examines a grayscale copy and returns face rectangles.
3. **Prepare each face:** The program crops each face from the original frame and converts OpenCV's BGR color order to RGB.
4. **Classify glasses:** A pretrained `tinyclsnet_v1` model receives each cropped face. Its `predict(..., format="bool")` call returns `True` or `False`.
5. **Draw:** The app displays **Glasses** for `True` or **No glasses** for `False`, draws the face box, and displays smoothed FPS.
6. **Repeat or stop:** The next frame is processed until `q` or `Esc` is pressed. The camera and window are released on exit.

The models load **once at startup**. Students do not need to collect a dataset or train a model to run the app.

## Architecture: where the work happens

| File | Responsibility |
| --- | --- |
| [`app/main.py`](../app/main.py) | Starts the program, runs the camera loop, handles quit and cleanup. |
| [`app/camera.py`](../app/camera.py) | Opens the camera and requests a frame size. |
| [`app/detector.py`](../app/detector.py) | Loads both models, finds faces, prepares crops, and returns glasses labels. |
| [`app/visualizer.py`](../app/visualizer.py) | Draws boxes, labels, and FPS on each frame. |
| [`app/analytics.py`](../app/analytics.py) | Calculates smoothed application FPS. |
| [`config/settings.py`](../config/settings.py) | Reads and validates camera settings. |
| [`tests/test_core.py`](../tests/test_core.py) | Checks core logic without a webcam. |

Everything runs in one local Python process. There is no web server, cloud API, database, or video storage.

## The two pretrained models

**Face detector:** `haarcascade_frontalface_default.xml` is bundled with `opencv-python`. It finds rectangular regions containing frontal faces. It does not classify glasses.

**Glasses classifier:** `GlassesClassifier(kind="anyglasses", size="small", device="cpu")` comes from `glasses-detector==1.0.4`. The selected model is `tinyclsnet_v1`. Its small pretrained weights download on first use. It looks at a cropped face and predicts whether glasses appear to be present. It does not find faces in the full image by itself.

The app asks the classifier for a Boolean result, so it does not display a numeric model score. A label is a prediction and can be wrong.

## Configuration

Follow the installation commands in the [README](../README.md). The supported Python range is 3.12–3.14.

| Environment variable | Default | Meaning |
| --- | --- | --- |
| `VISIONTRACK_CAMERA` | `0` | Camera index; try `1` for a second camera. |
| `VISIONTRACK_WIDTH` | `1280` | Requested capture width in pixels. |
| `VISIONTRACK_HEIGHT` | `720` | Requested capture height in pixels. |

A negative camera index or nonpositive width or height is rejected. Camera hardware may ignore the requested resolution.

## How to verify the project

Run `python -m pytest -q` for camera-free tests. Then check the live application on the target Mac:

1. Confirm the camera preview opens.
2. Show a face with and without glasses, and observe the labels.
3. Try multiple faces, poor light, and a turned face. Note errors rather than treating labels as facts.
4. Confirm FPS appears and record the measured value on that Mac.
5. Press `q`; confirm the window closes and the camera is released.
6. Try an unavailable camera index and read the error message.

Automated tests cannot measure live-camera accuracy or FPS. Those depend on the webcam, lighting, number of faces, and computer.

## Limits and responsible use

The face cascade may miss side views, small faces, or faces in poor lighting. Glasses classification can fail with reflections, sunglasses, hair, blur, or partial occlusion. Frames are processed locally and are not saved or uploaded. Use the camera with permission and notice. This TP is for learning, not safety, security, or personal decisions.
