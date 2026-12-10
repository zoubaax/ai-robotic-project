# VisionTrack AI

A beginner-friendly Python TP that detects **people currently visible** in a local webcam feed. It draws a box and confidence score for each detected person, plus the visible-person count and approximate application FPS. The count is per frame, not a count of unique visitors.

## How it works

`Camera → OpenCV frames → pretrained YOLO → person detections → boxes, count and FPS → preview window`

The model loads once at startup. Frames stay on this computer; the app does not save or upload them.

## Requirements and setup (macOS)

Use Python **3.11–3.14**. PyTorch's macOS install guidance currently recommends this range; Python 3.15 may lack compatible wheels. You need a webcam and a desktop session for the OpenCV window. On first use, the model weights are downloaded automatically by Ultralytics, so internet access is required then.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m app.main
```

If your supported Python executable has another name, use it in the first command. The default model is the small, pretrained `yolo11n.pt` detection model. Its weights are cached by Ultralytics and are not committed to this repository. The app uses Apple MPS when available and switches to CPU if MPS inference fails; otherwise it uses CPU. It prints the chosen device at startup.

Allow camera access for your terminal in **System Settings → Privacy & Security → Camera**. Close apps that may be using the webcam. Press **q** or **Esc** in the preview window to quit.

## Configuration

Set environment variables before running, for example:

```bash
VISIONTRACK_CAMERA=1 VISIONTRACK_CONFIDENCE=0.55 VISIONTRACK_IMAGE_SIZE=480 python -m app.main
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `VISIONTRACK_CAMERA` | `0` | Camera index; try another if the default fails |
| `VISIONTRACK_WIDTH` | `1280` | Requested capture width |
| `VISIONTRACK_HEIGHT` | `720` | Requested capture height |
| `VISIONTRACK_MODEL` | `yolo11n.pt` | Official model name or path to local compatible weights |
| `VISIONTRACK_CONFIDENCE` | `0.40` | Minimum displayed detection confidence, greater than 0 and at most 1 |
| `VISIONTRACK_IMAGE_SIZE` | `640` | Inference image size, at least 32 |

Camera hardware may ignore the requested resolution. Confidence scores are model scores, not calibrated probabilities.

## Testing and limitations

Run camera-free unit tests with `python -m pytest`. For a manual test, check that a person gets a box, other objects are not counted, the count changes as people enter or leave, FPS appears, and quitting releases the camera. Test an unavailable camera index too.

FPS is the approximate speed of the application loop on your machine. Lighting, distance, occlusion, camera angle and motion blur can cause missed or false detections. Measure performance on the target Mac; smaller image sizes may improve speed at the cost of detection quality. Use the camera with permission and notice. This prototype is not for safety or security decisions.

Tracking, entry/exit counts, analytics and a web dashboard are later phases. The app does not infer identity, gender, age or other personal attributes.
