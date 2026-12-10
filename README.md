# VisionTrack AI — face and glasses detection

VisionTrack AI is a local Python project for a computer vision TP. It opens a webcam, finds faces, and labels each one **Glasses** or **No glasses**. The preview also shows approximate FPS (frames processed per second). It does not count or identify people.

![Project workflow](docs/visiontrack-architecture.png)

Read the [project guide](docs/PROJECT_GUIDE.md) to understand the code and the [HTML architecture diagram](docs/visiontrack-architecture.html) for a larger view.

## 1. Before you start

You need macOS, a webcam, a desktop session, and Python **3.12, 3.13, or 3.14**. Check your version:

```bash
python3 --version
```

If Python is missing, install a supported version from [python.org](https://www.python.org/downloads/) and reopen Terminal. You need internet access to install the packages and download the pretrained glasses model the first time. The application runs locally after that.

## 2. Download the project

```bash
git clone https://github.com/zoubaax/ai-robotic-project.git
cd ai-robotic-project
```

If you downloaded a ZIP, extract it and open Terminal in that folder. Check that `requirements.txt` and `app/` are present. Enter these commands in Terminal, not at a Python `>>>` prompt.

## 3. Install packages

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If your supported Python is named `python3.12` or `python3.13`, use that name in the first command. The virtual environment keeps this project's packages separate from other projects. Activate it again with `source .venv/bin/activate` whenever you open a new Terminal window.

## 4. Run the app

```bash
python -m app.main
```

The first run may download the classifier's pretrained weights. You do **not** need a dataset or model training to use the app. macOS may ask for camera permission. Allow your Terminal app in **System Settings → Privacy & Security → Camera**, then restart the program if needed.

Face the camera in good light. A green box should appear around a detected face with **Glasses** or **No glasses** above it. The upper-left corner shows FPS. Press **q** or **Esc** while the preview window is focused to quit.

## Camera options

Camera index `0` is the default. To try a second camera:

```bash
VISIONTRACK_CAMERA=1 python -m app.main
```

To request a smaller frame:

```bash
VISIONTRACK_WIDTH=640 VISIONTRACK_HEIGHT=480 python -m app.main
```

The defaults are 1280 × 720. The camera may ignore a requested size. These settings apply only to the command where you write them.

## Tests

```bash
python -m pytest -q
```

The automated tests do not need a webcam. They check the face-to-label pipeline, FPS calculation, and an invalid camera setting. For a live check, try faces with and without glasses, multiple faces, poor lighting, and a turned head.

## Troubleshooting

| Problem | What to try |
| --- | --- |
| `python3.14: command not found` | Install Python 3.12–3.14, or use a supported version already installed in step 3. |
| `No module named cv2` or `glasses_detector` | Activate `.venv` and run `python -m pip install -r requirements.txt` again. |
| Camera does not open | Allow Terminal camera access, close other camera apps, or try `VISIONTRACK_CAMERA=1`. |
| Model weights fail to download | Check internet access and try again. |
| No face box appears | Face the camera, improve lighting, and move closer. Side views may be missed. |
| Glasses label is wrong | Try better light and a clearer view of the eyes. Blur and reflections affect predictions. |
| Window does not appear | Run in a local desktop session; OpenCV needs a graphical display. |

The project uses pretrained OpenCV and TinyClsNet models. Frames are processed locally and are not saved or uploaded. Predictions can be wrong, and FPS depends on the machine. Use the camera with permission. This is a teaching prototype, not a system for important decisions.
