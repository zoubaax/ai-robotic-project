# VisionTrack AI --- Project Context for Codex

> **Scope update (2026-12-10):** The student TP now focuses on face detection
> and visible glasses/no-glasses classification, with approximate FPS. The
> previous person-detection and per-frame counting MVP below is retained as
> historical context. For the current implementation, read
> [PROJECT_GUIDE.md](PROJECT_GUIDE.md); for setup, read [README.md](../README.md).
> Gender inference from faces remains excluded.

> Source of truth for the initial implementation. Read this document
> before changing the repository. Build incrementally, explain important
> decisions, and do not expand scope without approval.

## 1. Project overview

**Name:** VisionTrack AI\
**Type:** Real-time computer vision / deep-learning application\
**Initial target:** Beginner-friendly local prototype\
**Primary goal:** Detect people in a live camera feed, draw bounding
boxes, and display the current count and approximate processing FPS.

The first version demonstrates this pipeline:

1.  Capture frames from a camera.
2.  Run a pretrained object-detection model on each frame.
3.  Keep only detections belonging to the `person` class.
4.  Draw bounding boxes and confidence scores.
5.  Display the number of people currently visible.
6.  Display approximate FPS.

Build a working Python application first. Multi-object tracking,
entry/exit counting, analytics, FastAPI, and a React dashboard are later
phases.

## 2. Scope

### MVP --- implement now

-   Local camera input; default to the MacBook built-in webcam.
-   Configurable camera index.
-   OpenCV frame capture and display.
-   Pretrained YOLO inference.
-   Filter detections to the person class only.
-   Draw bounding boxes and confidence labels.
-   Display current visible-person count.
-   Display measured, smoothed FPS.
-   Configurable confidence threshold, inference image size, and model
    identifier/path.
-   Graceful handling of camera, model-loading, and inference errors.
-   Clear setup instructions and reproducible run command.

### Phase 2 --- only after MVP approval

-   ByteTrack or another compatible multi-object tracker.
-   Temporary tracking IDs.
-   Movement trajectories.
-   Configurable virtual counting line/region.
-   Entry and exit counts.

### Phase 3 --- future enhancements

-   FastAPI service.
-   React + Tailwind dashboard.
-   Live stream and analytics visualization.
-   Aggregate historical statistics.
-   Configurable detection zones and export.

Do not implement future phases preemptively.

### Explicit exclusions

-   Do not infer whether someone is a man or woman from appearance.
    Gender identity cannot be reliably determined from a camera image.
-   Do not infer ethnicity, age, emotion, health, or other sensitive
    personal attributes.
-   No face recognition, person re-identification, or identity tracking.
-   Do not store footage or images by default.
-   Do not upload frames to external services.
-   Do not present confidence scores as calibrated probabilities.
-   Do not describe this prototype as suitable for security-critical or
    safety-critical decisions.

The system detects the visual class `person`; it does not determine
identity or personal attributes.

## 3. User and environment

-   The developer is a beginner in practical computer vision and deep
    learning.
-   Explain concepts and implementation choices in accessible language.
-   Initial development environment: macOS on an Apple Silicon MacBook.
-   Initial camera: built-in webcam. Allow another camera through
    configuration.
-   Initial inference runs locally, not in the cloud.
-   Support CPU inference as a reliable fallback. Use Apple Silicon
    acceleration only if supported by the installed runtime.
-   Detect runtime capabilities; do not assume a particular camera
    index, accelerator, or model runtime is available.
-   Do not promise an FPS target before measuring on the actual machine.

## 4. Recommended technology

  -----------------------------------------------------------------------
  Area                    Technology              Responsibility
  ----------------------- ----------------------- -----------------------
  Language                Python 3                Main application

  Camera/image processing OpenCV                  Capture, display,
                                                  drawing

  Detection               Ultralytics YOLO        Pretrained object
                                                  detection

  Runtime                 PyTorch via YOLO        Model inference
                          package                 

  Configuration           Python settings module; Runtime settings
                          optional environment    
                          overrides               

  Tests                   pytest                  Unit and smoke tests

  Version control         Git                     Source management
  -----------------------------------------------------------------------

Choose compatible, stable package versions and verify the APIs before
coding. Start with a small pretrained YOLO model variant suitable for
laptop inference. Verify that its class mapping includes `person` (COCO
class ID 0 only when using the standard COCO mapping). Do not train from
scratch.

Make the model identifier or local weights path configurable. Do not
invent a filename or download URL. Document whether the model library
downloads weights automatically. If model loading fails, show an
actionable error and exit cleanly.

Use automatic/documented device selection where reliable, with CPU
fallback. Print the selected device at startup. MPS acceleration may be
used if the installed PyTorch build supports it, but it must not be
mandatory.

## 5. Architecture

### MVP data flow

``` text
Camera
  |
OpenCV frame capture
  |
Frame preparation
  |
Pretrained YOLO inference
  |
Filter class == person
  |
Count current detections
  |
Visualization: boxes + confidence + count + FPS
  |
OpenCV display window
```

### Module responsibilities

-   `camera.py`: open camera, read frames, release resources.
-   `detector.py`: load model once, run inference, filter person
    detections, normalize results.
-   `visualizer.py`: draw boxes, labels, count, and FPS.
-   `analytics.py`: simple per-frame count and FPS calculations.
-   `main.py`: orchestrate the application loop and shutdown.
-   `config/settings.py`: validated configuration defaults and optional
    environment overrides.

Do not expose YOLO-specific result objects throughout the whole
application. Convert outputs into a small internal representation, such
as a `Detection` dataclass:

-   `class_id: int`
-   `class_name: str`
-   `confidence: float`
-   `x1, y1, x2, y2: float` (pixel coordinates)

Use type hints and useful docstrings. Avoid unnecessary abstractions and
complex design patterns.

## 6. Suggested repository structure

Inspect the repository first. If it already exists, preserve useful work
and adapt it rather than overwriting it.

``` text
visiontrack-ai/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── camera.py
│   ├── detector.py
│   ├── visualizer.py
│   └── analytics.py
├── config/
│   ├── __init__.py
│   └── settings.py
├── tests/
│   ├── __init__.py
│   ├── test_analytics.py
│   └── test_detection_helpers.py
├── models/
│   └── README.md
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── PROJECT_CONTEXT.md
```

Do not create empty modules solely to match the tree. Create modules as
they are implemented.

## 7. Functional requirements

### FR-01: Camera initialization

-   Open the configured camera index (default `0`).
-   Verify that the camera opened.
-   On failure, explain how to check macOS camera permissions, close
    other camera applications, or try another index.
-   Optionally request a frame width/height, but handle unsupported
    resolutions gracefully.
-   Always release the camera.

### FR-02: Frame capture

-   Read frames continuously.
-   Handle failed or empty frames without crashing.
-   Keep capture and inference logic straightforward. Do not add
    multithreading until measurement shows it is necessary.

### FR-03: Person detection

-   Load the pretrained model once at startup, never once per frame.
-   Run inference on each processed frame.
-   Filter to the `person` class only.
-   Initial configurable confidence threshold: `0.40`; validate and
    allow adjustment.
-   Configurable inference image size.
-   Handle missing or invalid weights with a helpful error.

### FR-04: Visualization

Draw for each frame:

-   Bounding box around each detected person.
-   Label such as `Person 0.87`.
-   Current visible-person count.
-   Approximate FPS.

Keep drawing readable and uncluttered. Make drawing helpers testable
where practical.

### FR-05: FPS

-   Calculate FPS from elapsed wall-clock time.
-   Use a rolling or smoothed estimate to reduce flicker.
-   Describe it as approximate application processing/display FPS, not a
    guaranteed camera frame rate.
-   Avoid division by zero.

### FR-06: Controls

-   `q` or `Esc` quits cleanly.
-   Do not add undocumented controls. Confidence adjustment can
    initially be done through configuration.

### FR-07: Cleanup and errors

-   Release `VideoCapture`.
-   Destroy OpenCV windows.
-   Handle `KeyboardInterrupt`.
-   Use `finally` or an equivalent cleanup mechanism.
-   Do not swallow exceptions silently; show actionable errors and
    useful diagnostics.

## 8. Configuration

Provide sensible defaults in `config/settings.py`, optionally with
environment-variable overrides.

Suggested values:

``` python
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MODEL_NAME = "<choose a real supported small pretrained YOLO model>"
CONFIDENCE_THRESHOLD = 0.40
IMAGE_SIZE = 640
SHOW_FPS = True
SHOW_CONFIDENCE = True
```

The model value above is deliberately a placeholder for this
specification. Replace it with a verified, supported model identifier
before implementation; do not leave the placeholder in executable code.

If using `.env`, provide `.env.example` and load it explicitly. Avoid
adding dependencies for trivial configuration.

## 9. Installation and execution

The README must include:

1.  Project overview and MVP features.
2.  Architecture/data-flow explanation.
3.  Prerequisites and supported Python version.
4.  Virtual environment setup on macOS.
5.  Dependency installation.
6.  First run and model-weight download behavior.
7.  macOS camera permission guidance.
8.  How to change camera index, threshold, image size, and model.
9.  How to quit.
10. Known limitations and future roadmap.

Suggested macOS commands (adjust the final run command to the
implemented package layout):

``` bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m app.main
```

Add `.gitignore` entries for `.venv/`, `__pycache__/`, `.pytest_cache/`,
`.DS_Store`, `.env`, generated logs/temp outputs, and downloaded model
weights unless intentionally versioned. Do not commit large weights by
default.

## 10. Testing and validation

The application must be testable without a physical camera.

### Unit tests

Test pure/helper logic:

-   Filtering detections to the person class.
-   Counting detections.
-   FPS calculation, including zero/near-zero elapsed time.
-   Bounding-box coordinate clipping/normalization if implemented.

Mock camera and model dependencies where needed. Unit tests must not
require a webcam.

### Manual smoke test

When camera hardware is available, verify:

1.  Startup reports model and selected device.
2.  Camera preview opens.
3.  A person receives a bounding box.
4.  Non-person objects are not counted.
5.  Counter changes as people enter/leave the frame.
6.  FPS is measured and visible.
7.  `q` exits and releases resources.
8.  An unavailable camera produces an actionable error.

Test ordinary variations in lighting, distance, partial occlusion,
motion blur, and multiple people. Report limitations honestly.

### Performance

Measure FPS on the actual target machine. If useful, compare more than
one inference size/model size. Explain the trade-off: smaller models and
inference sizes may improve speed but reduce detection quality. Never
invent performance figures.

## 11. Privacy and responsible use

-   Process frames locally by default.
-   Do not save frames or video.
-   Do not send camera data to external APIs.
-   Do not implement face recognition, person re-identification, or
    sensitive-attribute inference.
-   Use cameras only with appropriate permission and notice.
-   Prefer aggregate counts if analytics are added later.
-   Document that detection may fail due to lighting, occlusion, camera
    angle, motion blur, and model limitations.

## 12. Coding standards

-   Write readable, beginner-friendly Python.
-   Use type hints for core data structures and public functions.
-   Keep functions focused and reasonably short.
-   Use meaningful names.
-   Comment on why something is done, not every line.
-   Avoid unnecessary classes, dependencies, and design patterns.
-   Avoid global mutable state.
-   Separate configuration from processing logic.
-   Do not hard-code machine-specific absolute paths.
-   Do not silently change the agreed scope.
-   Never claim an unexecuted test passed.

## 13. Codex implementation milestones

Work in small milestones. After each milestone, report changed files,
commands run, test results, and limitations.

### Milestone 0 --- Inspect and plan

-   Inspect current directory, repository, existing files, Python
    version, package manager, and Git status.
-   Preserve existing work.
-   Report a short plan before major edits.

### Milestone 1 --- Foundation

-   Create/adapt project structure.
-   Add dependencies, `.gitignore`, settings, and README.
-   Add a minimal entry point.
-   Verify imports and setup instructions.

### Milestone 2 --- Camera

-   Implement camera initialization and frame capture.
-   Display raw frames.
-   Implement clean shutdown and actionable errors.
-   Test if camera hardware and permissions are available.

### Milestone 3 --- YOLO person detection

-   Load the selected small pretrained model once.
-   Run inference on frames.
-   Filter person detections.
-   Convert model output into the internal `Detection` representation.
-   Draw boxes, confidence labels, and count.

### Milestone 4 --- FPS and quality

-   Add smoothed FPS.
-   Make threshold and image size configurable.
-   Add tests for pure helper functions.
-   Test and document actual performance.

### Milestone 5 --- Documentation and handoff

-   Complete README with exact working commands.
-   Document limitations and next steps.
-   Run tests and import/static checks.
-   Provide a concise completion report.

**Stop after Milestone 5.** Do not begin tracking, FastAPI, or React
until the user approves the MVP.

## 14. Future architecture (reference only)

Once the MVP is stable, the future pipeline may become:

``` text
Camera -> OpenCV -> YOLO person detection -> ByteTrack
       -> Temporary track IDs -> Zone/line analytics
       -> FastAPI -> React + Tailwind dashboard
```

Illustrative future API payload (not required in the MVP):

``` json
{
  "timestamp": "ISO-8601 timestamp",
  "people_count": 3,
  "fps": 24.5,
  "detections": [
    {
      "track_id": 12,
      "class_name": "person",
      "confidence": 0.91,
      "bbox": [120, 80, 260, 430]
    }
  ]
}
```

This schema is illustrative only. Do not implement API endpoints or
tracking IDs in the first version.

## 15. Definition of done

-   [ ] Repository structure is clean and documented.
-   [ ] Environment installs using README instructions.
-   [ ] Application starts with the documented command.
-   [ ] Camera opens or fails with an actionable error.
-   [ ] Pretrained model loads successfully.
-   [ ] Only person detections are displayed and counted.
-   [ ] Bounding boxes and confidence labels are visible.
-   [ ] Current person count is visible.
-   [ ] FPS is measured and visible.
-   [ ] `q` exits cleanly.
-   [ ] Camera and display resources are released.
-   [ ] Unit tests for pure helper logic pass.
-   [ ] README documents limitations and privacy boundaries.
-   [ ] No gender inference, face recognition, identity tracking, or
    video upload is included.

## 16. Instructions to the Codex agent

You are the engineering agent implementing VisionTrack AI.

1.  Read this document fully before coding.
2.  Inspect the repository before making changes.
3.  Treat this document as the agreed product scope.
4.  Work milestone by milestone; do not build the entire roadmap at
    once.
5.  Prefer a small working implementation over speculative abstractions.
6.  Explain important choices in beginner-friendly language.
7.  Verify package APIs and model compatibility instead of guessing.
8.  Run tests and report actual results.
9.  If hardware or platform capabilities are unavailable, explain the
    limitation and provide a fallback.
10. Ask before expanding scope or introducing a major dependency.
11. Never claim that an unexecuted test passed.
12. Finish with exact setup/run commands and a summary of what works.

**First action:** inspect the current repository, report what is already
present, and propose the smallest safe set of changes to deliver
Milestone 1. Do not begin Phase 2 or Phase 3.
