# Hand Gesture Mouse Control

Control your computer mouse using hand gestures captured from a webcam. Built with OpenCV, MediaPipe, and PyAutoGUI.

## Features

| Gesture | Action |
|---|---|
| Index finger up | Move cursor |
| Thumb + Index pinch (quick) | Left click |
| Thumb + Middle pinch | Right click |
| Index + Middle pinch | Double click |
| Hold Thumb + Index pinch | Drag & drop |
| Index + Middle up | Scroll up |
| Index + Middle + Ring up | Scroll down |
| All 5 fingers open | Screenshot |
| Closed fist | Pause control |
| Open palm (while paused) | Resume control |

## Installation

```bash
pip install -r requirements.txt
```

**Requirements:** Python 3.11+, a working webcam.

## Usage

```bash
python main.py
```

- A camera window will open showing your hand landmarks
- Move your index finger to control the cursor
- Perform gestures to click, scroll, drag, etc.
- Press `q` in the video window to quit
- Move your mouse to a screen corner to emergency stop (pyautogui fail-safe)

## Configuration

All thresholds and settings are in `config.py`:

- **`PINCH_DISTANCE_THRESHOLD`** — Pinch sensitivity (lower = stricter)
- **`DRAG_HOLD_TIME`** — Seconds to hold before drag activates
- **`SCROLL_SPEED`** — Lines per scroll frame
- **`SMOOTHING_WINDOW`** — Cursor smoothing (higher = smoother but laggier)
- **`DETECTION_CONFIDENCE`** — MediaPipe detection threshold

## Project Structure

```
main.py              # Application entry point
hand_tracker.py      # MediaPipe hand detection
gesture_detector.py  # Gesture recognition logic
mouse_controller.py  # Mouse action execution
utils.py             # Utility functions
config.py            # All settings
requirements.txt     # Dependencies
```

## Troubleshooting

- **Camera not found:** Change `CAMERA_INDEX` in `config.py`
- **Gestures not detected:** Improve lighting, keep hand 30-60cm from camera
- **Cursor too jittery:** Increase `SMOOTHING_WINDOW` in `config.py`
- **Accidental clicks:** Increase `CLICK_COOLDOWN` in `config.py`
