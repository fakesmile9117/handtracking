"""
Configuration module for Hand Gesture Mouse Control.

All tunable constants, thresholds, and UI settings are centralized here.
Modify these values to adjust sensitivity, appearance, and behavior.
"""

from __future__ import annotations

import cv2

# =============================================================================
# Camera Settings
# =============================================================================
CAMERA_INDEX: int = 0
CAMERA_WIDTH: int = 1280
CAMERA_HEIGHT: int = 720
CAMERA_FPS: int = 30

# =============================================================================
# MediaPipe Hands Settings
# =============================================================================
MAX_NUM_HANDS: int = 1
DETECTION_CONFIDENCE: float = 0.7
TRACKING_CONFIDENCE: float = 0.7

# =============================================================================
# Gesture Thresholds
# =============================================================================
# Maximum pixel distance between two fingertips to register a "pinch"
PINCH_DISTANCE_THRESHOLD: float = 40.0

# Seconds the thumb+index pinch must be held before drag activates
DRAG_HOLD_TIME: float = 0.5

# Scroll lines per frame when scroll gesture is active
SCROLL_SPEED: int = 3

# Maximum seconds between two taps for a double-click
DOUBLE_CLICK_INTERVAL: float = 0.3

# =============================================================================
# Cooldowns (seconds) — prevent repeated action triggers
# =============================================================================
CLICK_COOLDOWN: float = 0.3
SCROLL_COOLDOWN: float = 0.1
SCREENSHOT_COOLDOWN: float = 2.0
TOGGLE_COOLDOWN: float = 1.0

# =============================================================================
# Cursor Smoothing
# =============================================================================
# Moving-average window size (frames). Higher = smoother but more lag.
SMOOTHING_WINDOW: int = 5

# Sensitivity multiplier for cursor movement (1.0 = linear mapping)
SENSITIVITY: float = 1.0

# =============================================================================
# UI Settings
# =============================================================================
SHOW_LANDMARKS: bool = True
SHOW_FPS: bool = True
SHOW_GESTURE_LABEL: bool = True
SHOW_BBOX: bool = True
DARK_THEME: bool = True

# Colors (BGR for OpenCV)
COLOR_LANDMARK: tuple[int, int, int] = (0, 255, 0)
COLOR_CONNECTION: tuple[int, int, int] = (255, 255, 255)
COLOR_BBOX: tuple[int, int, int] = (0, 200, 255)
COLOR_FPS: tuple[int, int, int] = (0, 255, 0)
COLOR_GESTURE: tuple[int, int, int] = (255, 255, 0)
COLOR_PAUSED: tuple[int, int, int] = (0, 0, 255)
COLOR_CURSOR_REGION: tuple[int, int, int] = (200, 200, 200)
COLOR_BG_OVERLAY: tuple[int, int, int] = (30, 30, 30)

# Font settings
FONT: int = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE: float = 0.7
FONT_THICKNESS: int = 2

# =============================================================================
# Screenshot Settings
# =============================================================================
SCREENSHOT_DIR: str = "screenshots"

# =============================================================================
# Exit key (ASCII for 'q')
# =============================================================================
EXIT_KEY: int = ord("q")
