"""
Utility functions for Hand Gesture Mouse Control.

Provides distance calculation, cursor smoothing, FPS tracking,
and screen resolution detection.
"""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Optional

import numpy as np
import pyautogui

from config import SMOOTHING_WINDOW


# =============================================================================
# Distance Calculation
# =============================================================================

def calculate_distance(p1: tuple[float, float], p2: tuple[float, float]) -> float:
    """Return Euclidean distance between two 2D points."""
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


# =============================================================================
# Cursor Smoothing (Moving Average)
# =============================================================================

class SmoothingFilter:
    """Moving-average filter that smooths cursor coordinates over N frames."""

    def __init__(self, window_size: int = SMOOTHING_WINDOW) -> None:
        self._window_size: int = window_size
        self._x_buffer: deque[float] = deque(maxlen=window_size)
        self._y_buffer: deque[float] = deque(maxlen=window_size)

    def update(self, x: float, y: float) -> tuple[float, float]:
        """Add a new sample and return the smoothed (x, y)."""
        self._x_buffer.append(x)
        self._y_buffer.append(y)
        avg_x = sum(self._x_buffer) / len(self._x_buffer)
        avg_y = sum(self._y_buffer) / len(self._y_buffer)
        return avg_x, avg_y

    def reset(self) -> None:
        """Clear the smoothing buffers."""
        self._x_buffer.clear()
        self._y_buffer.clear()


# =============================================================================
# FPS Counter
# =============================================================================

class FPSCounter:
    """Tracks frames-per-second using a rolling window."""

    def __init__(self, window: int = 30) -> None:
        self._window: int = window
        self._timestamps: deque[float] = deque(maxlen=window)
        self._fps: float = 0.0

    def tick(self) -> None:
        """Record the current timestamp (call once per frame)."""
        self._timestamps.append(time.perf_counter())
        if len(self._timestamps) >= 2:
            elapsed = self._timestamps[-1] - self._timestamps[0]
            if elapsed > 0:
                self._fps = (len(self._timestamps) - 1) / elapsed

    @property
    def fps(self) -> float:
        """Current FPS estimate."""
        return self._fps


# =============================================================================
# Screen Resolution
# =============================================================================

def get_screen_resolution() -> tuple[int, int]:
    """
    Detect the primary monitor resolution.

    Uses screeninfo for accurate multi-monitor support, falls back
    to pyautogui.size() if screeninfo is unavailable.
    """
    try:
        from screeninfo import get_monitors
        monitors = get_monitors()
        if monitors:
            primary = monitors[0]
            return primary.width, primary.height
    except Exception:
        pass

    # Fallback to pyautogui
    size = pyautogui.size()
    return size.width, size.height


# =============================================================================
# Coordinate Mapping
# =============================================================================

def map_to_screen(
    hand_x: float,
    hand_y: float,
    cam_width: int,
    cam_height: int,
    screen_width: int,
    screen_height: int,
    sensitivity: float = 1.0,
) -> tuple[int, int]:
    """
    Map normalized hand coordinates (0-1) to screen pixel coordinates.

    The camera frame is mirrored, so hand_x is already inverted before
    this call. Coordinates are clamped to screen bounds.
    """
    # Apply sensitivity curve (non-linear response near edges)
    mapped_x = hand_x * screen_width * sensitivity
    mapped_y = hand_y * screen_height * sensitivity

    # Clamp to screen boundaries
    screen_x = int(np.clip(mapped_x, 0, screen_width - 1))
    screen_y = int(np.clip(mapped_y, 0, screen_height - 1))

    return screen_x, screen_y


# =============================================================================
# Value Clamping
# =============================================================================

def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a value to [min_val, max_val]."""
    return max(min_val, min(max_val, value))
