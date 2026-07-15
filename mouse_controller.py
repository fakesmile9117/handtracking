"""
Mouse controller module for Hand Gesture Mouse Control.

Executes mouse actions (move, click, scroll, drag, screenshot) via
pyautogui, with cooldown management to prevent repeated triggers.
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
import pyautogui

from config import (
    CLICK_COOLDOWN,
    SCROLL_COOLDOWN,
    SCREENSHOT_COOLDOWN,
    SCROLL_SPEED,
    SCREENSHOT_DIR,
    SENSITIVITY,
)


# =============================================================================
# Disable pyautogui failsafe pause (we handle safety ourselves)
# =============================================================================

pyautogui.PAUSE = 0.0


# =============================================================================
# Mouse Controller
# =============================================================================

class MouseController:
    """
    Interface for executing mouse actions on the desktop.

    Wraps pyautogui with cooldown tracking and screen-boundary clamping.
    """

    def __init__(self, screen_width: int, screen_height: int) -> None:
        self._screen_w = screen_width
        self._screen_h = screen_height
        self._last_click_time: float = 0.0
        self._last_scroll_time: float = 0.0
        self._last_screenshot_time: float = 0.0
        self._is_dragging: bool = False

        # Ensure screenshot directory exists
        os.makedirs(SCREENSHOT_DIR, exist_ok=True)

    # -------------------------------------------------------------------------
    # Cursor Movement
    # -------------------------------------------------------------------------

    def move_cursor(self, x: int, y: int) -> None:
        """
        Move the mouse cursor to the given screen coordinates.

        Coordinates should already be mapped and clamped by the caller.
        """
        try:
            pyautogui.moveTo(x, y, _pause=False)
        except pyautogui.FailSafeException:
            pass  # Cursor hit screen corner; continue normally

    # -------------------------------------------------------------------------
    # Clicks
    # -------------------------------------------------------------------------

    def left_click(self) -> bool:
        """Perform a left click if cooldown allows. Returns True if executed."""
        now = time.time()
        if now - self._last_click_time < CLICK_COOLDOWN:
            return False
        try:
            pyautogui.click(_pause=False)
            self._last_click_time = now
            return True
        except pyautogui.FailSafeException:
            return False

    def right_click(self) -> bool:
        """Perform a right click if cooldown allows. Returns True if executed."""
        now = time.time()
        if now - self._last_click_time < CLICK_COOLDOWN:
            return False
        try:
            pyautogui.rightClick(_pause=False)
            self._last_click_time = now
            return True
        except pyautogui.FailSafeException:
            return False

    def double_click(self) -> bool:
        """Perform a double click if cooldown allows. Returns True if executed."""
        now = time.time()
        if now - self._last_click_time < CLICK_COOLDOWN:
            return False
        try:
            pyautogui.doubleClick(_pause=False)
            self._last_click_time = now
            return True
        except pyautogui.FailSafeException:
            return False

    # -------------------------------------------------------------------------
    # Drag & Drop
    # -------------------------------------------------------------------------

    def drag_start(self) -> None:
        """Begin a drag operation at the current cursor position."""
        if not self._is_dragging:
            try:
                pyautogui.mouseDown(_pause=False)
                self._is_dragging = True
            except pyautogui.FailSafeException:
                pass

    def drag_end(self) -> None:
        """Release the drag at the current cursor position."""
        if self._is_dragging:
            try:
                pyautogui.mouseUp(_pause=False)
                self._is_dragging = False
            except pyautogui.FailSafeException:
                self._is_dragging = False

    # -------------------------------------------------------------------------
    # Scrolling
    # -------------------------------------------------------------------------

    def scroll_up(self, amount: int = SCROLL_SPEED) -> bool:
        """Scroll up if cooldown allows. Returns True if executed."""
        now = time.time()
        if now - self._last_scroll_time < SCROLL_COOLDOWN:
            return False
        try:
            pyautogui.scroll(amount, _pause=False)
            self._last_scroll_time = now
            return True
        except pyautogui.FailSafeException:
            return False

    def scroll_down(self, amount: int = SCROLL_SPEED) -> bool:
        """Scroll down if cooldown allows. Returns True if executed."""
        now = time.time()
        if now - self._last_scroll_time < SCROLL_COOLDOWN:
            return False
        try:
            pyautogui.scroll(-amount, _pause=False)
            self._last_scroll_time = now
            return True
        except pyautogui.FailSafeException:
            return False

    # -------------------------------------------------------------------------
    # Screenshot
    # -------------------------------------------------------------------------

    def take_screenshot(self) -> Optional[str]:
        """
        Capture a screenshot and save it to SCREENSHOT_DIR.

        Returns the file path if successful, None otherwise.
        """
        now = time.time()
        if now - self._last_screenshot_time < SCREENSHOT_COOLDOWN:
            return None

        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = os.path.join(SCREENSHOT_DIR, f"screenshot_{timestamp}.png")
            screenshot = pyautogui.screenshot()
            screenshot.save(filepath)
            self._last_screenshot_time = now
            return filepath
        except Exception:
            return None

    # -------------------------------------------------------------------------
    # State Query
    # -------------------------------------------------------------------------

    @property
    def is_dragging(self) -> bool:
        """Whether a drag is currently in progress."""
        return self._is_dragging
