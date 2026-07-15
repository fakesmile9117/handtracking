"""
Gesture detection module for Hand Gesture Mouse Control.

Analyzes hand landmark positions to recognize discrete gestures
such as pinches, finger extensions, fist, and open palm. Uses a
priority-based system to resolve ambiguous states.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Optional

from config import (
    PINCH_DISTANCE_THRESHOLD,
    DRAG_HOLD_TIME,
    CLICK_COOLDOWN,
    DOUBLE_CLICK_INTERVAL,
    SCROLL_COOLDOWN,
    SCREENSHOT_COOLDOWN,
    TOGGLE_COOLDOWN,
)
from hand_tracker import HandData
from utils import calculate_distance


# =============================================================================
# Gesture Enum
# =============================================================================

class Gesture(Enum):
    """Recognized gesture types."""
    MOVE_CURSOR = "Move Cursor"
    LEFT_CLICK = "Left Click"
    RIGHT_CLICK = "Right Click"
    DOUBLE_CLICK = "Double Click"
    DRAG = "Drag"
    SCROLL_UP = "Scroll Up"
    SCROLL_DOWN = "Scroll Down"
    SCREENSHOT = "Screenshot"
    PAUSE = "Pause"
    RESUME = "Resume"
    NONE = "None"


# =============================================================================
# MediaPipe Hand Landmark Indices
# =============================================================================

WRIST = 0

# Thumb
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

# Index
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

# Middle
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12

# Ring
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16

# Pinky
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


# =============================================================================
# Gesture Detector
# =============================================================================

class GestureDetector:
    """
    Stateful gesture recognizer that analyzes hand landmarks each frame.

    Maintains internal state for drag timing, click history, and
    pause/resume transitions. Call detect() each frame with a HandData
    object to get the current gesture.
    """

    def __init__(self) -> None:
        # State tracking
        self._is_paused: bool = False
        self._drag_start_time: float = 0.0
        self._is_dragging: bool = False
        self._last_click_time: float = 0.0
        self._last_click_gesture: Optional[Gesture] = None
        self._last_scroll_time: float = 0.0
        self._last_screenshot_time: float = 0.0
        self._last_toggle_time: float = 0.0
        self._previous_gesture: Gesture = Gesture.NONE

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def detect(self, hand: HandData) -> Gesture:
        """
        Analyze a detected hand and return the current gesture.

        Args:
            hand: HandData from HandTracker containing 21 landmarks.

        Returns:
            The recognized Gesture enum value.
        """
        now = time.time()
        fingers = self._get_finger_states(hand.landmarks)

        # --- Pause/Resume state machine ---
        if self._is_paused:
            # Only recognize Resume (open palm) when paused
            if all(fingers.values()):
                if now - self._last_toggle_time > TOGGLE_COOLDOWN:
                    self._is_paused = False
                    self._last_toggle_time = now
                    self._previous_gesture = Gesture.NONE
                    return Gesture.RESUME
            return Gesture.NONE

        # --- Check for Pause (closed fist) ---
        if not any(fingers.values()):
            if now - self._last_toggle_time > TOGGLE_COOLDOWN:
                self._is_paused = True
                self._last_toggle_time = now
                self._is_dragging = False
                self._previous_gesture = Gesture.NONE
                return Gesture.PAUSE

        # --- Check for Screenshot (open palm when active) ---
        if all(fingers.values()):
            if now - self._last_screenshot_time > SCREENSHOT_COOLDOWN:
                self._last_screenshot_time = now
                self._previous_gesture = Gesture.SCREENSHOT
                return Gesture.SCREENSHOT

        # --- Pinch distances ---
        thumb_index_dist = self._pinch_distance(
            hand.landmarks, THUMB_TIP, INDEX_TIP
        )
        thumb_middle_dist = self._pinch_distance(
            hand.landmarks, THUMB_TIP, MIDDLE_TIP
        )
        index_middle_dist = self._pinch_distance(
            hand.landmarks, INDEX_TIP, MIDDLE_TIP
        )

        thumb_index_pinch = thumb_index_dist < PINCH_DISTANCE_THRESHOLD
        thumb_middle_pinch = thumb_middle_dist < PINCH_DISTANCE_THRESHOLD
        index_middle_pinch = index_middle_dist < PINCH_DISTANCE_THRESHOLD

        # --- Drag (hold thumb+index pinch) ---
        if thumb_index_pinch:
            if self._is_dragging:
                return Gesture.DRAG
            if self._drag_start_time == 0.0:
                self._drag_start_time = now
            elif now - self._drag_start_time >= DRAG_HOLD_TIME:
                self._is_dragging = True
                return Gesture.DRAG
        else:
            # Pinch released — stop dragging
            if self._is_dragging:
                self._is_dragging = False
                self._drag_start_time = 0.0
            elif self._drag_start_time > 0.0:
                # Pinch was released quickly — register as click
                self._drag_start_time = 0.0
                if now - self._last_click_time < DOUBLE_CLICK_INTERVAL:
                    if self._last_click_gesture == Gesture.LEFT_CLICK:
                        self._last_click_time = 0.0
                        self._last_click_gesture = None
                        return Gesture.DOUBLE_CLICK
                if now - self._last_click_time > CLICK_COOLDOWN:
                    self._last_click_time = now
                    self._last_click_gesture = Gesture.LEFT_CLICK
                    return Gesture.LEFT_CLICK

        # --- Right Click (thumb+middle pinch) ---
        if thumb_middle_pinch and not thumb_index_pinch:
            if now - self._last_click_time > CLICK_COOLDOWN:
                self._last_click_time = now
                self._last_click_gesture = Gesture.RIGHT_CLICK
                return Gesture.RIGHT_CLICK

        # --- Double Click (index+middle pinch, no thumb involvement) ---
        if index_middle_pinch and not thumb_index_pinch:
            if now - self._last_click_time < DOUBLE_CLICK_INTERVAL:
                self._last_click_time = 0.0
                self._last_click_gesture = None
                return Gesture.DOUBLE_CLICK
            if now - self._last_click_time > CLICK_COOLDOWN:
                self._last_click_time = now
                self._last_click_gesture = Gesture.DOUBLE_CLICK
                return Gesture.DOUBLE_CLICK

        # --- Scroll gestures (continuous) ---
        if now - self._last_scroll_time > SCROLL_COOLDOWN:
            # Scroll Up: index + middle extended, ring + pinky curled
            if (fingers["index"] and fingers["middle"]
                    and not fingers["ring"] and not fingers["pinky"]):
                self._last_scroll_time = now
                return Gesture.SCROLL_UP

            # Scroll Down: index + middle + ring extended, pinky curled
            if (fingers["index"] and fingers["middle"]
                    and fingers["ring"] and not fingers["pinky"]):
                self._last_scroll_time = now
                return Gesture.SCROLL_DOWN

        # --- Move Cursor (only index extended) — default ---
        if fingers["index"] and not fingers["middle"] and not fingers["ring"]:
            self._previous_gesture = Gesture.MOVE_CURSOR
            return Gesture.MOVE_CURSOR

        self._previous_gesture = Gesture.NONE
        return Gesture.NONE

    @property
    def is_paused(self) -> bool:
        """Whether gesture control is currently paused."""
        return self._is_paused

    @property
    def is_dragging(self) -> bool:
        """Whether a drag operation is currently active."""
        return self._is_dragging

    # -------------------------------------------------------------------------
    # Private Helpers
    # -------------------------------------------------------------------------

    def _get_finger_states(
        self, landmarks: list[tuple[int, int, float]]
    ) -> dict[str, bool]:
        """
        Determine which fingers are extended (up) vs curled (down).

        For the thumb, "extended" means the tip is far from the index MCP
        in the x-axis (lateral extension). For other fingers, the tip
        must be above (lower y) the PIP joint.

        Returns:
            Dict with keys: thumb, index, middle, ring, pinky.
        """
        # Thumb: tip far from palm center horizontally
        thumb_tip_x = landmarks[THUMB_TIP][0]
        thumb_ip_x = landmarks[THUMB_IP][0]
        index_mcp_x = landmarks[INDEX_MCP][0]
        # In mirrored view, thumb extended = tip further from index_mcp
        thumb_extended = abs(thumb_tip_x - index_mcp_x) > abs(thumb_ip_x - index_mcp_x)

        # Other fingers: tip.y < pip.y (tip above PIP in screen coords)
        index_extended = landmarks[INDEX_TIP][1] < landmarks[INDEX_PIP][1]
        middle_extended = landmarks[MIDDLE_TIP][1] < landmarks[MIDDLE_PIP][1]
        ring_extended = landmarks[RING_TIP][1] < landmarks[RING_PIP][1]
        pinky_extended = landmarks[PINKY_TIP][1] < landmarks[PINKY_PIP][1]

        return {
            "thumb": thumb_extended,
            "index": index_extended,
            "middle": middle_extended,
            "ring": ring_extended,
            "pinky": pinky_extended,
        }

    def _pinch_distance(
        self,
        landmarks: list[tuple[int, int, float]],
        idx1: int,
        idx2: int,
    ) -> float:
        """Euclidean distance (in pixels) between two landmark tips."""
        p1 = (landmarks[idx1][0], landmarks[idx1][1])
        p2 = (landmarks[idx2][0], landmarks[idx2][1])
        return calculate_distance(p1, p2)
