"""
Main application entry point for Hand Gesture Mouse Control.

Captures webcam frames, detects hands via MediaPipe, recognizes
gestures, executes mouse actions, and renders a real-time UI overlay.
"""

from __future__ import annotations

import sys
import time
from typing import Optional

import cv2
import numpy as np

from config import (
    CAMERA_INDEX,
    CAMERA_WIDTH,
    CAMERA_HEIGHT,
    CAMERA_FPS,
    EXIT_KEY,
    SHOW_LANDMARKS,
    SHOW_FPS,
    SHOW_GESTURE_LABEL,
    SHOW_BBOX,
    SENSITIVITY,
    COLOR_FPS,
    COLOR_GESTURE,
    COLOR_PAUSED,
    COLOR_CURSOR_REGION,
    COLOR_BG_OVERLAY,
    FONT,
    FONT_SCALE,
    FONT_THICKNESS,
)
from hand_tracker import HandTracker, HandData
from gesture_detector import GestureDetector, Gesture
from mouse_controller import MouseController
from utils import (
    SmoothingFilter,
    FPSCounter,
    get_screen_resolution,
    map_to_screen,
)


# =============================================================================
# UI Drawing Helpers
# =============================================================================

def draw_fps(frame: np.ndarray, fps: float) -> None:
    """Render the FPS counter in the top-left corner."""
    text = f"FPS: {fps:.1f}"
    cv2.putText(frame, text, (10, 30), FONT, FONT_SCALE, COLOR_FPS, FONT_THICKNESS)


def draw_gesture_label(frame: np.ndarray, gesture: Gesture) -> None:
    """Render the current gesture name at the top-center of the frame."""
    label = gesture.value
    h, w = frame.shape[:2]
    text_size = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)[0]
    x = (w - text_size[0]) // 2
    y = 35

    # Background rectangle for readability
    cv2.rectangle(
        frame,
        (x - 10, y - text_size[1] - 10),
        (x + text_size[0] + 10, y + 10),
        COLOR_BG_OVERLAY,
        -1,
    )
    cv2.putText(frame, label, (x, y), FONT, FONT_SCALE, COLOR_GESTURE, FONT_THICKNESS)


def draw_paused_overlay(frame: np.ndarray) -> None:
    """Render a semi-transparent 'PAUSED' banner across the frame."""
    h, w = frame.shape[:2]

    # Semi-transparent red overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h // 2 - 40), (w, h // 2 + 40), (0, 0, 120), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # "PAUSED" text
    text = "PAUSED - Show Open Palm to Resume"
    text_size = cv2.getTextSize(text, FONT, 1.0, 2)[0]
    x = (w - text_size[0]) // 2
    cv2.putText(frame, text, (x, h // 2 + 10), FONT, 1.0, COLOR_PAUSED, 2)


def draw_cursor_indicator(
    frame: np.ndarray,
    hand: HandData,
    cursor_x: int,
    cursor_y: int,
) -> None:
    """Draw a line from index fingertip to the projected screen position."""
    index_tip = hand.landmarks[8]  # INDEX_TIP
    h, w = frame.shape[:2]

    # Map screen coords back to frame coords for the indicator endpoint
    scr_w, scr_h = get_screen_resolution()
    indicator_x = int((cursor_x / scr_w) * w)
    indicator_y = int((cursor_y / scr_h) * h)

    cv2.circle(frame, (indicator_x, indicator_y), 8, COLOR_CURSOR_REGION, 2)
    cv2.line(frame, (index_tip[0], index_tip[1]),
             (indicator_x, indicator_y), COLOR_CURSOR_REGION, 1, cv2.LINE_AA)


# =============================================================================
# Main Application Loop
# =============================================================================

def main() -> None:
    """Initialize all components and run the main capture-detect-act loop."""

    # --- Screen resolution ---
    screen_w, screen_h = get_screen_resolution()
    print(f"[INFO] Screen resolution: {screen_w}x{screen_h}")

    # --- Initialize components ---
    tracker = HandTracker()
    detector = GestureDetector()
    controller = MouseController(screen_w, screen_h)
    smoother = SmoothingFilter()
    fps_counter = FPSCounter()

    # --- Open camera ---
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("[ERROR] Cannot open camera. Check CAMERA_INDEX in config.py.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    # Disable pyautogui fail-safe pause for smoother cursor movement
    import pyautogui
    pyautogui.FAILSAFE = True  # Keep fail-safe ON (move mouse to corner to abort)

    print("[INFO] Hand Gesture Mouse Control started.")
    print("[INFO] Press 'q' in the video window to quit.")
    print("[INFO] Move your hand in front of the camera to control the mouse.")

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[WARNING] Failed to read frame. Retrying...")
                time.sleep(0.1)
                continue

            # Mirror the frame horizontally for natural interaction
            frame = cv2.flip(frame, 1)
            fps_counter.tick()

            # --- Hand detection ---
            hands = tracker.process(frame)

            if hands:
                # Use the first (primary) detected hand
                hand = hands[0]

                # --- Gesture recognition ---
                gesture = detector.detect(hand)

                # --- Execute mouse action ---
                _execute_action(
                    gesture, hand, controller, smoother,
                    screen_w, screen_h, CAMERA_WIDTH, CAMERA_HEIGHT,
                )

                # --- Draw visualizations ---
                if SHOW_LANDMARKS:
                    tracker.draw_landmarks(frame, hand)
                if SHOW_BBOX:
                    tracker.draw_bbox(frame, hand)

                # Draw cursor indicator when moving
                if gesture == Gesture.MOVE_CURSOR:
                    index_tip = hand.landmarks[8]
                    cx, cy = smoother.update(index_tip[0], index_tip[1])
                    scr_x, scr_y = map_to_screen(
                        cx / CAMERA_WIDTH, cy / CAMERA_HEIGHT,
                        CAMERA_WIDTH, CAMERA_HEIGHT,
                        screen_w, screen_h, SENSITIVITY,
                    )
                    draw_cursor_indicator(frame, hand, scr_x, scr_y)

            # --- UI Overlay ---
            if SHOW_FPS:
                draw_fps(frame, fps_counter.fps)
            if SHOW_GESTURE_LABEL and hands:
                draw_gesture_label(frame, gesture)
            if detector.is_paused:
                draw_paused_overlay(frame)

            # --- Show frame ---
            cv2.imshow("Hand Gesture Mouse Control", frame)

            # --- Exit on 'q' ---
            if cv2.waitKey(1) & 0xFF == EXIT_KEY:
                break

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        # Cleanup
        tracker.cleanup()
        cap.release()
        cv2.destroyAllWindows()
        # End any active drag
        if controller.is_dragging:
            controller.drag_end()
        print("[INFO] Application closed.")


# =============================================================================
# Action Dispatcher
# =============================================================================

def _execute_action(
    gesture: Gesture,
    hand: HandData,
    controller: MouseController,
    smoother: SmoothingFilter,
    screen_w: int,
    screen_h: int,
    cam_w: int,
    cam_h: int,
) -> None:
    """Map a recognized gesture to the corresponding mouse action."""

    if gesture == Gesture.MOVE_CURSOR:
        index_tip = hand.landmarks[8]
        raw_x, raw_y = index_tip[0], index_tip[1]
        sx, sy = smoother.update(raw_x, raw_y)
        scr_x, scr_y = map_to_screen(
            sx / cam_w, sy / cam_h,
            cam_w, cam_h, screen_w, screen_h, SENSITIVITY,
        )
        controller.move_cursor(scr_x, scr_y)

    elif gesture == Gesture.LEFT_CLICK:
        controller.left_click()

    elif gesture == Gesture.RIGHT_CLICK:
        controller.right_click()

    elif gesture == Gesture.DOUBLE_CLICK:
        controller.double_click()

    elif gesture == Gesture.DRAG:
        if not controller.is_dragging:
            controller.drag_start()
        # Keep moving cursor while dragging
        index_tip = hand.landmarks[8]
        sx, sy = smoother.update(index_tip[0], index_tip[1])
        scr_x, scr_y = map_to_screen(
            sx / cam_w, sy / cam_h,
            cam_w, cam_h, screen_w, screen_h, SENSITIVITY,
        )
        controller.move_cursor(scr_x, scr_y)

    elif gesture == Gesture.SCROLL_UP:
        controller.scroll_up()

    elif gesture == Gesture.SCROLL_DOWN:
        controller.scroll_down()

    elif gesture == Gesture.SCREENSHOT:
        controller.take_screenshot()

    elif gesture in (Gesture.PAUSE, Gesture.RESUME):
        # State transition already handled by GestureDetector
        pass

    elif gesture == Gesture.NONE:
        # End any active drag when gesture is lost
        if controller.is_dragging:
            controller.drag_end()


# =============================================================================
# Entry Point
# =============================================================================

if __name__ == "__main__":
    main()
