"""
Hand tracking module wrapping MediaPipe Tasks API.

Provides real-time hand detection and 21-landmark extraction from
webcam frames, along with drawing utilities for visualization.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import (
    DETECTION_CONFIDENCE,
    TRACKING_CONFIDENCE,
    MAX_NUM_HANDS,
    COLOR_LANDMARK,
    COLOR_CONNECTION,
    COLOR_BBOX,
)

# Path to the hand_landmarker model (downloaded alongside this project)
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Hand skeleton connections for drawing
_CONNECTIONS = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class HandData:
    """Container for a single detected hand's information."""
    landmarks: list[tuple[int, int, float]]  # [(x_px, y_px, z), ...] 21 points
    handedness: str                           # "Left" or "Right"
    bbox: tuple[int, int, int, int]           # (x, y, w, h) bounding box in pixels


# =============================================================================
# Hand Tracker
# =============================================================================

class HandTracker:
    """
    MediaPipe HandLandmarker wrapper for real-time hand detection.

    Detects up to MAX_NUM_HANDS hands per frame and extracts all
    21 landmark positions in pixel coordinates.
    """

    def __init__(self) -> None:
        base_options = mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=MAX_NUM_HANDS,
            min_hand_detection_confidence=DETECTION_CONFIDENCE,
            min_hand_presence_confidence=DETECTION_CONFIDENCE,
            min_tracking_confidence=TRACKING_CONFIDENCE,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
        self._frame_count: int = 0

    def process(self, frame: np.ndarray) -> list[HandData]:
        """
        Process a BGR frame and return detected hands.

        Args:
            frame: BGR image from OpenCV (uint8, HxWx3).

        Returns:
            List of HandData objects, one per detected hand.
        """
        self._frame_count += 1

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Create MediaPipe Image from numpy array
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Detect hands
        result = self._landmarker.detect_for_video(mp_image, self._frame_count * 33)

        hands: list[HandData] = []
        h, w = frame.shape[:2]

        if not result.hand_landmarks:
            return hands

        for idx, hand_lms in enumerate(result.hand_landmarks):
            # Extract pixel coordinates for all 21 landmarks
            landmarks: list[tuple[int, int, float]] = []
            for lm in hand_lms:
                x_px = int(lm.x * w)
                y_px = int(lm.y * h)
                landmarks.append((x_px, y_px, lm.z))

            # Determine handedness
            if result.handedness and idx < len(result.handedness):
                handedness = result.handedness[idx][0].category_name
            else:
                handedness = "Right"

            # Compute bounding box
            x_coords = [lm[0] for lm in landmarks]
            y_coords = [lm[1] for lm in landmarks]
            bbox_x = max(0, min(x_coords) - 20)
            bbox_y = max(0, min(y_coords) - 20)
            bbox_w = min(w, max(x_coords) + 20) - bbox_x
            bbox_h = min(h, max(y_coords) + 20) - bbox_y

            hands.append(HandData(
                landmarks=landmarks,
                handedness=handedness,
                bbox=(bbox_x, bbox_y, bbox_w, bbox_h),
            ))

        return hands

    def draw_landmarks(self, frame: np.ndarray, hand: HandData) -> None:
        """Draw hand landmarks and connections on the frame."""
        # Draw connections (skeleton)
        for conn in _CONNECTIONS:
            pt1 = (hand.landmarks[conn.start][0], hand.landmarks[conn.start][1])
            pt2 = (hand.landmarks[conn.end][0], hand.landmarks[conn.end][1])
            cv2.line(frame, pt1, pt2, COLOR_CONNECTION, 1, cv2.LINE_AA)

        # Draw landmark points
        for i, (x, y, _) in enumerate(hand.landmarks):
            radius = 5 if i in (4, 8, 12, 16, 20) else 3  # fingertips are larger
            cv2.circle(frame, (x, y), radius, COLOR_LANDMARK, -1, cv2.LINE_AA)
            cv2.circle(frame, (x, y), radius, (0, 0, 0), 1, cv2.LINE_AA)

    def draw_bbox(self, frame: np.ndarray, hand: HandData) -> None:
        """Draw a bounding box around the detected hand."""
        x, y, w, h = hand.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), COLOR_BBOX, 2, cv2.LINE_AA)

    def cleanup(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()
