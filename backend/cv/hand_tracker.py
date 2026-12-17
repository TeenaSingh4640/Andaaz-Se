"""Stage 2/3a: MediaPipe Hands 21-landmark tracking & Farneback optical-flow peak frame selection."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
_LANDMARKER_LOCK = threading.Lock()
_LANDMARKER_INSTANCE: Any | None = None
_LANDMARKER_INIT_FAILED = False

# MediaPipe 21 hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20


@dataclass
class HandObservation:
    frame_index: int
    detected: bool
    confidence: float
    landmarks_px: list[tuple[int, int]]
    landmarks_z: list[float]
    palm_width_px: float
    pinch_aperture_px: float
    finger_curl_ratio: float
    roi_bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    wrist_px: tuple[int, int]


def _get_landmarker() -> Any | None:
    global _LANDMARKER_INSTANCE, _LANDMARKER_INIT_FAILED
    if _LANDMARKER_INIT_FAILED or not MODEL_PATH.exists():
        return None
    if _LANDMARKER_INSTANCE is None:
        with _LANDMARKER_LOCK:
            if _LANDMARKER_INSTANCE is None and not _LANDMARKER_INIT_FAILED:
                try:
                    options = mp.tasks.vision.HandLandmarkerOptions(
                        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL_PATH)),
                        running_mode=mp.tasks.vision.RunningMode.IMAGE,
                        num_hands=1,
                        min_hand_detection_confidence=0.35,
                        min_hand_presence_confidence=0.35,
                    )
                    _LANDMARKER_INSTANCE = mp.tasks.vision.HandLandmarker.create_from_options(options)
                except Exception:
                    _LANDMARKER_INIT_FAILED = True
                    return None
    return _LANDMARKER_INSTANCE


def detect_hands_in_frames(frames_bgr: list[np.ndarray]) -> list[HandObservation]:
    """Run MediaPipe HandLandmarker across ordered frames."""
    if not frames_bgr:
        return []

    landmarker = _get_landmarker()
    observations: list[HandObservation] = []

    for idx, frame in enumerate(frames_bgr):
        h, w = frame.shape[:2]
        if landmarker is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            with _LANDMARKER_LOCK:
                res = landmarker.detect(mp_img)
            if res.hand_landmarks:
                lms = res.hand_landmarks[0]
                pts = [(int(lm.x * w), int(lm.y * h)) for lm in lms]
                zs = [float(lm.z) for lm in lms]
                palm_w = math.hypot(
                    pts[INDEX_MCP][0] - pts[PINKY_MCP][0],
                    pts[INDEX_MCP][1] - pts[PINKY_MCP][1],
                )
                pinch_px = math.hypot(
                    pts[THUMB_TIP][0] - pts[INDEX_TIP][0],
                    pts[THUMB_TIP][1] - pts[INDEX_TIP][1],
                )
                tip_spans = [
                    math.hypot(pts[t][0] - pts[WRIST][0], pts[t][1] - pts[WRIST][1])
                    for t in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
                ]
                avg_span = sum(tip_spans) / len(tip_spans)
                z_spread = max(zs) - min(zs)
                curl_ratio = float(
                    np.clip((1.8 - (avg_span / max(palm_w, 1.0))) + abs(z_spread) * 2.0, 0.25, 1.15)
                )
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                pad = max(12, int(palm_w * 0.25))
                bbox = (
                    max(0, min(xs) - pad),
                    max(0, min(ys) - pad),
                    min(w, max(xs) + pad),
                    min(h, max(ys) + pad),
                )
                score = (
                    float(res.handedness[0][0].score)
                    if res.handedness and res.handedness[0]
                    else 0.85
                )
                observations.append(
                    HandObservation(
                        frame_index=idx,
                        detected=True,
                        confidence=round(score, 3),
                        landmarks_px=pts,
                        landmarks_z=zs,
                        palm_width_px=round(palm_w, 2),
                        pinch_aperture_px=round(pinch_px, 2),
                        finger_curl_ratio=round(curl_ratio, 3),
                        roi_bbox=bbox,
                        wrist_px=pts[WRIST],
                    )
                )
                continue

        # Fallback when MediaPipe sees no human hand (e.g. occluded, utensil-only, or synthetic)
        cx1, cy1, cx2, cy2 = int(w * 0.25), int(h * 0.2), int(w * 0.75), int(h * 0.8)
        observations.append(
            HandObservation(
                frame_index=idx,
                detected=False,
                confidence=0.0,
                landmarks_px=[],
                landmarks_z=[],
                palm_width_px=0.0,
                pinch_aperture_px=0.0,
                finger_curl_ratio=0.55,
                roi_bbox=(cx1, cy1, cx2, cy2),
                wrist_px=(w // 2, h // 2),
            )
        )

    return observations


def compute_optical_flow_motion(frames_bgr: list[np.ndarray]) -> list[float]:
    """Compute Farneback dense optical flow mean magnitude between consecutive frames."""
    if len(frames_bgr) < 2:
        return [0.0 for _ in frames_bgr]

    mags = [0.0]
    prev_gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
    for idx in range(1, len(frames_bgr)):
        gray = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2GRAY)
        if gray.shape != prev_gray.shape:
            gray = cv2.resize(gray, (prev_gray.shape[1], prev_gray.shape[0]))
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mags.append(round(float(np.mean(mag)), 3))
        prev_gray = gray
    return mags


def select_peak_action_frames(
    frames_bgr: list[np.ndarray],
    hand_obs: list[HandObservation],
    flow_mags: list[float],
    top_k: int = 3,
) -> list[int]:
    """Select the 2-3 peak action frames using hand visibility + optical flow + sharpness."""
    if not frames_bgr:
        return []
    scored: list[tuple[float, int]] = []
    for idx, frame in enumerate(frames_bgr):
        obs = hand_obs[idx] if idx < len(hand_obs) else None
        hand_bonus = 2.0 * obs.confidence if obs and obs.detected else 0.0
        motion = flow_mags[idx] if idx < len(flow_mags) else 0.0
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharpness = min(float(cv2.Laplacian(gray, cv2.CV_64F).var()) / 500.0, 1.5)
        # Prefer active motion + clear hand visibility + sharp focus
        score = hand_bonus + min(motion, 5.0) * 0.3 + sharpness
        scored.append((score, idx))

    scored.sort(key=lambda x: x[0], reverse=True)
    chosen = sorted(idx for _, idx in scored[: min(top_k, len(scored))])
    return chosen
