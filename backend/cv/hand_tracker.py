"""Stage 2/3a: MediaPipe Hands 21-landmark tracking & Farneback optical-flow peak frame selection."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None  # type: ignore[assignment]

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
    if mp is None or _LANDMARKER_INIT_FAILED or not MODEL_PATH.exists():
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


@dataclass
class TemporalActionMetrics:
    action_type: str  # "heavy_pour" | "thin_drizzle" | "scoop_drop" | "pinch_sprinkle" | "stir_saute" | "static_simmer"
    active_pour_frames: int
    pour_duration_s: float
    downward_flow_ratio: float
    lateral_stir_ratio: float
    stream_width_px: float
    container_tilt_deg: float
    motion_summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type,
            "active_pour_frames": self.active_pour_frames,
            "pour_duration_s": self.pour_duration_s,
            "downward_flow_ratio": self.downward_flow_ratio,
            "lateral_stir_ratio": self.lateral_stir_ratio,
            "stream_width_px": self.stream_width_px,
            "container_tilt_deg": self.container_tilt_deg,
            "motion_summary": self.motion_summary,
        }


def compute_flow_and_temporal_action(
    frames_bgr: list[np.ndarray],
    hand_obs: list[HandObservation],
    fps: float = 2.5,
) -> tuple[list[float], TemporalActionMetrics]:
    """Single-pass directional Farneback optical flow for magnitudes + pour/tilt physics."""
    if len(frames_bgr) < 2:
        return [0.0 for _ in frames_bgr], TemporalActionMetrics(
            action_type="static_simmer",
            active_pour_frames=0,
            pour_duration_s=0.0,
            downward_flow_ratio=0.0,
            lateral_stir_ratio=0.0,
            stream_width_px=0.0,
            container_tilt_deg=0.0,
            motion_summary="Single frame only; temporal pour/stir motion unavailable.",
        )

    orig_h, orig_w = frames_bgr[0].shape[:2]
    target_w = min(orig_w, 320)
    flow_scale = orig_w / max(float(target_w), 1.0)
    target_h = max(24, int(round(orig_h / flow_scale)))

    def _prep_gray(img: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if g.shape[1] != target_w or g.shape[0] != target_h:
            g = cv2.resize(g, (target_w, target_h), interpolation=cv2.INTER_AREA)
        return g

    prev_gray = _prep_gray(frames_bgr[0])
    mags = [0.0]
    downward_scores: list[float] = []
    lateral_scores: list[float] = []
    stream_widths: list[float] = []
    active_pour_frames = 0

    for idx in range(1, len(frames_bgr)):
        gray = _prep_gray(frames_bgr[idx])
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        fx, fy = flow[..., 0] * flow_scale, flow[..., 1] * flow_scale
        mag, _ = cv2.cartToPolar(fx, fy)
        mags.append(round(float(np.mean(mag)), 3))
        active = mag > 0.45

        if np.any(active):
            down_mask = active & (fy > 0.35) & (fy > np.abs(fx) * 0.85)
            lat_mask = active & (np.abs(fx) > np.abs(fy) * 1.15)
            down_frac = float(np.count_nonzero(down_mask)) / float(np.count_nonzero(active))
            lat_frac = float(np.count_nonzero(lat_mask)) / float(np.count_nonzero(active))
            downward_scores.append(down_frac)
            lateral_scores.append(lat_frac)

            if down_frac >= 0.25 and float(np.mean(mag[active])) >= 0.55:
                active_pour_frames += 1
                ys, xs = np.where(down_mask)
                if len(xs) >= 4:
                    p10, p90 = np.percentile(xs, [10, 90])
                    stream_widths.append(max(2.0, float(p90 - p10) * flow_scale))
        else:
            downward_scores.append(0.0)
            lateral_scores.append(0.0)
        prev_gray = gray

    avg_down = round(float(np.mean(downward_scores)) if downward_scores else 0.0, 3)
    avg_lat = round(float(np.mean(lateral_scores)) if lateral_scores else 0.0, 3)
    median_stream_px = round(float(np.median(stream_widths)) if stream_widths else 0.0, 2)
    pour_dur_s = round(active_pour_frames / max(fps, 1.0), 2)

    tilt_angles: list[float] = []
    for obs in hand_obs:
        if obs.detected and len(obs.landmarks_px) >= 18:
            wx, wy = obs.landmarks_px[WRIST]
            mx = (obs.landmarks_px[INDEX_MCP][0] + obs.landmarks_px[PINKY_MCP][0]) / 2.0
            my = (obs.landmarks_px[INDEX_MCP][1] + obs.landmarks_px[PINKY_MCP][1]) / 2.0
            dx, dy = abs(mx - wx), max(1.0, abs(wy - my))
            tilt_angles.append(min(88.0, math.degrees(math.atan2(dx, dy))))

    if tilt_angles:
        tilt_deg = round(max(tilt_angles), 1)
    elif active_pour_frames > 0:
        tilt_deg = round(min(72.0, 24.0 + (median_stream_px / max(orig_w, 1)) * 180.0 + avg_down * 18.0), 1)
    else:
        tilt_deg = 0.0

    max_flow = max(mags) if mags else 0.0
    detected_hands = [o for o in hand_obs if o.detected]
    if avg_lat > max(avg_down * 1.3, 0.38) and max_flow >= 0.7:
        action_type = "stir_saute"
    elif active_pour_frames >= 2:
        if (median_stream_px <= orig_w * 0.085 and tilt_deg < 44.0) or pour_dur_s <= 1.8:
            action_type = "thin_drizzle"
        else:
            action_type = "heavy_pour"
    elif detected_hands and any(o.pinch_aperture_px <= max(o.palm_width_px * 0.35, 18.0) for o in detected_hands):
        action_type = "pinch_sprinkle"
    elif max_flow >= 0.65:
        action_type = "scoop_drop"
    else:
        action_type = "static_simmer"

    summary = (
        f"{action_type.replace('_', ' ')} | active pour {pour_dur_s}s ({active_pour_frames} frames) | "
        f"tilt {tilt_deg}° | stream {median_stream_px}px | down={avg_down:.2f} lat={avg_lat:.2f}"
    )
    return mags, TemporalActionMetrics(
        action_type=action_type,
        active_pour_frames=active_pour_frames,
        pour_duration_s=pour_dur_s,
        downward_flow_ratio=avg_down,
        lateral_stir_ratio=avg_lat,
        stream_width_px=median_stream_px,
        container_tilt_deg=tilt_deg,
        motion_summary=summary,
    )


def analyze_temporal_action_and_pour(
    frames_bgr: list[np.ndarray],
    hand_obs: list[HandObservation],
    flow_mags: list[float],
    fps: float = 2.5,
) -> TemporalActionMetrics:
    """Track directional optical flow, stream width, and wrist/container tilt across consecutive frames."""
    _, metrics = compute_flow_and_temporal_action(frames_bgr, hand_obs, fps=fps)
    return metrics
