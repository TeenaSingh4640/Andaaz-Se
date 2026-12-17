"""Stage 2: Spatial Scale Calibration (px_per_cm) using cascading biometric & utensil anchors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.cv.hand_tracker import HandObservation

DEFAULT_ADULT_PALM_CM = 8.0  # Standardized adult Index MCP (#5) -> Pinky MCP (#17) ~7.5-8.5 cm
STANDARD_KATORI_DIAMETER_CM = 9.5
STANDARD_TABLESPOON_LEN_CM = 4.2


@dataclass
class ScaleCalibration:
    px_per_cm: float
    basis: str  # "hand_biometric" | "utensil_anchor" | "pre_cook_anchor" | "uncalibrated_fallback"
    reference_label: str
    reference_cm: float
    reference_px: float
    scale_uncertainty: float  # fractional uncertainty, e.g. 0.08 for +-8%


def detect_circular_utensil_px(frame_bgr: np.ndarray) -> float | None:
    """Detect prominent steel katori/pan rim diameter in pixels using HoughCircles."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)
    h, w = gray.shape[:2]
    min_r = max(18, int(min(h, w) * 0.08))
    max_r = max(min_r + 10, int(min(h, w) * 0.42))
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(30, min(h, w) // 3),
        param1=100,
        param2=38,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None and len(circles[0]) > 0:
        # Pick the best-scoring primary circle (first returned by HoughCircles)
        radius = float(circles[0][0][2])
        return round(radius * 2.0, 2)
    return None


def calibrate_spatial_scale(
    frames_bgr: list[np.ndarray],
    hand_obs: list[HandObservation],
    reference_object: dict[str, Any] | None = None,
    anchor_weights: list[dict[str, Any]] | None = None,
) -> ScaleCalibration:
    """Compute px_per_cm using Priority 1 (Hand Biometric) -> Priority 2 (Utensil) -> Priority 3 (Anchor)."""
    # 1. Hand-Biometric Anchor (Primary Automatic Scale)
    detected_hands = [h for h in hand_obs if h.detected and h.palm_width_px >= 16.0]
    if detected_hands:
        best_hand = max(detected_hands, key=lambda h: h.confidence)
        px_per_cm = round(best_hand.palm_width_px / DEFAULT_ADULT_PALM_CM, 3)
        return ScaleCalibration(
            px_per_cm=max(px_per_cm, 1.0),
            basis="hand_biometric",
            reference_label="Adult Palm Width (MCP #5–#17)",
            reference_cm=DEFAULT_ADULT_PALM_CM,
            reference_px=best_hand.palm_width_px,
            scale_uncertainty=0.08,
        )

    # 2. Known Kitchen Utensil Anchor (User Frame-1 tag or circular vessel detection)
    ref_name = (reference_object or {}).get("name", "").lower()
    expected_cm = STANDARD_KATORI_DIAMETER_CM
    if "spoon" in ref_name or "chamach" in ref_name or "tbsp" in ref_name:
        expected_cm = STANDARD_TABLESPOON_LEN_CM

    for frame in frames_bgr[:3]:
        diam_px = detect_circular_utensil_px(frame)
        if diam_px and diam_px >= 24.0:
            px_per_cm = round(diam_px / expected_cm, 3)
            return ScaleCalibration(
                px_per_cm=max(px_per_cm, 1.0),
                basis="utensil_anchor",
                reference_label=(reference_object or {}).get("name") or "Detected Steel Katori Rim",
                reference_cm=expected_cm,
                reference_px=diam_px,
                scale_uncertainty=0.14,
            )

    if reference_object:
        w = frames_bgr[0].shape[1] if frames_bgr else 480
        est_px = round(w * 0.22, 1)
        return ScaleCalibration(
            px_per_cm=round(est_px / expected_cm, 3),
            basis="utensil_anchor",
            reference_label=reference_object.get("name", "Reference Vessel"),
            reference_cm=expected_cm,
            reference_px=est_px,
            scale_uncertainty=0.22,
        )

    # 3. Pre-Cook Anchor Weight / Uncalibrated frame fallback
    w = frames_bgr[0].shape[1] if frames_bgr else 480
    if anchor_weights:
        return ScaleCalibration(
            px_per_cm=round((w * 0.25) / 10.0, 3),
            basis="pre_cook_anchor",
            reference_label="Pre-Cook Scale Anchor Bowl",
            reference_cm=10.0,
            reference_px=round(w * 0.25, 1),
            scale_uncertainty=0.25,
        )

    return ScaleCalibration(
        px_per_cm=round((w * 0.18) / 8.0, 3),
        basis="uncalibrated_fallback",
        reference_label="Frame width heuristic (no hand/utensil lock)",
        reference_cm=8.0,
        reference_px=round(w * 0.18, 1),
        scale_uncertainty=0.45,
    )
