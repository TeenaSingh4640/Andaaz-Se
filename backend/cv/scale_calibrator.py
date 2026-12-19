"""Stage 2: Spatial Scale Calibration (px_per_cm) using cascading biometric & utensil anchors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from backend.cv.hand_tracker import HandObservation
from backend.cv.object_detector import (
    DetectedCulinaryObject,
    detect_culinary_objects,
    resolve_utensil_cm,
)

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
    detector_backend: str = "geometric_rim"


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
        radius = float(circles[0][0][2])
        return round(radius * 2.0, 2)
    return None


def _select_best_utensil(
    objects: list[DetectedCulinaryObject],
    ref_name: str,
) -> DetectedCulinaryObject | None:
    if not objects:
        return None
    if ref_name:
        tokens = [t for t in ref_name.lower().split() if len(t) > 2]
        matched = [o for o in objects if any(tok in o.label.lower() for tok in tokens)]
        if matched:
            return max(matched, key=lambda o: o.confidence)
    # Prefer precision small/medium calibration vessels (katori/spoon/tadka pan) over huge woks
    small_med = [
        o for o in objects
        if o.label in {"steel katori", "teaspoon", "tablespoon", "tadka pan", "cup", "bowl"}
    ]
    pool = small_med or objects
    return max(pool, key=lambda o: o.confidence)


def calibrate_spatial_scale(
    frames_bgr: list[np.ndarray],
    hand_obs: list[HandObservation],
    reference_object: dict[str, Any] | None = None,
    anchor_weights: list[dict[str, Any]] | None = None,
    detected_objects: list[DetectedCulinaryObject] | None = None,
) -> ScaleCalibration:
    """Compute px_per_cm using Priority 1 (Hand Biometric) -> Priority 2 (ONNX/CV Utensil) -> Priority 3 (Anchor)."""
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
            detector_backend="mediapipe_hands",
        )

    # 1.5 Exact User Frame-1 Box Lock (Interactive "Click Utensil in Frame 1" calibration)
    bbox_norm = (reference_object or {}).get("bbox_norm")
    ref_name = (reference_object or {}).get("name", "").lower()
    if bbox_norm and isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) == 4 and frames_bgr:
        fh, fw = frames_bgr[0].shape[:2]
        bw_px = abs(float(bbox_norm[2]) - float(bbox_norm[0])) * fw
        bh_px = abs(float(bbox_norm[3]) - float(bbox_norm[1])) * fh
        span_px = round(max(bw_px, bh_px), 2)
        if span_px >= 12.0:
            expected_cm = float((reference_object or {}).get("expected_cm") or resolve_utensil_cm(ref_name))
            px_per_cm = round(span_px / max(expected_cm, 1.0), 3)
            return ScaleCalibration(
                px_per_cm=max(px_per_cm, 1.0),
                basis="utensil_anchor",
                reference_label=(reference_object or {}).get("name") or "Frame-1 User Utensil Lock",
                reference_cm=expected_cm,
                reference_px=span_px,
                scale_uncertainty=0.06,
                detector_backend="user_frame1_bbox_lock",
            )

    # 2. Known Kitchen Utensil Anchor via Zero-Shot ONNX / Multi-Scale Geometric Detector
    objs = list(detected_objects) if detected_objects else []
    if not objs:
        for frame in frames_bgr[:3]:
            objs = detect_culinary_objects(frame, reference_hint=ref_name)
            if objs:
                break

    best_obj = _select_best_utensil(objs, ref_name)
    if best_obj and best_obj.diameter_or_span_px >= 20.0:
        expected_cm = resolve_utensil_cm(ref_name) if ref_name else best_obj.reference_cm
        px_per_cm = round(best_obj.diameter_or_span_px / max(expected_cm, 1.0), 3)
        unc = 0.11 if best_obj.backend == "onnx_yoloworld" else 0.13
        return ScaleCalibration(
            px_per_cm=max(px_per_cm, 1.0),
            basis="utensil_anchor",
            reference_label=(
                (reference_object or {}).get("name")
                or f"Detected {best_obj.label.title()} ({best_obj.backend})"
            ),
            reference_cm=expected_cm,
            reference_px=best_obj.diameter_or_span_px,
            scale_uncertainty=unc,
            detector_backend=best_obj.backend,
        )

    expected_cm = STANDARD_TABLESPOON_LEN_CM if any(
        k in ref_name for k in ("spoon", "chamach", "tbsp")
    ) else STANDARD_KATORI_DIAMETER_CM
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
            detector_backend="reference_metadata_fallback",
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
            detector_backend="anchor_weight_ratio",
        )

    return ScaleCalibration(
        px_per_cm=round((w * 0.18) / 8.0, 3),
        basis="uncalibrated_fallback",
        reference_label="Frame width heuristic (no hand/utensil lock)",
        reference_cm=8.0,
        reference_px=round(w * 0.18, 1),
        scale_uncertainty=0.45,
        detector_backend="frame_width_heuristic",
    )
