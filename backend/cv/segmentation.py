"""Stage 3b: Hand/Utensil ROI extraction, foreground ingredient segmentation, and visual proof rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    mp = None  # type: ignore[assignment]

from backend.cv.hand_tracker import HandObservation
from backend.cv.object_detector import DetectedCulinaryObject
from backend.cv.scale_calibrator import ScaleCalibration


@dataclass
class SegmentationResult:
    frame_index: int
    ingredient_area_px: float
    skin_occlusion_ratio: float
    blur_laplacian_var: float
    roi_bbox: tuple[int, int, int, int]
    annotated_jpeg_bytes: bytes


def compute_skin_mask_ycrcb_hsv(roi_bgr: np.ndarray) -> np.ndarray:
    """Detect skin pixels in YCrCb + HSV color spaces so ingredient clusters separate cleanly."""
    ycrcb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    mask_ycrcb = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    mask_hsv = cv2.inRange(hsv, np.array([0, 20, 50]), np.array([25, 210, 255]))
    skin = cv2.bitwise_and(mask_ycrcb, mask_hsv)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, kernel)
    return skin


def segment_ingredient_in_roi(
    frame_bgr: np.ndarray,
    hand_obs: HandObservation,
    scale: ScaleCalibration,
    label_text: str = "",
    detected_objects: list[DetectedCulinaryObject] | None = None,
    temporal_info: dict[str, Any] | None = None,
) -> SegmentationResult:
    """Segment foreground ingredient inside hand/utensil ROI and render annotated visual proof."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = hand_obs.roi_bbox
    if not hand_obs.detected and detected_objects:
        # Use detected utensil interior ROI when hands are absent from frame
        primary_vessel = max(detected_objects, key=lambda o: o.confidence)
        vx1, vy1, vx2, vy2 = primary_vessel.bbox
        vw, vh = vx2 - vx1, vy2 - vy1
        pad_x, pad_y = int(vw * 0.08), int(vh * 0.08)
        x1, y1 = max(0, vx1 + pad_x), max(0, vy1 + pad_y)
        x2, y2 = min(w, vx2 - pad_x), min(h, vy2 - pad_y)
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, max(x1 + 24, x2)), min(h, max(y1 + 24, y2))

    roi = frame_bgr[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]

    # Blur / sharpness metric on ROI
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur_var = round(float(cv2.Laplacian(gray_roi, cv2.CV_64F).var()), 2)

    # Separate skin pixels from potential ingredient cluster
    skin_mask = compute_skin_mask_ycrcb_hsv(roi)
    skin_ratio = float(np.count_nonzero(skin_mask)) / max(float(rh * rw), 1.0)

    # Foreground salience via adaptive threshold + GrabCut initialized on palm interior
    non_skin = cv2.bitwise_not(skin_mask)
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    # Detect either bright/white (salt, sugar, onions, milk) or colorful (turmeric, carrots, chilli) non-skin objects
    sat_val_fg = cv2.inRange(hsv_roi, np.array([0, 0, 125]), np.array([180, 255, 255]))
    color_fg = cv2.inRange(hsv_roi, np.array([0, 55, 50]), np.array([180, 255, 255]))
    candidate_fg = cv2.bitwise_and(cv2.bitwise_or(sat_val_fg, color_fg), non_skin)

    # Refine central palm/utensil cluster with GrabCut when ROI is sufficiently large
    final_mask = candidate_fg
    if rh >= 32 and rw >= 32:
        try:
            gc_mask = np.full((rh, rw), cv2.GC_PR_BGD, dtype=np.uint8)
            margin_y, margin_x = max(2, rh // 6), max(2, rw // 6)
            gc_mask[margin_y : rh - margin_y, margin_x : rw - margin_x] = cv2.GC_PR_FGD
            gc_mask[candidate_fg > 0] = cv2.GC_PR_FGD
            gc_mask[skin_mask > 0] = cv2.GC_BGD
            if np.any(gc_mask == cv2.GC_PR_FGD) and np.any(gc_mask == cv2.GC_BGD):
                bgd_model = np.zeros((1, 65), np.float64)
                fgd_model = np.zeros((1, 65), np.float64)
                cv2.grabCut(roi, gc_mask, None, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_MASK)
                gc_fg = np.where(
                    (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
                ).astype(np.uint8)
                if np.count_nonzero(gc_fg) > 15:
                    final_mask = gc_fg
        except Exception:
            final_mask = candidate_fg

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)
    final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # Keep significant interior contours (filter 1-2px noise)
    valid_contours = [c for c in contours if cv2.contourArea(c) >= 16.0]
    area_px = round(sum(float(cv2.contourArea(c)) for c in valid_contours), 1)
    if area_px <= 0:
        area_px = float(np.count_nonzero(final_mask))

    # Render annotated Visual Proof frame
    annotated = frame_bgr.copy()

    # Draw semi-transparent green ingredient segmentation mask inside ROI
    overlay = annotated.copy()
    roi_overlay = overlay[y1:y2, x1:x2]
    roi_overlay[final_mask > 0] = (46, 204, 113)
    cv2.addWeighted(overlay, 0.38, annotated, 0.62, 0, annotated)

    # Draw ingredient contours shifted to full-frame coordinates
    shifted = [c + np.array([[[x1, y1]]]) for c in valid_contours]
    if shifted:
        cv2.drawContours(annotated, shifted, -1, (0, 230, 118), 2)

    # Draw ROI box
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (245, 158, 11), 2)

    # Draw Zero-Shot / Geometric Culinary Objects
    if detected_objects:
        for obj in detected_objects[:4]:
            ox1, oy1, ox2, oy2 = obj.bbox
            cv2.rectangle(annotated, (ox1, oy1), (ox2, oy2), (56, 189, 248), 2)
            tag = f"{obj.label} ({obj.reference_cm:.1f}cm)"
            cv2.putText(
                annotated,
                tag[:28],
                (ox1 + 2, max(14, oy1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (56, 189, 248),
                1,
                cv2.LINE_AA,
            )

    # Draw Temporal Action / Pour Physics vector when active pour detected
    if temporal_info and float(temporal_info.get("pour_duration_s", 0.0)) > 0:
        px_mid = (x1 + x2) // 2
        py_top = max(36, y1 + 8)
        py_bot = min(h - 32, y2)
        if py_bot > py_top + 12:
            cv2.arrowedLine(annotated, (px_mid, py_top), (px_mid, py_bot), (14, 165, 233), 2, tipLength=0.25)
        pour_tag = (
            f"{temporal_info.get('action_type', 'pour')} | "
            f"dt={temporal_info.get('pour_duration_s', 0)}s | "
            f"tilt={temporal_info.get('container_tilt_deg', 0):.0f}deg"
        )
        cv2.putText(
            annotated,
            pour_tag[:42],
            (16, max(18, h - 42)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (125, 211, 252),
            1,
            cv2.LINE_AA,
        )

    # Draw MediaPipe 21-point hand skeleton if detected
    if hand_obs.detected and len(hand_obs.landmarks_px) == 21 and mp is not None:
        for conn in mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS:
            p1 = hand_obs.landmarks_px[conn.start]
            p2 = hand_obs.landmarks_px[conn.end]
            cv2.line(annotated, p1, p2, (255, 255, 255), 2)
        for lx, ly in hand_obs.landmarks_px:
            cv2.circle(annotated, (lx, ly), 3, (31, 59, 158), -1)

    # Draw 5 cm scale bar in bottom-left
    bar_px = max(20, min(w - 40, int(round(scale.px_per_cm * 5.0))))
    bar_y = h - 22
    cv2.line(annotated, (16, bar_y), (16 + bar_px, bar_y), (255, 255, 255), 3)
    cv2.putText(
        annotated,
        f"5cm ({scale.px_per_cm:.1f} px/cm | {scale.basis})",
        (16, max(18, bar_y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    area_cm2 = area_px / max(scale.px_per_cm ** 2, 1.0)
    hud = f"{label_text} | A={area_px:.0f}px ({area_cm2:.1f}cm2) | blur={blur_var:.0f}"
    cv2.rectangle(annotated, (10, 8), (min(w - 10, 460), 32), (30, 22, 18), -1)
    cv2.putText(
        annotated,
        hud[:64],
        (16, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (251, 246, 238),
        1,
        cv2.LINE_AA,
    )

    ok, enc = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    jpg_bytes = enc.tobytes() if ok else b""

    return SegmentationResult(
        frame_index=hand_obs.frame_index,
        ingredient_area_px=area_px,
        skin_occlusion_ratio=round(skin_ratio, 3),
        blur_laplacian_var=blur_var,
        roi_bbox=(x1, y1, x2, y2),
        annotated_jpeg_bytes=jpg_bytes,
    )
