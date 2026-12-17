"""Stage 5: OpenCV Pan-State & Visual Cooking Cue Analysis (HSV/LAB, Gloss, Canny, Laplacian)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PanStateMetrics:
    best_frame_index: int
    sharpness_laplacian_var: float
    edge_density: float
    gloss_highlight_ratio: float
    mean_lab_l: float
    mean_lab_a: float
    mean_lab_b: float
    browning_delta_e: float
    pan_summary: str


def _center_pan_roi(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    y1, y2 = int(h * 0.18), int(h * 0.85)
    x1, x2 = int(w * 0.18), int(w * 0.82)
    return frame_bgr[y1:y2, x1:x2]


def analyze_pan_frames(frames_bgr: list[np.ndarray]) -> PanStateMetrics:
    """Compute LAB color shift, specular gloss ratio, Canny edge density, and sharpest frame index."""
    if not frames_bgr:
        return PanStateMetrics(
            best_frame_index=0,
            sharpness_laplacian_var=0.0,
            edge_density=0.0,
            gloss_highlight_ratio=0.0,
            mean_lab_l=0.0,
            mean_lab_a=0.0,
            mean_lab_b=0.0,
            browning_delta_e=0.0,
            pan_summary="No frames provided for pan analysis.",
        )

    sharpness_scores: list[float] = []
    lab_means: list[tuple[float, float, float]] = []
    gloss_ratios: list[float] = []
    edge_densities: list[float] = []

    for frame in frames_bgr:
        roi = _center_pan_roi(frame)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_scores.append(sharp)

        edges = cv2.Canny(gray, 70, 160)
        edge_densities.append(float(np.count_nonzero(edges)) / max(float(edges.size), 1.0))

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        # Specular oil/ghee gloss: high value (V>=215) + low saturation (S<=65)
        gloss_mask = (hsv[..., 2] >= 215) & (hsv[..., 1] <= 65)
        gloss_ratios.append(float(np.count_nonzero(gloss_mask)) / max(float(gray.size), 1.0))

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        lab_means.append(
            (
                float(np.mean(lab[..., 0])),
                float(np.mean(lab[..., 1])),
                float(np.mean(lab[..., 2])),
            )
        )

    best_idx = int(np.argmax(sharpness_scores))
    first_l, first_a, first_b = lab_means[0]
    last_l, last_a, last_b = lab_means[-1]
    delta_e = round(
        float(np.sqrt((last_l - first_l) ** 2 + (last_a - first_a) ** 2 + (last_b - first_b) ** 2)),
        2,
    )

    best_sharp = round(sharpness_scores[best_idx], 2)
    best_edge = round(edge_densities[best_idx], 4)
    best_gloss = round(gloss_ratios[best_idx], 4)
    l_val, a_val, b_val = [round(v, 1) for v in lab_means[best_idx]]

    cues: list[str] = []
    if delta_e >= 6.0:
        cues.append(f"Noticeable LAB color transition (ΔE={delta_e})")
    if best_gloss >= 0.04:
        cues.append(f"Visible surface sheen/oil gloss ({best_gloss * 100:.1f}%)")
    if best_edge >= 0.05:
        cues.append(f"Rich granular texture density ({best_edge * 100:.1f}%)")
    if not cues:
        cues.append(f"Uniform pan surface (LAB L={l_val}, gloss={best_gloss * 100:.1f}%)")

    return PanStateMetrics(
        best_frame_index=best_idx,
        sharpness_laplacian_var=best_sharp,
        edge_density=best_edge,
        gloss_highlight_ratio=best_gloss,
        mean_lab_l=l_val,
        mean_lab_a=a_val,
        mean_lab_b=b_val,
        browning_delta_e=delta_e,
        pan_summary="; ".join(cues),
    )
