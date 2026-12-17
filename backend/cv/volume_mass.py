"""Stage 4: Geometric Volumetric & Bulk-Density Mass Estimation Engine."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.cv.hand_tracker import HandObservation
from backend.cv.scale_calibrator import ScaleCalibration
from backend.cv.segmentation import SegmentationResult

DENSITY_TABLE_PATH = Path(__file__).resolve().parent / "density_table.json"


@lru_cache(maxsize=1)
def load_density_table() -> dict[str, Any]:
    return json.loads(DENSITY_TABLE_PATH.read_text(encoding="utf-8"))


def lookup_ingredient_density(ingredient_guess: str) -> dict[str, Any]:
    table = load_density_table()["ingredients"]
    lower = ingredient_guess.lower()
    for key, entry in table.items():
        if key != "default" and key in lower:
            return entry
    return table["default"]


@dataclass
class VolumetricEstimate:
    gesture_proxy: str  # "cupped_handful" | "pinch" | "spoon_mound" | "liquid_pour" | "pan_state"
    area_cm2: float
    equivalent_radius_cm: float
    volume_min_cm3: float
    volume_max_cm3: float
    min_grams: float
    max_grams: float
    household_equivalent: str
    cv_uncertainty_score: float  # 0.0 (certain) .. 1.0 (uncertain)
    math_summary: str


def _format_household_equivalent(
    min_g: float,
    max_g: float,
    min_ml: float,
    max_ml: float,
    density_entry: dict[str, Any],
    gesture_proxy: str,
) -> str:
    if gesture_proxy == "pinch":
        return f"~{round((min_ml + max_ml) / 2.0 / 5.0, 2)} tsp (1–2 pinches)"
    if density_entry.get("state") == "liquid":
        tbsp_min = round(min_ml / 15.0, 1)
        tbsp_max = round(max_ml / 15.0, 1)
        return f"{tbsp_min}–{tbsp_max} tbsp"
    if "grams_per_tsp" in density_entry:
        g_tsp = float(density_entry["grams_per_tsp"])
        return f"{round(min_g / g_tsp, 1)}–{round(max_g / g_tsp, 1)} tsp"
    if "grams_per_tbsp" in density_entry:
        g_tbsp = float(density_entry["grams_per_tbsp"])
        return f"{round(min_g / g_tbsp, 1)}–{round(max_g / g_tbsp, 1)} tbsp"
    if "grams_per_cup" in density_entry:
        g_cup = float(density_entry["grams_per_cup"])
        return f"{round(min_g / g_cup, 2)}–{round(max_g / g_cup, 2)} cup"
    return f"{round(min_ml / 15.0, 1)}–{round(max_ml / 15.0, 1)} tbsp"


def classify_gesture_proxy(spoken_text: str, moment_type: str, density_entry: dict[str, Any]) -> str:
    lower = spoken_text.lower()
    if moment_type == "visual_cue":
        return "pan_state"
    if "mutthi" in lower or "handful" in lower:
        return "cupped_handful"
    if "chutki" in lower or "pinch" in lower:
        return "pinch"
    if density_entry.get("state") == "liquid":
        return "liquid_pour"
    return "spoon_mound"


def estimate_volume_and_mass(
    spoken_text: str,
    moment_type: str,
    ingredient_guess: str,
    scale: ScaleCalibration,
    hand_obs: HandObservation,
    seg: SegmentationResult,
    flow_mags: list[float],
    fps: float = 2.5,
) -> VolumetricEstimate:
    """Convert segmented pixel area + scale calibration into physical volume and mass intervals."""
    density_entry = lookup_ingredient_density(ingredient_guess)
    rho_min = float(density_entry["density_min"])
    rho_max = float(density_entry["density_max"])
    proxy = classify_gesture_proxy(spoken_text, moment_type, density_entry)

    area_cm2 = round(seg.ingredient_area_px / max(scale.px_per_cm ** 2, 1.0), 2)
    radius_cm = round(math.sqrt(max(area_cm2, 0.01) / math.pi), 2)

    if proxy == "pan_state":
        return VolumetricEstimate(
            gesture_proxy="pan_state",
            area_cm2=area_cm2,
            equivalent_radius_cm=radius_cm,
            volume_min_cm3=0.0,
            volume_max_cm3=0.0,
            min_grams=0.0,
            max_grams=0.0,
            household_equivalent="Visual pan-state cue (no mass added)",
            cv_uncertainty_score=0.15 if seg.blur_laplacian_var >= 40 else 0.55,
            math_summary=f"Pan-state inspection: A={area_cm2} cm2, blur_var={seg.blur_laplacian_var}",
        )

    # Geometric volumetric proxy
    if proxy == "cupped_handful":
        # Half-ellipsoid / spherical-cap: V = (2/3) * pi * r^2 * h
        # Clamp projected radius to plausible palm cup bounds (1.8..4.5 cm) when hand-locked
        r_eff = min(max(radius_cm, 1.8), 4.2) if hand_obs.detected else min(max(radius_cm, 1.5), 4.5)
        h_min = round(max(1.2, r_eff * hand_obs.finger_curl_ratio * 0.75), 2)
        h_max = round(min(3.8, r_eff * hand_obs.finger_curl_ratio * 1.15), 2)
        v_min = (2.0 / 3.0) * math.pi * (r_eff ** 2) * h_min
        v_max = (2.0 / 3.0) * math.pi * (r_eff ** 2) * h_max
        math_str = (
            f"Half-ellipsoid V=(2/3)πr²h: r={r_eff:.2f}cm, h=[{h_min},{h_max}]cm "
            f"(curl={hand_obs.finger_curl_ratio}) → [{v_min:.1f},{v_max:.1f}] cm³"
        )
    elif proxy == "pinch":
        # Pinch aperture (#4-#8) mapped to calibrated 0.3..1.2 ml
        aperture_cm = (
            hand_obs.pinch_aperture_px / max(scale.px_per_cm, 1.0)
            if hand_obs.detected
            else 1.2
        )
        factor = min(max(aperture_cm / 1.5, 0.5), 1.4)
        v_min = round(0.3 * factor, 2)
        v_max = round(1.0 * factor, 2)
        math_str = (
            f"Pinch aperture d={aperture_cm:.2f}cm → calibrated pinch volume [{v_min},{v_max}] ml"
        )
    elif proxy == "liquid_pour":
        # Continuous pour duration dt via optical flow active frames x aperture flow-rate bounds
        active_frames = max(1, sum(1 for m in flow_mags if m > 0.35))
        dt_s = round(active_frames / max(fps, 1.0), 2)
        flow_min, flow_max = 4.0, 7.5  # ml/s steady home bottle/spoon pour bounds
        v_min = max(10.0, dt_s * flow_min)
        v_max = max(v_min * 1.35, dt_s * flow_max)
        math_str = (
            f"Pour flow Δt={dt_s}s ({active_frames} active frames) × [{flow_min},{flow_max}] ml/s "
            f"→ [{v_min:.1f},{v_max:.1f}] ml"
        )
    else:
        # Spoon mound: spherical-cap over spoon bowl area
        r_eff = min(max(radius_cm, 0.8), 2.4)
        h_min, h_max = 0.5, 1.1
        v_min = (1.0 / 6.0) * math.pi * h_min * (3 * (r_eff ** 2) + h_min ** 2)
        v_max = (1.0 / 6.0) * math.pi * h_max * (3 * (r_eff ** 2) + h_max ** 2)
        math_str = (
            f"Spoon spherical-cap V=(πh/6)(3r²+h²): r={r_eff:.2f}cm, h=[{h_min},{h_max}]cm "
            f"→ [{v_min:.1f},{v_max:.1f}] cm³"
        )

    # Apply scale uncertainty + bulk density range
    v_min_unc = round(v_min * (1.0 - scale.scale_uncertainty * 0.5), 2)
    v_max_unc = round(v_max * (1.0 + scale.scale_uncertainty * 0.5), 2)
    min_g = round(v_min_unc * rho_min, 1)
    max_g = round(v_max_unc * rho_max, 1)

    # Compute CV uncertainty score from landmark visibility, blur, and scale basis
    hand_penalty = 0.0 if hand_obs.detected else 0.35
    blur_penalty = 0.25 if seg.blur_laplacian_var < 35.0 else (0.10 if seg.blur_laplacian_var < 80.0 else 0.0)
    occlusion_penalty = 0.20 if seg.skin_occlusion_ratio > 0.75 else 0.0
    uncertainty = round(
        min(0.95, scale.scale_uncertainty + hand_penalty + blur_penalty + occlusion_penalty),
        3,
    )

    equiv = _format_household_equivalent(
        min_g, max_g, v_min_unc, v_max_unc, density_entry, proxy
    )

    return VolumetricEstimate(
        gesture_proxy=proxy,
        area_cm2=area_cm2,
        equivalent_radius_cm=radius_cm,
        volume_min_cm3=v_min_unc,
        volume_max_cm3=v_max_unc,
        min_grams=min_g,
        max_grams=max_g,
        household_equivalent=equiv,
        cv_uncertainty_score=uncertainty,
        math_summary=math_str,
    )
