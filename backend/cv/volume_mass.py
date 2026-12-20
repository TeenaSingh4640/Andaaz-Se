"""Stage 4: Geometric Volumetric & Bulk-Density Mass Estimation Engine."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.cv.hand_tracker import HandObservation, TemporalActionMetrics
from backend.cv.scale_calibrator import ScaleCalibration
from backend.cv.segmentation import SegmentationResult

DENSITY_TABLE_PATH = Path(__file__).resolve().parent / "density_table.json"


@lru_cache(maxsize=1)
def load_density_table() -> dict[str, Any]:
    """Optional fast-lookup bulk density cache; never treated as a hard constraint."""
    try:
        if DENSITY_TABLE_PATH.exists():
            return json.loads(DENSITY_TABLE_PATH.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"ingredients": {}}


CATEGORY_DENSITY_PROFILES: dict[str, dict[str, Any]] = {
    "liquid": {
        "density_min": 0.96,
        "density_max": 1.08,
        "state": "liquid",
        "category": "liquid_sauce_batter",
    },
    "dry_powder": {
        "density_min": 0.48,
        "density_max": 0.68,
        "state": "solid",
        "grams_per_tsp": 2.8,
        "grams_per_tbsp": 8.4,
        "category": "dry_flour_spice_powder",
    },
    "leafy_herb": {
        "density_min": 0.22,
        "density_max": 0.36,
        "state": "solid",
        "grams_per_cup": 30.0,
        "category": "leafy_greens_herbs",
    },
    "grain_pasta": {
        "density_min": 0.56,
        "density_max": 0.78,
        "state": "solid",
        "grams_per_cup": 115.0,
        "category": "grains_pasta_legumes",
    },
    "dense_solid": {
        "density_min": 0.85,
        "density_max": 1.05,
        "state": "solid",
        "grams_per_tbsp": 14.0,
        "category": "cheese_dairy_protein",
    },
    "chopped_produce": {
        "density_min": 0.52,
        "density_max": 0.72,
        "state": "solid",
        "grams_per_cup": 135.0,
        "category": "chopped_vegetables",
    },
}


def infer_open_ended_density(ingredient_guess: str) -> dict[str, Any] | None:
    """Infer realistic culinary bulk density dynamically for any unlisted dish ingredient."""
    lower = ingredient_guess.lower()
    if any(k in lower for k in (
        "batter", "sauce", "broth", "stock", "puree", "chutney", "coconut milk",
        "cream", "curd", "yogurt", "dahi", "buttermilk", "vinegar", "water", "paani",
        "tamarind", "imli", "olive oil", "sesame oil", "ghee", "juice",
    )):
        return dict(CATEGORY_DENSITY_PROFILES["liquid"])
    if any(k in lower for k in (
        "powder", "flour", "atta", "maida", "besan", "rava", "suji", "semolina",
        "cornflour", "oregano", "chilli flakes", "cocoa", "spice", "seasoning", "chili",
    )):
        return dict(CATEGORY_DENSITY_PROFILES["dry_powder"])
    if any(k in lower for k in (
        "leaves", "leaf", "curry leaf", "kadi patta", "basil", "mint", "pudina",
        "spinach", "palak", "methi", "cilantro", "parsley", "coriander",
    )):
        return dict(CATEGORY_DENSITY_PROFILES["leafy_herb"])
    if any(k in lower for k in (
        "rice", "chawal", "basmati", "pasta", "penne", "spaghetti", "macaroni",
        "noodles", "quinoa", "oats", "lentil", "rajma", "chana", "chickpea", "vermicelli",
    )):
        return dict(CATEGORY_DENSITY_PROFILES["grain_pasta"])
    if any(k in lower for k in (
        "cheese", "mozzarella", "parmesan", "cheddar", "tofu", "chicken", "egg",
        "mutton", "fish", "prawns", "shrimp", "curd",
    )):
        return dict(CATEGORY_DENSITY_PROFILES["dense_solid"])
    if any(k in lower for k in (
        "mushroom", "broccoli", "carrot", "zucchini", "drumstick", "brinjal", "eggplant",
        "okra", "bhindi", "cabbage", "cauliflower", "gobhi", "corn", "pepper", "bean",
    )):
        return dict(CATEGORY_DENSITY_PROFILES["chopped_produce"])
    return None


CONSERVATIVE_OPEN_ENDED_DENSITY: dict[str, Any] = {
    "density_min": 0.45,
    "density_max": 0.95,
    "state": "solid",
    "density_source": "conservative_open_ended",
    "density_uncertainty_penalty": 0.18,
}


def lookup_ingredient_density(ingredient_guess: str) -> dict[str, Any]:
    """Resolve bulk density from optional cache -> category profile -> honest conservative open-ended bounds."""
    table = load_density_table().get("ingredients", {})
    lower = ingredient_guess.lower()
    for key, entry in table.items():
        if key != "default" and key in lower:
            enriched = dict(entry)
            enriched.setdefault("density_source", "cache_lookup")
            enriched.setdefault("density_uncertainty_penalty", 0.0)
            return enriched
    inferred = infer_open_ended_density(ingredient_guess)
    if inferred is not None:
        inferred["density_source"] = "category_inference"
        inferred["density_uncertainty_penalty"] = 0.06
        return inferred
    fallback = dict(table.get("default") or CONSERVATIVE_OPEN_ENDED_DENSITY)
    fallback["density_min"] = min(float(fallback.get("density_min", 0.45)), 0.45)
    fallback["density_max"] = max(float(fallback.get("density_max", 0.95)), 0.95)
    fallback["density_source"] = "conservative_open_ended"
    fallback["density_uncertainty_penalty"] = 0.18
    return fallback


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
    density_source: str = "cache_lookup"
    density_range_g_cm3: tuple[float, float] = (0.5, 0.9)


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


def classify_gesture_proxy(
    spoken_text: str,
    moment_type: str,
    density_entry: dict[str, Any],
    temporal_action: TemporalActionMetrics | None = None,
    hand_obs: HandObservation | None = None,
    seg: SegmentationResult | None = None,
) -> str:
    lower = spoken_text.lower()
    if "mutthi" in lower or "handful" in lower or "scoop" in lower:
        return "cupped_handful"
    if "chutki" in lower or "pinch" in lower:
        return "pinch"

    is_active_pour = temporal_action is not None and temporal_action.action_type in {
        "heavy_pour",
        "thin_drizzle",
    }
    has_hand_cluster = bool(
        hand_obs is not None
        and hand_obs.detected
        and seg is not None
        and seg.ingredient_area_px >= 220.0
    )

    if temporal_action is not None:
        if is_active_pour:
            return "liquid_pour" if density_entry.get("state") == "liquid" else "bowl_pour"
        if temporal_action.action_type == "pinch_sprinkle":
            return "pinch"

    if has_hand_cluster and (
        moment_type in {"visual_cue", "action"} or "visual" in lower or "[visual" in lower
    ):
        return "bowl_pour" if seg and seg.ingredient_area_px >= 1400.0 else "cupped_handful"

    if moment_type == "visual_cue":
        return "pan_state"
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
    temporal_action: TemporalActionMetrics | None = None,
) -> VolumetricEstimate:
    """Convert segmented pixel area + temporal pour physics + scale calibration into mass intervals."""
    density_entry = lookup_ingredient_density(ingredient_guess)
    rho_min = float(density_entry["density_min"])
    rho_max = float(density_entry["density_max"])
    density_source = str(density_entry.get("density_source", "cache_lookup"))
    density_penalty = float(density_entry.get("density_uncertainty_penalty", 0.0))
    proxy = classify_gesture_proxy(
        spoken_text,
        moment_type,
        density_entry,
        temporal_action=temporal_action,
        hand_obs=hand_obs,
        seg=seg,
    )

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
    elif proxy == "bowl_pour":
        # Solid chopped/granulated ingredient poured from bowl/hand into pan
        dt_s = (
            max(0.8, temporal_action.pour_duration_s)
            if temporal_action is not None and temporal_action.active_pour_frames > 0
            else 1.6
        )
        r_eff = min(max(radius_cm, 1.8), 4.6)
        h_min = round(min(2.6, 1.1 + dt_s * 0.45), 2)
        h_max = round(min(4.2, 1.8 + dt_s * 0.75), 2)
        v_min = round((2.0 / 3.0) * math.pi * (r_eff ** 2) * h_min, 2)
        v_max = round((2.0 / 3.0) * math.pi * (r_eff ** 2) * h_max, 2)
        math_str = (
            f"Bowl/hand pour (A={area_cm2:.1f}cm², Δt={dt_s:.1f}s): "
            f"V=(2/3)πr²h → [{v_min:.1f},{v_max:.1f}] cm³"
        )
    elif proxy == "liquid_pour":
        # Temporal pour physics: directional flow duration dt + stream cross-section + tilt angle
        if temporal_action is not None and temporal_action.active_pour_frames > 0:
            active_frames = temporal_action.active_pour_frames
            dt_s = max(0.5, temporal_action.pour_duration_s)
            tilt_deg = temporal_action.container_tilt_deg
            stream_cm = round(temporal_action.stream_width_px / max(scale.px_per_cm, 1.0), 2)
            if temporal_action.action_type == "thin_drizzle":
                flow_min, flow_max = 1.8, 4.2  # thin drizzle / small spoon stream (ml/s)
            elif temporal_action.action_type == "heavy_pour":
                tilt_boost = 1.0 + min(max(tilt_deg - 35.0, 0.0) / 80.0, 0.45)
                flow_min = round(5.5 * tilt_boost, 2)
                flow_max = round(10.5 * tilt_boost, 2)
            else:
                flow_min, flow_max = 3.2, 6.8
            v_min = max(2.5, round(dt_s * flow_min, 2))
            v_max = max(v_min * 1.35, round(dt_s * flow_max, 2))
            math_str = (
                f"Pour physics ({temporal_action.action_type}): Δt={dt_s}s ({active_frames}f) · "
                f"tilt={tilt_deg}° · stream≈{stream_cm}cm × [{flow_min},{flow_max}] ml/s → "
                f"[{v_min:.1f},{v_max:.1f}] ml"
            )
        else:
            active_frames = max(1, sum(1 for m in flow_mags if m > 0.35))
            dt_s = round(active_frames / max(fps, 1.0), 2)
            flow_min, flow_max = 3.5, 7.0  # ml/s steady home bottle/spoon pour bounds
            v_min = max(6.0, dt_s * flow_min)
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

    # Compute CV uncertainty score from landmark visibility, blur, scale basis, and open-ended density uncertainty
    hand_penalty = 0.0 if hand_obs.detected else 0.35
    blur_penalty = 0.25 if seg.blur_laplacian_var < 35.0 else (0.10 if seg.blur_laplacian_var < 80.0 else 0.0)
    occlusion_penalty = 0.20 if seg.skin_occlusion_ratio > 0.75 else 0.0
    uncertainty = round(
        min(0.95, scale.scale_uncertainty + hand_penalty + blur_penalty + occlusion_penalty + density_penalty),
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
        density_source=density_source,
        density_range_g_cm3=(rho_min, rho_max),
    )
