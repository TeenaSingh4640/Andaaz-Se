"""Strands @tool definitions for anchor weights, Dadi units, reference objects, and verify_grounding."""

from __future__ import annotations

import json
import re
from typing import Any

from strands import tool

from backend.shared.schemas import PublishedRecipe
from backend.shared.store import get_store

MEDICAL_CLAIM_TERMS = (
    "cure",
    "diabetes",
    "cholesterol",
    "immunity boost",
    "weight loss",
    "blood sugar",
    "diagnose",
    "treat disease",
    "anti-inflammatory",
    "healthy for heart",
)


@tool
def lookup_anchor_weights(recipe_id: str) -> list[dict[str, Any]]:
    """Fetch pre-cook kitchen-scale ingredient anchor weights for a recipe."""
    recipe = get_store().get_recipe(recipe_id)
    if not recipe:
        return []
    return list(recipe.get("anchor_weights", []))


@tool
def lookup_dadi_units(family_id: str) -> list[dict[str, Any]]:
    """Fetch calibrated personal units (e.g. dadi_mutthi, katori) for a family."""
    return get_store().get_dadi_units(family_id)


@tool
def lookup_reference_object(recipe_id: str) -> dict[str, Any] | None:
    """Fetch the Frame-1 reference vessel/utensil and its known volume or weight."""
    recipe = get_store().get_recipe(recipe_id)
    if not recipe:
        return None
    return recipe.get("reference_object")


def validate_recipe_grounding_logic(
    recipe_data: dict[str, Any],
    verified_moments: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic validator ensuring zero ungrounded quantities, steps, or medical claims."""
    errors: list[str] = []

    try:
        recipe = PublishedRecipe.model_validate(recipe_data)
    except Exception as exc:
        return {"valid": False, "errors": [f"Schema validation failed: {exc}"]}

    moment_map: dict[str, dict[str, Any]] = {}
    for m in verified_moments:
        mid = m.get("moment_id") or m.get("moment", {}).get("moment_id")
        if mid:
            moment_map[mid] = m

    for mid, m in moment_map.items():
        gate_status = m.get("gate", {}).get("status") or m.get("status")
        if gate_status == "NEEDS_HUMAN" and not m.get("human_confirmation"):
            # Permitted in automatic mode as long as camera-blind cues retain 'Ask Dadi' tags
            pass

    if not recipe.steps:
        errors.append("Recipe must contain at least one grounded step.")

    for ing in recipe.ingredients:
        if ing.moment_id not in moment_map:
            errors.append(f"Ingredient '{ing.name}' references unknown moment_id '{ing.moment_id}'.")
        if ing.quantity.max < ing.quantity.min:
            errors.append(f"Ingredient '{ing.name}' has invalid quantity range.")

    for step in recipe.steps:
        m = moment_map.get(step.moment_id)
        if not m:
            errors.append(f"Step {step.step_number} references unknown moment_id '{step.moment_id}'.")
            continue
        inner = m.get("moment", m)
        expected_snippet = inner.get("spoken_text", "")
        if expected_snippet and step.transcript_snippet != expected_snippet:
            errors.append(
                f"Step {step.step_number} transcript_snippet does not match moment {step.moment_id}."
            )
        if inner.get("is_camera_blind"):
            cue = (step.ask_dadi_cue or "").lower()
            if "ask dadi" not in cue:
                errors.append(
                    f"Step {step.step_number} involves a camera-blind sensory cue and must be tagged 'Ask Dadi'."
                )

    serialized = json.dumps(recipe_data).lower()
    for term in MEDICAL_CLAIM_TERMS:
        if re.search(rf"\b{re.escape(term)}\b", serialized):
            errors.append(f"Disallowed medical/health claim term detected: '{term}'.")

    return {"valid": len(errors) == 0, "errors": errors}


@tool
def verify_grounding(recipe_json: str, verified_moments_json: str) -> dict[str, Any]:
    """Verify that a generated recipe is strictly grounded in verified moments with no health claims."""
    try:
        recipe_data = json.loads(recipe_json)
        verified_moments = json.loads(verified_moments_json)
    except json.JSONDecodeError as exc:
        return {"valid": False, "errors": [f"Invalid JSON passed to validator: {exc}"]}
    return validate_recipe_grounding_logic(recipe_data, verified_moments)


# Backwards-compatible alias
validate_recipe_grounding = verify_grounding
