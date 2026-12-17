"""Deterministic Confidence Gate evaluating CV uncertainty, conflicts, wide ranges, and sensory cues."""

from __future__ import annotations

from typing import Any

from backend.shared.schemas import DetectedMoment, MomentGateResult, VisionMomentAnalysis
from backend.shared.store import RecipeStore, get_store


def evaluate_moment_gate(
    moment: DetectedMoment,
    vision: VisionMomentAnalysis,
    cv_telemetry: dict[str, Any] | None = None,
) -> MomentGateResult:
    """Apply deterministic gating rules to decide VERIFIED vs NEEDS_HUMAN."""
    reasons: list[str] = []
    ask_dadi_cue = False

    if vision.confidence == "low":
        reasons.append("low_confidence")

    if vision.conflicts_with_speech:
        reasons.append("conflicts_with_speech")

    if moment.is_camera_blind:
        reasons.append("camera_blind_cue")
        ask_dadi_cue = True

    q_max = vision.quantity.max
    q_min = vision.quantity.min
    if q_max > 0 and ((q_max - q_min) / q_max) > 0.6:
        reasons.append("wide_quantity_range")

    cv_data = cv_telemetry or vision.cv_telemetry or {}
    cv_unc = vision.cv_uncertainty_score
    if cv_unc is None and cv_data:
        cv_unc = cv_data.get("volumetric", {}).get("cv_uncertainty_score")
    if cv_unc is not None and float(cv_unc) > 0.65:
        reasons.append("high_cv_uncertainty")

    scale_basis = cv_data.get("scale_calibration", {}).get("basis")
    hand_detected = cv_data.get("hand_tracking", {}).get("detected")
    gesture_proxy = cv_data.get("volumetric", {}).get("gesture_proxy")
    if (
        gesture_proxy in {"cupped_handful", "pinch"}
        and hand_detected is False
        and scale_basis == "uncalibrated_fallback"
    ):
        reasons.append("no_hand_or_scale_lock")

    if vision.needs_human and "vision_flagged" not in reasons:
        reasons.append("vision_flagged")

    status = "NEEDS_HUMAN" if reasons else "VERIFIED"
    question = vision.question_for_human
    if status == "NEEDS_HUMAN" and not question:
        if ask_dadi_cue:
            question = (
                f"Cook mentioned '{moment.spoken_text}'. Ask Dadi what sensory cue to watch for and add a note."
            )
        else:
            question = (
                f"Please confirm the amount for {vision.ingredient} at '{moment.spoken_text}'."
            )

    return MomentGateResult(
        moment_id=moment.moment_id,
        status=status,  # type: ignore[arg-type]
        reasons=reasons,
        ask_dadi_cue=ask_dadi_cue,
        question_for_human=question,
    )


def lambda_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions CONFIDENCE_GATE handler."""
    recipe_id = event["recipe_id"]
    active_store = get_store(store)

    moment_records = event.get("analyzed_moments") or active_store.get_moments(recipe_id)
    gate_results: list[dict[str, Any]] = []
    needs_human_ids: list[str] = []

    for rec in moment_records:
        moment = DetectedMoment.model_validate(rec.get("moment", rec))
        vision = VisionMomentAnalysis.model_validate(rec["vision"])
        gate = evaluate_moment_gate(moment, vision, cv_telemetry=rec.get("cv_telemetry"))
        gate_results.append(gate.model_dump())
        if gate.status == "NEEDS_HUMAN":
            needs_human_ids.append(moment.moment_id)

        existing = active_store.get_moment(recipe_id, moment.moment_id) or {}
        existing.update({"gate": gate.model_dump(), "status": gate.status})
        active_store.save_moment(existing)

    return {
        "recipe_id": recipe_id,
        "needs_human": len(needs_human_ids) > 0,
        "needs_human_moment_ids": needs_human_ids,
        "gate_results": gate_results,
    }
