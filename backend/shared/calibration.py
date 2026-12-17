"""Calibration hierarchy: Reference Object -> Pre-Cook Anchor Weights -> DadiUnits -> Relative."""

from __future__ import annotations

from backend.shared.schemas import (
    AnchorWeight,
    CalibratedQuantity,
    DadiUnit,
    HumanConfirmation,
    ReferenceObject,
    TrustBadge,
    VisionMomentAnalysis,
)


def _normalize_ingredient(name: str) -> str:
    return name.strip().lower()


def _normalize_unit_to_base(amount: float, unit: str) -> tuple[float, str]:
    """Convert kg/l anchor totals to g/ml for finer recipe ranges."""
    if unit == "kg":
        return amount * 1000.0, "g"
    if unit == "l":
        return amount * 1000.0, "ml"
    return amount, unit


def _trust_badge_for_source(source: str) -> TrustBadge:
    if source == "human_confirmed":
        return "Verified by Family"
    if source == "weighed":
        return "Anchored to Scale"
    return "Estimated from Video"


def resolve_calibrated_quantity(
    vision: VisionMomentAnalysis,
    spoken_text: str,
    reference_object: ReferenceObject | None = None,
    anchor_weights: list[AnchorWeight] | None = None,
    dadi_units: list[DadiUnit] | None = None,
    human_confirmation: HumanConfirmation | None = None,
) -> CalibratedQuantity:
    """Resolve quantity using the strict calibration priority order without inventing precision."""
    approx = vision.quantity.approx_household_equivalent

    if human_confirmation is not None:
        return CalibratedQuantity(
            min=human_confirmation.confirmed_min,
            max=human_confirmation.confirmed_max,
            unit=human_confirmation.unit,
            approx_household_equivalent=approx,
            source="human_confirmed",
            confidence="high",
            basis=vision.quantity.basis,
            trust_badge="Verified by Family",
            note=human_confirmation.ask_dadi_note,
        )

    anchor_weights = anchor_weights or []
    dadi_units = dadi_units or []
    spoken_lower = spoken_text.lower()
    ingredient_norm = _normalize_ingredient(vision.ingredient)

    # Priority 1: Reference Object Anchoring
    if reference_object is not None and vision.quantity.basis == "reference_object":
        return CalibratedQuantity(
            min=vision.quantity.min,
            max=vision.quantity.max,
            unit=vision.quantity.unit,
            approx_household_equivalent=approx,
            source="seen",
            confidence=vision.confidence,
            basis="reference_object",
            trust_badge="Estimated from Video",
            note=f"Anchored to {reference_object.name}",
        )

    # Priority 2: Pre-Cook Anchor Weights
    matching_anchor = next(
        (
            a
            for a in anchor_weights
            if _normalize_ingredient(a.ingredient) in ingredient_norm
            or ingredient_norm in _normalize_ingredient(a.ingredient)
            or any(tok in ingredient_norm for tok in _normalize_ingredient(a.ingredient).split())
        ),
        None,
    )
    if matching_anchor is not None and vision.quantity.basis == "anchor_weight":
        total, base_unit = _normalize_unit_to_base(
            matching_anchor.total_amount, matching_anchor.unit
        )
        clamped_max = (
            min(vision.quantity.max, total)
            if vision.quantity.unit == base_unit
            else vision.quantity.max
        )
        clamped_min = min(vision.quantity.min, clamped_max)
        return CalibratedQuantity(
            min=round(clamped_min, 2),
            max=round(clamped_max, 2),
            unit=vision.quantity.unit,
            approx_household_equivalent=approx,
            source="weighed",
            confidence=vision.confidence,
            basis="anchor_weight",
            trust_badge="Anchored to Scale",
            note=f"Bounded by pre-cook anchor ({matching_anchor.total_amount} {matching_anchor.unit})",
        )

    # Priority 3: Dadi's Personal Units (explicit basis=='dadi_unit' or spoken match)
    for dunit in dadi_units:
        token = dunit.unit_name.lower().replace("dadi_", "")
        if (
            vision.quantity.basis == "dadi_unit"
            or token in spoken_lower
            or dunit.unit_name.lower() in spoken_lower
        ):
            if dunit.equivalent_g is not None:
                count_min = (
                    max(vision.quantity.min, 1.0)
                    if vision.quantity.unit in ("handful", "katori", "pinch")
                    else 1.0
                )
                count_max = (
                    max(vision.quantity.max, count_min)
                    if vision.quantity.unit in ("handful", "katori", "pinch")
                    else count_min
                )
                return CalibratedQuantity(
                    min=round(count_min * dunit.equivalent_g * 0.85, 1),
                    max=round(count_max * dunit.equivalent_g * 1.15, 1),
                    unit="g",
                    approx_household_equivalent=approx or f"~{count_min:g} {token}",
                    source="human_confirmed",
                    confidence="medium",
                    basis="dadi_unit",
                    trust_badge="Verified by Family",
                    note=f"Calibrated via {dunit.unit_name} (~{dunit.equivalent_g}g each)",
                )
            if dunit.equivalent_ml is not None:
                return CalibratedQuantity(
                    min=round(dunit.equivalent_ml * 0.85, 1),
                    max=round(dunit.equivalent_ml * 1.15, 1),
                    unit="ml",
                    approx_household_equivalent=approx,
                    source="human_confirmed",
                    confidence="medium",
                    basis="dadi_unit",
                    trust_badge="Verified by Family",
                    note=f"Calibrated via {dunit.unit_name} (~{dunit.equivalent_ml}ml each)",
                )

    # Priority 4: Relative Amounts Fallback / Direct visual observation
    source = (
        "seen"
        if vision.quantity.basis
        in (
            "hand_biometric",
            "utensil_anchor",
            "gesture",
            "relative",
            "reference_object",
            "anchor_weight",
            "dadi_unit",
        )
        else "spoken"
    )
    return CalibratedQuantity(
        min=vision.quantity.min,
        max=vision.quantity.max,
        unit=vision.quantity.unit,
        approx_household_equivalent=approx,
        source=source,  # type: ignore[arg-type]
        confidence=vision.confidence,
        basis=vision.quantity.basis,
        trust_badge=_trust_badge_for_source(source),
        note="Relative/visual estimate; confirm with family if uncertain"
        if vision.quantity.basis == "not_visible"
        else None,
    )
