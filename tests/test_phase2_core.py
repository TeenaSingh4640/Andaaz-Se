"""Phase 2 tests: strict Pydantic schemas (with gesture_analysis), calibration, and Cedar."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.shared.authz import CedarAuthorizer, family_principal, guest_principal
from backend.shared.calibration import resolve_calibrated_quantity
from backend.shared.schemas import (
    AnchorWeight,
    DadiUnit,
    GestureAnalysis,
    HumanConfirmation,
    ReferenceObject,
    VisionMomentAnalysis,
)


def _sample_vision(**overrides) -> VisionMomentAnalysis:
    base = {
        "moment_id": "m_001",
        "spoken_phrase": "thoda sa ghee dalo",
        "ingredient": "ghee",
        "action": "add",
        "gesture_analysis": GestureAnalysis(
            hand_or_utensil="steel ladle pouring from small katori",
            fill_observation="two partial ladle pours coating kadhai bottom",
            reference_comparison="roughly 1/4 of visible 150ml steel katori",
        ),
        "quantity": {
            "min": 2.0,
            "max": 3.0,
            "unit": "tbsp",
            "approx_household_equivalent": "2 to 3 tbsp",
            "basis": "reference_object",
        },
        "visual_cue": {"description": "Ghee melting in warm steel kadhai", "best_frame_index": 2},
        "sound_cue": None,
        "time_cue_seconds": 4,
        "camera_blind_cue": None,
        "confidence": "medium",
        "evidence": ["Steel spoon poured twice into kadhai"],
        "conflicts_with_speech": False,
        "needs_human": False,
        "question_for_human": None,
    }
    base.update(overrides)
    return VisionMomentAnalysis(**base)


def test_vision_schema_rejects_inverted_range():
    with pytest.raises(ValidationError):
        _sample_vision(quantity={"min": 5.0, "max": 2.0, "unit": "tbsp", "basis": "gesture"})


def test_vision_schema_requires_question_when_needs_human():
    with pytest.raises(ValidationError):
        _sample_vision(needs_human=True, question_for_human=None)


def test_calibration_human_confirmation_overrides_everything():
    vision = _sample_vision(confidence="low", needs_human=True, question_for_human="Kitna ghee dala?")
    confirm = HumanConfirmation(
        moment_id="m_001",
        confirmed_min=3.0,
        confirmed_max=4.0,
        unit="tbsp",
        ask_dadi_note="Pure desi ghee",
        confirmed_by="user_123",
    )
    qty = resolve_calibrated_quantity(
        vision=vision,
        spoken_text="thoda sa ghee dalo",
        reference_object=ReferenceObject(name="steel katori", volume_ml=150),
        human_confirmation=confirm,
    )
    assert qty.source == "human_confirmed"
    assert qty.trust_badge == "Verified by Family"
    assert qty.confidence == "high"
    assert qty.min == 3.0 and qty.max == 4.0


def test_calibration_anchor_weight_clamps_upper_bound():
    vision = _sample_vision(
        ingredient="sugar",
        quantity={"min": 100.0, "max": 300.0, "unit": "g", "basis": "anchor_weight"},
    )
    qty = resolve_calibrated_quantity(
        vision=vision,
        spoken_text="cheeni dalo",
        anchor_weights=[AnchorWeight(ingredient="sugar", total_amount=200.0, unit="g")],
    )
    assert qty.source == "weighed"
    assert qty.trust_badge == "Anchored to Scale"
    assert qty.max == 200.0
    assert qty.min == 100.0


def test_calibration_dadi_personal_unit_applies_range():
    vision = _sample_vision(
        spoken_phrase="ek mutthi cheeni daal do",
        ingredient="sugar (cheeni)",
        quantity={
            "min": 1.0,
            "max": 1.0,
            "unit": "handful",
            "approx_household_equivalent": "2.5 to 3.5 tbsp",
            "basis": "dadi_unit",
        },
    )
    qty = resolve_calibrated_quantity(
        vision=vision,
        spoken_text="ek mutthi cheeni daal do",
        dadi_units=[
            DadiUnit(
                family_id="fam_1",
                unit_name="dadi_mutthi",
                label_hi="Ek mutthi",
                equivalent_g=38.0,
                calibrated_by="dadi",
            )
        ],
    )
    assert qty.source == "human_confirmed"
    assert qty.basis == "dadi_unit"
    assert qty.unit == "g"
    assert qty.min < 38.0 < qty.max


def test_cedar_policy_enforces_guest_and_owner_boundaries():
    authz = CedarAuthorizer()
    guest = guest_principal()
    owner = family_principal("user_alice")
    other_user = family_principal("user_bob")

    demo_recipe = {"is_demo": True, "is_published": True, "owner_id": "demo_system"}
    private_recipe = {"is_demo": False, "is_published": False, "owner_id": "user_alice"}
    private_video = {"owner_id": "user_alice", "is_demo": False}

    assert authz.authorize(guest, "ReadDemoRecipe", "Recipe", "demo_gajar", demo_recipe).allowed
    assert authz.authorize(guest, "RunPanCheck", "Recipe", "demo_gajar", demo_recipe).allowed
    assert not authz.authorize(guest, "ReadPrivateRecipe", "Recipe", "rec_1", private_recipe).allowed
    assert not authz.authorize(guest, "ViewRawVideo", "VideoAsset", "vid_1", private_video).allowed
    assert not authz.authorize(guest, "DeleteMyData", "Recipe", "rec_1", private_recipe).allowed
    assert not authz.authorize(guest, "SubmitHitlConfirmation", "Recipe", "rec_1", private_recipe).allowed

    assert authz.authorize(owner, "ReadPrivateRecipe", "Recipe", "rec_1", private_recipe).allowed
    assert authz.authorize(owner, "ViewRawVideo", "VideoAsset", "vid_1", private_video).allowed
    assert authz.authorize(owner, "SubmitHitlConfirmation", "Recipe", "rec_1", private_recipe).allowed
    assert authz.authorize(owner, "DeleteMyData", "Recipe", "rec_1", private_recipe).allowed

    assert not authz.authorize(other_user, "ReadPrivateRecipe", "Recipe", "rec_1", private_recipe).allowed
    assert not authz.authorize(other_user, "ViewRawVideo", "VideoAsset", "vid_1", private_video).allowed
    assert not authz.authorize(other_user, "DeleteMyData", "Recipe", "rec_1", private_recipe).allowed
