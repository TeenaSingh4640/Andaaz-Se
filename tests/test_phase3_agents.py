"""Phase 3 tests: Strands VisionAnalyzerAgent (gesture_analysis), RecipeWriterAgent, verify_grounding, and Polly."""

from __future__ import annotations

import pytest

from backend.agents.recipe_agent import GroundingValidationError, RecipeWriterAgent
from backend.agents.tools import validate_recipe_grounding_logic
from backend.agents.vision_agent import VisionAnalyzerAgent
from backend.lambdas.polly_service import synthesize_recipe_audio
from backend.shared.calibration import resolve_calibrated_quantity
from backend.shared.config import AppConfig
from backend.shared.schemas import (
    DetectedMoment,
    HumanConfirmation,
    MomentGateResult,
    ReferenceObject,
    VerifiedMoment,
)


def _test_config() -> AppConfig:
    return AppConfig(
        aws_region="ap-south-1",
        s3_bucket="test-bucket",
        recipes_table="AndaazSeRecipes",
        moments_table="AndaazSeMoments",
        dadi_units_table="DadiUnits",
        state_machine_arn="",
        bedrock_vision_model_id="apac.amazon.nova-pro-v1:0",
        bedrock_text_model_id="apac.amazon.nova-lite-v1:0",
        bedrock_guardrail_id=None,
        bedrock_guardrail_version=None,
        use_mock_llm=True,
        localstack_endpoint=None,
        transcribe_vocab_name="andaaz-se-hinglish-vocab",
    )


def test_vision_agent_ek_mutthi_cheeni_gesture_breakdown():
    agent = VisionAnalyzerAgent(config=_test_config())
    moment = DetectedMoment(
        moment_id="m_03",
        recipe_id="rec_1",
        start_ms=28000,
        end_ms=33000,
        spoken_text="ek mutthi cheeni daal do",
        matched_phrase="ek mutthi",
        ingredient_guess="sugar (cheeni)",
        type="quantity",
    )
    analysis = agent.analyze_moment(
        moment=moment,
        family_id="fam_1",
        frames_bytes=[b"f0", b"f1", b"f2", b"f3"],
        reference_object={"name": "150ml steel katori", "volume_ml": 150},
    )
    assert analysis.spoken_phrase == "ek mutthi cheeni daal do"
    assert "palm" in analysis.gesture_analysis.hand_or_utensil.lower()
    assert analysis.quantity.min == 30.0 and analysis.quantity.max == 45.0
    assert analysis.quantity.approx_household_equivalent == "2.5 to 3.5 tbsp"
    assert analysis.quantity.basis == "gesture"
    assert analysis.needs_human is True


def test_vision_agent_handles_vague_phrase_with_reference_object():
    agent = VisionAnalyzerAgent(config=_test_config())
    moment = DetectedMoment(
        moment_id="m_ghee",
        recipe_id="rec_1",
        start_ms=10000,
        end_ms=14000,
        spoken_text="ab thoda sa ghee dalo",
        ingredient_guess="ghee",
        type="quantity",
    )
    analysis = agent.analyze_moment(
        moment=moment,
        family_id="fam_1",
        frames_bytes=[b"frame0", b"frame1", b"frame2", b"frame3"],
        reference_object={"name": "steel tablespoon", "volume_ml": 15},
    )
    assert analysis.moment_id == "m_ghee"
    assert analysis.quantity.min <= analysis.quantity.max
    assert analysis.quantity.basis == "reference_object"
    assert not analysis.needs_human


def test_vision_agent_flags_camera_blind_cue_for_human():
    agent = VisionAnalyzerAgent(config=_test_config())
    moment = DetectedMoment(
        moment_id="m_smell",
        recipe_id="rec_1",
        start_ms=42000,
        end_ms=47000,
        spoken_text="jab tak khushboo aaye tab tak bhuno",
        ingredient_guess="gajar and ghee",
        type="visual_cue",
        is_camera_blind=True,
        camera_blind_reason="Aroma ('khushboo aaye') is not visible on video",
    )
    analysis = agent.analyze_moment(
        moment=moment,
        family_id="fam_1",
        frames_bytes=[b"f0", b"f1", b"f2", b"f3"],
    )
    assert analysis.confidence == "low"
    assert analysis.needs_human is True
    assert analysis.camera_blind_cue is not None
    assert "Ask Dadi" in (analysis.question_for_human or "")


def test_recipe_writer_blocks_unresolved_human_review():
    vision_agent = VisionAnalyzerAgent(config=_test_config())
    writer = RecipeWriterAgent(config=_test_config())
    moment = DetectedMoment(
        moment_id="m_smell",
        recipe_id="rec_1",
        start_ms=42000,
        end_ms=47000,
        spoken_text="jab tak khushboo aaye tab tak bhuno",
        ingredient_guess="gajar and ghee",
        type="visual_cue",
        is_camera_blind=True,
        camera_blind_reason="Aroma cue",
    )
    vision = vision_agent.analyze_moment(moment, "fam_1", [b"f0", b"f1"])
    qty = resolve_calibrated_quantity(vision, moment.spoken_text)
    vm = VerifiedMoment(
        moment=moment,
        vision=vision,
        gate=MomentGateResult(
            moment_id="m_smell",
            status="NEEDS_HUMAN",
            reasons=["camera_blind_cue"],
            ask_dadi_cue=True,
            question_for_human=vision.question_for_human,
        ),
        calibrated_quantity=qty,
        human_confirmation=None,
    )
    with pytest.raises(GroundingValidationError):
        writer.write_recipe(
            "rec_1", "Gajar Ka Halwa", "user_1", [vm], require_human_confirmation=True
        )


def test_recipe_writer_and_polly_after_human_confirmation():
    cfg = _test_config()
    vision_agent = VisionAnalyzerAgent(config=cfg)
    writer = RecipeWriterAgent(config=cfg)

    m1 = DetectedMoment(
        moment_id="m_ghee",
        recipe_id="rec_1",
        start_ms=10000,
        end_ms=14000,
        spoken_text="ab thoda sa ghee dalo",
        ingredient_guess="ghee",
        type="quantity",
        clip_key="recipes/rec_1/clips/m_ghee.mp4",
    )
    v1 = vision_agent.analyze_moment(
        m1, "fam_1", [b"f0", b"f1", b"f2", b"f3"], reference_object={"name": "steel tbsp"}
    )
    q1 = resolve_calibrated_quantity(v1, m1.spoken_text, ReferenceObject(name="steel tbsp", volume_ml=15))
    vm1 = VerifiedMoment(
        moment=m1,
        vision=v1,
        gate=MomentGateResult(moment_id="m_ghee", status="VERIFIED"),
        calibrated_quantity=q1,
    )

    m2 = DetectedMoment(
        moment_id="m_smell",
        recipe_id="rec_1",
        start_ms=42000,
        end_ms=47000,
        spoken_text="jab tak khushboo aaye tab tak bhuno",
        ingredient_guess="gajar and ghee",
        type="visual_cue",
        is_camera_blind=True,
        camera_blind_reason="Aroma cue",
        clip_key="recipes/rec_1/clips/m_smell.mp4",
    )
    v2 = vision_agent.analyze_moment(m2, "fam_1", [b"f0", b"f1", b"f2", b"f3"])
    hc2 = HumanConfirmation(
        moment_id="m_smell",
        confirmed_min=0,
        confirmed_max=0,
        unit="g",
        ask_dadi_note="Dadi says wait until sweet roasted carrot smell fills the kitchen (~8 mins)",
        confirmed_by="user_1",
    )
    q2 = resolve_calibrated_quantity(v2, m2.spoken_text, human_confirmation=hc2)
    vm2 = VerifiedMoment(
        moment=m2,
        vision=v2,
        gate=MomentGateResult(
            moment_id="m_smell",
            status="NEEDS_HUMAN",
            reasons=["camera_blind_cue"],
            ask_dadi_cue=True,
        ),
        calibrated_quantity=q2,
        human_confirmation=hc2,
    )

    recipe = writer.write_recipe("rec_1", "Gajar Ka Halwa", "user_1", [vm1, vm2])
    assert recipe.human_confirmed_count == 1
    assert len(recipe.steps) == 2
    assert "Ask Dadi" in (recipe.steps[1].ask_dadi_cue or "")
    assert recipe.steps[1].trust_badge == "Verified by Family"

    polly_hi = synthesize_recipe_audio(recipe, lang="hi", config=cfg)
    assert polly_hi["mode"] == "browser_tts"
    assert polly_hi["lang"] == "hi"
    assert "Dadi" in polly_hi["script"]

    bad_payload = recipe.model_dump()
    bad_payload["steps"][0]["instruction"] += " Great cure for diabetes!"
    check = validate_recipe_grounding_logic(bad_payload, [vm1.model_dump(), vm2.model_dump()])
    assert not check["valid"]
    assert any("medical/health claim" in e for e in check["errors"])


def test_pan_check_evaluates_cook_along_image():
    agent = VisionAnalyzerAgent(config=_test_config())
    res = agent.check_pan(
        recipe_id="demo_gajar",
        step_id="step_04",
        target_visual_cue="Ghee alag ho jaye — glistening ghee edges around deep red halwa",
        image_bytes=b"\xff\xd8\xff\xe0" + b"0" * 64,
    )
    assert res.status == "keep_cooking"
    assert res.matched_cue.startswith("Ghee alag")
