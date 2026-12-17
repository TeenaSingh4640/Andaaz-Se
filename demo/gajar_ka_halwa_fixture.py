"""Pre-baked 'Winter Recipes from Dadi' Public Demo Mode fixture for Gajar Ka Halwa."""

from __future__ import annotations

from typing import Any

from backend.agents.recipe_agent import RecipeWriterAgent
from backend.lambdas.moment_detector import build_extraction_summary, detect_moments_from_transcript
from backend.shared.calibration import resolve_calibrated_quantity
from backend.shared.config import AppConfig
from backend.shared.schemas import (
    AnchorWeight,
    DadiUnit,
    DetectedMoment,
    GestureAnalysis,
    HumanConfirmation,
    MomentGateResult,
    ReferenceObject,
    VerifiedMoment,
    VisionMomentAnalysis,
    VisionQuantity,
    VisualCue,
)

DEMO_RECIPE_ID = "demo-gajar-ka-halwa"
DEMO_OWNER_ID = "dadi-demo-family"


def build_demo_transcribe_json() -> dict[str, Any]:
    """Realistic Hinglish word-level transcript JSON matching Amazon Transcribe output."""
    words_spec = [
        ("Dekho", 0.4, 0.8),
        ("kadhai", 0.8, 1.2),
        ("garam", 1.2, 1.6),
        ("hai", 1.6, 1.9),
        ("ab", 2.0, 2.2),
        ("thoda", 2.2, 2.5),
        ("sa", 2.5, 2.7),
        ("ghee", 2.7, 3.1),
        ("dalo", 3.1, 3.5),
        ("aur", 6.0, 6.3),
        ("kaddukas", 6.3, 6.9),
        ("gajar", 6.9, 7.4),
        ("dalo", 7.4, 7.9),
        ("jab", 11.0, 11.3),
        ("tak", 11.3, 11.6),
        ("rang", 11.6, 12.0),
        ("badal", 12.0, 12.4),
        ("jaye", 12.4, 12.8),
        ("aur", 12.8, 13.0),
        ("khushboo", 13.0, 13.6),
        ("aaye", 13.6, 14.1),
        ("tab", 14.1, 14.4),
        ("tak", 14.4, 14.7),
        ("bhuno", 14.7, 15.2),
        ("ab", 19.0, 19.3),
        ("doodh", 19.3, 19.8),
        ("dalo", 19.8, 20.2),
        ("dheemi", 24.0, 24.5),
        ("aanch", 24.5, 25.0),
        ("par", 25.0, 25.3),
        ("pakao", 25.3, 25.9),
        ("ek", 30.0, 30.3),
        ("mutthi", 30.3, 30.7),
        ("cheeni", 30.7, 31.2),
        ("daal", 31.2, 31.5),
        ("do", 31.5, 31.8),
        ("aur", 35.0, 35.3),
        ("ek", 35.3, 35.6),
        ("mutthi", 35.6, 36.1),
        ("kishmish", 36.1, 36.7),
        ("badam", 36.7, 37.2),
        ("pista", 37.2, 37.7),
        ("milao", 37.7, 38.2),
        ("chutki", 41.0, 41.4),
        ("bhar", 41.4, 41.8),
        ("elaichi", 41.8, 42.4),
        ("dalo", 42.4, 42.9),
        ("jab", 45.0, 45.3),
        ("tak", 45.3, 45.6),
        ("ghee", 45.6, 46.0),
        ("alag", 46.0, 46.4),
        ("ho", 46.4, 46.6),
        ("jaye", 46.6, 47.0),
    ]
    items = [
        {
            "type": "pronunciation",
            "start_time": f"{s:.2f}",
            "end_time": f"{e:.2f}",
            "alternatives": [{"confidence": "0.96", "content": w}],
        }
        for w, s, e in words_spec
    ]
    return {
        "jobName": "demo-gajar-ka-halwa",
        "results": {
            "transcripts": [{"transcript": " ".join(w for w, _, _ in words_spec)}],
            "items": items,
        },
    }


def build_demo_bundle() -> dict[str, Any]:
    """Build complete Public Demo Mode payload: extraction summary, deep moments, HITL flow, recipe."""
    ref_obj = ReferenceObject(
        name="Medium Steel Katori",
        volume_ml=150,
        frame_index=0,
        notes="Visible beside the stove in Frame 1",
    )
    anchors = [
        AnchorWeight(ingredient="gajar (carrots)", total_amount=1.0, unit="kg"),
        AnchorWeight(ingredient="milk (doodh)", total_amount=750.0, unit="ml"),
        AnchorWeight(ingredient="sugar (cheeni)", total_amount=150.0, unit="g"),
        AnchorWeight(ingredient="khoya (mawa)", total_amount=200.0, unit="g"),
    ]
    dadi_mutthi = DadiUnit(
        family_id=DEMO_OWNER_ID,
        unit_name="dadi_mutthi",
        label_hi="Ek mutthi (Dadi's cupped palm)",
        equivalent_g=38.0,
        calibrated_by="Meera (Granddaughter)",
    )

    transcribe_json = build_demo_transcribe_json()
    raw_detected = detect_moments_from_transcript(DEMO_RECIPE_ID, transcribe_json)
    summary = build_extraction_summary(
        DEMO_RECIPE_ID,
        transcribe_json,
        raw_detected,
        video_metadata={"duration_ms": 48000, "fps": 24.0, "resolution": "640x360"},
    )

    def _frames(mid: str) -> list[str]:
        return [f"demo/media/{mid}/frame_{i:02d}.jpg" for i in range(4)]

    def _cv_meta(
        area_px: float,
        area_cm2: float,
        px_per_cm: float,
        basis: str,
        min_g: float,
        max_g: float,
        equiv: str,
        proxy: str,
        math_str: str,
        unc: float,
        pan_summary: str = "LAB uniform surface; crisp edges",
    ) -> dict[str, Any]:
        return {
            "peak_frame_indices": [1, 2, 3],
            "best_frame_index": 2,
            "scale_calibration": {
                "px_per_cm": px_per_cm,
                "basis": basis,
                "reference_label": "Adult Palm Width (MCP #5–#17)" if basis == "hand_biometric" else "Medium Steel Katori (9.5cm)",
                "reference_cm": 8.0 if basis == "hand_biometric" else 9.5,
                "reference_px": round(px_per_cm * (8.0 if basis == "hand_biometric" else 9.5), 1),
                "scale_uncertainty": 0.08 if basis == "hand_biometric" else 0.14,
            },
            "hand_tracking": {
                "detected": basis == "hand_biometric",
                "confidence": 0.89 if basis == "hand_biometric" else 0.0,
                "palm_width_px": round(px_per_cm * 8.0, 1) if basis == "hand_biometric" else 0.0,
                "pinch_aperture_px": 24.0,
                "finger_curl_ratio": 0.72,
            },
            "segmentation": {
                "frame_index": 2,
                "ingredient_area_px": area_px,
                "skin_occlusion_ratio": 0.24,
                "blur_laplacian_var": 185.0,
                "roi_bbox": [125, 55, 355, 215],
            },
            "volumetric": {
                "gesture_proxy": proxy,
                "area_cm2": area_cm2,
                "equivalent_radius_cm": 2.45,
                "volume_min_cm3": round(min_g / 0.85, 1) if min_g else 0.0,
                "volume_max_cm3": round(max_g / 0.80, 1) if max_g else 0.0,
                "min_grams": min_g,
                "max_grams": max_g,
                "household_equivalent": equiv,
                "cv_uncertainty_score": unc,
                "math_summary": math_str,
            },
            "pan_state": {
                "best_frame_index": 2,
                "sharpness_laplacian_var": 195.0,
                "edge_density": 0.084,
                "gloss_highlight_ratio": 0.062,
                "browning_delta_e": 14.2,
                "pan_summary": pan_summary,
            },
        }

    specs: list[tuple[DetectedMoment, VisionMomentAnalysis, HumanConfirmation | None]] = [
        (
            DetectedMoment(
                moment_id="m_001",
                recipe_id=DEMO_RECIPE_ID,
                start_ms=2000,
                end_ms=4200,
                spoken_text="ab thoda sa ghee dalo",
                matched_phrase="thoda sa",
                ingredient_guess="ghee",
                type="quantity",
                keyframe_keys=_frames("m_001"),
                annotated_frame_key="demo/media/m_001/annotated_proof.jpg",
                clip_key="demo/media/m_001/clip.mp4",
            ),
            VisionMomentAnalysis(
                moment_id="m_001",
                spoken_phrase="ab thoda sa ghee dalo",
                ingredient="ghee",
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="deep steel serving spoon (chamcha) pouring melted desi ghee",
                    fill_observation="three rounded spoon pours coating kadhai bottom",
                    reference_comparison="roughly 1/3 of the visible 150ml steel katori",
                ),
                quantity=VisionQuantity(
                    min=35,
                    max=48,
                    unit="g",
                    approx_household_equivalent="2.5 to 3.5 tbsp",
                    basis="utensil_anchor",
                ),
                visual_cue=VisualCue(
                    description="Three generous steel-spoon pours of melted golden desi ghee coating the wide kadhai bottom",
                    best_frame_index=2,
                ),
                time_cue_seconds=4.0,
                confidence="high",
                evidence=[
                    "Utensil scale 18.5 px/cm locked to 9.5cm steel katori rim",
                    "Pour flow Δt=2.2s × [4.0,7.5] ml/s → 35–48 g melted ghee",
                ],
                cv_uncertainty_score=0.14,
                cv_telemetry=_cv_meta(
                    3820.0, 11.2, 18.5, "utensil_anchor", 35.0, 48.0,
                    "2.5 to 3.5 tbsp", "liquid_pour",
                    "Pour flow Δt=2.2s × [4.0,7.5] ml/s × ρ_ghee(0.91) → [35,48] g", 0.14,
                ),
            ),
            None,
        ),
        (
            DetectedMoment(
                moment_id="m_002",
                recipe_id=DEMO_RECIPE_ID,
                start_ms=6000,
                end_ms=8500,
                spoken_text="aur kaddukas gajar dalo",
                matched_phrase="dalo",
                ingredient_guess="gajar (carrots)",
                type="action",
                keyframe_keys=_frames("m_002"),
                annotated_frame_key="demo/media/m_002/annotated_proof.jpg",
                clip_key="demo/media/m_002/clip.mp4",
            ),
            VisionMomentAnalysis(
                moment_id="m_002",
                spoken_phrase="aur kaddukas gajar dalo",
                ingredient="gajar (carrots)",
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="two-handed tilt of wide steel parat filled with grated red carrots",
                    fill_observation="entire parat emptied cleanly into warm ghee",
                    reference_comparison="matches pre-weighed 1 kg winter carrot anchor bowl",
                ),
                quantity=VisionQuantity(
                    min=900,
                    max=1000,
                    unit="g",
                    approx_household_equivalent="6 to 7 loosely packed cups",
                    basis="anchor_weight",
                ),
                visual_cue=VisualCue(
                    description="Entire pre-weighed steel parat of grated red winter carrots emptied into hot ghee",
                    best_frame_index=2,
                ),
                sound_cue="Brisk sizzle when grated carrots hit warm ghee",
                time_cue_seconds=6.0,
                confidence="high",
                evidence=["Whole bowl emptied; matches 1 kg pre-cook carrot anchor weight"],
                cv_uncertainty_score=0.12,
                cv_telemetry=_cv_meta(
                    12400.0, 36.2, 18.5, "utensil_anchor", 900.0, 1000.0,
                    "6 to 7 cups", "spoon_mound",
                    "Bounded by pre-cook anchor weight (1.0 kg grated carrots)", 0.12,
                ),
            ),
            None,
        ),
        (
            DetectedMoment(
                moment_id="m_003",
                recipe_id=DEMO_RECIPE_ID,
                start_ms=11000,
                end_ms=15500,
                spoken_text="jab tak rang badal jaye aur khushboo aaye tab tak bhuno",
                matched_phrase="jab tak",
                ingredient_guess="gajar and ghee",
                type="visual_cue",
                is_camera_blind=True,
                camera_blind_reason="Aroma ('khushboo aaye') is camera-blind — cannot be sensed from video",
                keyframe_keys=_frames("m_003"),
                annotated_frame_key="demo/media/m_003/annotated_proof.jpg",
                clip_key="demo/media/m_003/clip.mp4",
            ),
            VisionMomentAnalysis(
                moment_id="m_003",
                spoken_phrase="jab tak rang badal jaye aur khushboo aaye tab tak bhuno",
                ingredient="gajar and ghee",
                action="check",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="long steel spatula folding carrots continuously from pan sides",
                    fill_observation="carrot pile shrinks ~40% as moisture evaporates",
                    reference_comparison="height drops well below kadhai rivets",
                ),
                quantity=VisionQuantity(
                    min=0,
                    max=0,
                    unit="g",
                    approx_household_equivalent=None,
                    basis="relative",
                ),
                visual_cue=VisualCue(
                    description="Carrots shrink by ~40%, turning from bright orange-red to deep glossy crimson before milk goes in",
                    best_frame_index=3,
                ),
                time_cue_seconds=480.0,
                camera_blind_cue="Ask Dadi: aroma ('khushboo aaye') cannot be detected on video",
                confidence="low",
                evidence=[
                    "OpenCV LAB ΔE=14.2 darkening & volume reduction visible across frames",
                    "Spoken 'khushboo aaye' is an aroma cue invisible to camera",
                ],
                needs_human=True,
                question_for_human="Dadi said 'jab tak khushboo aaye'. Ask Dadi what smell/look tells her the carrots are ready before milk goes in.",
                cv_uncertainty_score=0.22,
                cv_telemetry=_cv_meta(
                    9800.0, 28.6, 18.5, "utensil_anchor", 0.0, 0.0,
                    "Visual pan-state cue", "pan_state",
                    "LAB caramelization ΔE=14.2, edge density=0.084", 0.22,
                    pan_summary="Noticeable LAB color transition (ΔE=14.2); moisture reduced",
                ),
            ),
            HumanConfirmation(
                moment_id="m_003",
                confirmed_min=0,
                confirmed_max=0,
                unit="g",
                ask_dadi_note="Dadi says: raw carrot smell disappears and sweet ghee-roasted aroma fills the room (~8–10 mins on medium heat).",
                confirmed_by=DEMO_OWNER_ID,
            ),
        ),
        (
            DetectedMoment(
                moment_id="m_004",
                recipe_id=DEMO_RECIPE_ID,
                start_ms=19000,
                end_ms=26000,
                spoken_text="ab doodh dalo dheemi aanch par pakao",
                matched_phrase="dheemi aanch",
                ingredient_guess="milk (doodh)",
                type="action",
                keyframe_keys=_frames("m_004"),
                annotated_frame_key="demo/media/m_004/annotated_proof.jpg",
                clip_key="demo/media/m_004/clip.mp4",
            ),
            VisionMomentAnalysis(
                moment_id="m_004",
                spoken_phrase="ab doodh dalo dheemi aanch par pakao",
                ingredient="milk (doodh)",
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="steady pour from pre-weighed steel milk jug",
                    fill_observation="milk poured until carrots are just submerged",
                    reference_comparison="entire 750ml jug emptied (5x the 150ml steel katori)",
                ),
                quantity=VisionQuantity(
                    min=700,
                    max=750,
                    unit="ml",
                    approx_household_equivalent="3 cups",
                    basis="anchor_weight",
                ),
                visual_cue=VisualCue(
                    description="Full-cream milk poured until carrots are just submerged; gentle simmer bubbles along kadhai rim",
                    best_frame_index=2,
                ),
                sound_cue="Soft gentle simmer",
                time_cue_seconds=1200.0,
                confidence="high",
                evidence=["Entire pre-weighed 750 ml milk jug poured in"],
                cv_uncertainty_score=0.12,
                cv_telemetry=_cv_meta(
                    11200.0, 32.7, 18.5, "utensil_anchor", 700.0, 750.0,
                    "3 cups", "liquid_pour",
                    "Pre-cook anchor bounded: 700–750 ml milk simmer", 0.12,
                ),
            ),
            None,
        ),
        (
            DetectedMoment(
                moment_id="m_005",
                recipe_id=DEMO_RECIPE_ID,
                start_ms=30000,
                end_ms=32000,
                spoken_text="ek mutthi cheeni daal do",
                matched_phrase="ek mutthi",
                ingredient_guess="sugar (cheeni)",
                type="quantity",
                keyframe_keys=_frames("m_005"),
                annotated_frame_key="demo/media/m_005/annotated_proof.jpg",
                clip_key="demo/media/m_005/clip.mp4",
            ),
            VisionMomentAnalysis(
                moment_id="m_005",
                spoken_phrase="ek mutthi cheeni daal do",
                ingredient="sugar (cheeni)",
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="cupped right palm scooping from steel bowl (MediaPipe MCP #5–#17 locked)",
                    fill_observation="palm ~75% full of white granulated sugar, dropped in one motion",
                    reference_comparison="21.4 px/cm palm biometric scale · A=19.8 cm²",
                ),
                quantity=VisionQuantity(
                    min=32,
                    max=44,
                    unit="g",
                    approx_household_equivalent="2.5 to 3.5 tbsp",
                    basis="hand_biometric",
                ),
                visual_cue=VisualCue(
                    description="Grated carrots have softened and reduced by ~40% with milk mostly absorbed",
                    best_frame_index=2,
                ),
                confidence="medium",
                evidence=[
                    "MediaPipe palm width (MCP #5–#17 = 171px → 21.4 px/cm) calibrated scale",
                    "Half-ellipsoid V=(2/3)πr²h × ρ_cheeni(0.80–0.88 g/cm³) → 32–44 g",
                ],
                needs_human=True,
                question_for_human="Dadi ne yahan 'ek mutthi cheeni' dali — CV measured 32–44g (2.5–3.5 tbsp). Confirm & save as Dadi's standard mutthi?",
                cv_uncertainty_score=0.18,
                cv_telemetry=_cv_meta(
                    9060.0, 19.8, 21.4, "hand_biometric", 32.0, 44.0,
                    "2.5 to 3.5 tbsp", "cupped_handful",
                    "Half-ellipsoid V=(2/3)πr²h: r=2.51cm, h=[1.7,2.4]cm × 0.84 g/cm³ → [32,44] g", 0.18,
                ),
            ),
            HumanConfirmation(
                moment_id="m_005",
                confirmed_min=32.0,
                confirmed_max=44.0,
                unit="g",
                ask_dadi_note="Confirmed ~38g (3 tbsp) and saved as Dadi's standard 'ek mutthi' for future recipes.",
                save_as_dadi_unit="dadi_mutthi",
                confirmed_by=DEMO_OWNER_ID,
            ),
        ),
        (
            DetectedMoment(
                moment_id="m_006",
                recipe_id=DEMO_RECIPE_ID,
                start_ms=41000,
                end_ms=47200,
                spoken_text="chutki bhar elaichi dalo jab tak ghee alag ho jaye",
                matched_phrase="jab tak",
                ingredient_guess="ghee & elaichi",
                type="visual_cue",
                keyframe_keys=_frames("m_006"),
                annotated_frame_key="demo/media/m_006/annotated_proof.jpg",
                clip_key="demo/media/m_006/clip.mp4",
            ),
            VisionMomentAnalysis(
                moment_id="m_006",
                spoken_phrase="chutki bhar elaichi dalo jab tak ghee alag ho jaye",
                ingredient="ghee & elaichi",
                action="check",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="thumb-and-index pinch sprinkling cardamom + final spatula fold",
                    fill_observation="1–2 fingertip pinches of cardamom + halwa pulls cleanly from pan edges",
                    reference_comparison="specular gloss ratio 6.2% at kadhai perimeter",
                ),
                quantity=VisionQuantity(
                    min=1.0,
                    max=2.0,
                    unit="pinch",
                    approx_household_equivalent="1/8 to 1/4 tsp",
                    basis="hand_biometric",
                ),
                visual_cue=VisualCue(
                    description="Ghee alag ho jaye — halwa pulls away cleanly from kadhai sides with tiny glistening ghee droplets at the edges",
                    best_frame_index=3,
                ),
                time_cue_seconds=240.0,
                confidence="high",
                evidence=[
                    "Specular gloss ratio 6.2% + clean pan release visible in final keyframe",
                    "Pinch aperture tracked between thumb & index fingertips",
                ],
                cv_uncertainty_score=0.14,
                cv_telemetry=_cv_meta(
                    620.0, 1.4, 21.4, "hand_biometric", 0.5, 1.2,
                    "1/8 to 1/4 tsp", "pinch",
                    "Pinch aperture d=1.1cm + specular gloss ratio 6.2% at edges", 0.14,
                    pan_summary="Visible surface sheen/oil gloss (6.2%); rich granular texture",
                ),
            ),
            None,
        ),
    ]

    verified_moments: list[VerifiedMoment] = []
    moment_cards: list[dict[str, Any]] = []
    sample_review_queue: list[dict[str, Any]] = []

    for moment, vision, hc in specs:
        qty = resolve_calibrated_quantity(
            vision=vision,
            spoken_text=moment.spoken_text,
            reference_object=ref_obj,
            anchor_weights=anchors,
            dadi_units=[dadi_mutthi],
            human_confirmation=hc,
        )
        gate = MomentGateResult(
            moment_id=moment.moment_id,
            status="NEEDS_HUMAN" if vision.needs_human else "VERIFIED",
            reasons=(
                ["camera_blind_cue"]
                if moment.is_camera_blind
                else (["gesture_unit_calibration"] if vision.needs_human else [])
            ),
            ask_dadi_cue=moment.is_camera_blind,
            question_for_human=vision.question_for_human,
        )
        vm = VerifiedMoment(
            moment=moment,
            vision=vision,
            gate=gate,
            calibrated_quantity=qty,
            human_confirmation=hc,
        )
        verified_moments.append(vm)
        card_dict = vm.model_dump()
        card_dict["cv_telemetry"] = vision.cv_telemetry
        card_dict["annotated_frame_key"] = moment.annotated_frame_key
        moment_cards.append(card_dict)
        if vision.needs_human:
            sample_review_queue.append(
                {
                    "moment": moment.model_dump(),
                    "vision": vision.model_dump(),
                    "gate": gate.model_dump(),
                    "pre_filled_confirmation": hc.model_dump() if hc else None,
                }
            )

    cfg = AppConfig(
        aws_region="ap-south-1",
        s3_bucket="demo-bucket",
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
    writer = RecipeWriterAgent(config=cfg)
    recipe = writer.write_recipe(
        recipe_id=DEMO_RECIPE_ID,
        title="Dadi's Red Carrot Gajar Ka Halwa",
        owner_id=DEMO_OWNER_ID,
        verified_moments=verified_moments,
        reference_object=ref_obj,
        anchor_weights=anchors,
        is_demo=True,
    )

    return {
        "recipe": recipe.model_dump(),
        "extraction_summary": summary.model_dump(),
        "moment_analyses": moment_cards,
        "dadi_units": [dadi_mutthi.model_dump()],
        "sample_hitl_review_flow": sample_review_queue,
        "transcript": transcribe_json["results"]["transcripts"][0]["transcript"],
    }
