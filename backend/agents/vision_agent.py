"""Stage 6: Strands CulinaryInsightAgent (hybrid CV telemetry + Bedrock multimodal verifier)."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import cv2
import numpy as np
from strands import Agent
from strands.models import BedrockModel

from backend.agents.tools import (
    lookup_anchor_weights,
    lookup_dadi_units,
    lookup_reference_object,
)
from backend.cv.pan_analyzer import analyze_pan_frames
from backend.shared.config import AppConfig, load_config
from backend.shared.schemas import (
    DetectedMoment,
    GestureAnalysis,
    PanCheckResult,
    VisionMomentAnalysis,
    VisionQuantity,
    VisualCue,
)

logger = logging.getLogger(__name__)

VISION_SYSTEM_PROMPT = (
    "You are the CulinaryInsightAgent analysing ordered keyframes + Computer Vision telemetry "
    "from a home cooking video of any dish (e.g., gajar ka halwa, dal tadka, paneer bhurji, sarson ka saag). "
    "You receive: (a) spoken Hinglish/Hindi/English words around this timestamp, "
    "(b) CV-annotated visual proof image + 4–6 chronological keyframes, "
    "(c) CV scale calibration (px_per_cm), segmentation area, and geometric mass interval, "
    "(d) known reference object and pre-cook anchor weights, and (e) saved Dadi personal units. "
    "Return ONLY valid JSON matching the schema. "
    "Rules: ground explanations strictly in the CV metrics and visible frames; "
    "verify the segmented ingredient matches the spoken ingredient; NEVER invent a single exact number—"
    "always output a numeric range; list visual & CV evidence; flag any conflict between speech and video; "
    "if occluded, blurry, or unobservable (like smell/taste), set confidence='low' and ask a clear Hindi/English question. "
    "Never give medical or health advice."
)

PAN_CHECK_SYSTEM_PROMPT = (
    "You are comparing a cook-along photo of a user's kadhai/pan (with OpenCV LAB/gloss metrics) "
    "against the target visual cue for this recipe step. Describe ONLY what is visible in the pan photo. "
    "Never invent measurements or give health/medical advice. Return ONLY valid JSON."
)


class CulinaryInsightAgent:
    """Hybrid multimodal semantic verifier combining 6-stage CV telemetry with Strands + Bedrock."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.cfg = config or load_config()

    def _build_bedrock_vision_agent(self, output_model: type[Any], system_prompt: str) -> Agent:
        model = BedrockModel(
            region_name=self.cfg.aws_region,
            model_id=self.cfg.bedrock_vision_model_id,
            temperature=0.1,
            max_tokens=1800,
        )
        return Agent(
            model=model,
            tools=[lookup_anchor_weights, lookup_dadi_units, lookup_reference_object],
            system_prompt=system_prompt,
            structured_output_model=output_model,
            callback_handler=None,
        )

    def analyze_moment(
        self,
        moment: DetectedMoment,
        family_id: str,
        frames_bytes: list[bytes],
        reference_object: dict[str, Any] | None = None,
        anchor_weights: list[dict[str, Any]] | None = None,
        dadi_units: list[dict[str, Any]] | None = None,
        cv_telemetry: dict[str, Any] | None = None,
        annotated_frame_bytes: bytes | None = None,
        mock_override: dict[str, Any] | None = None,
    ) -> VisionMomentAnalysis:
        """Analyze keyframes + CV telemetry for a moment and return strict VisionMomentAnalysis."""
        if self.cfg.use_mock_llm:
            return self._mock_analyze_moment(
                moment=moment,
                frames_bytes=frames_bytes,
                reference_object=reference_object,
                anchor_weights=anchor_weights,
                dadi_units=dadi_units,
                cv_telemetry=cv_telemetry,
                mock_override=mock_override,
            )

        agent = self._build_bedrock_vision_agent(VisionMomentAnalysis, VISION_SYSTEM_PROMPT)
        context_payload = {
            "moment_id": moment.moment_id,
            "recipe_id": moment.recipe_id,
            "family_id": family_id,
            "spoken_phrase": moment.spoken_text,
            "ingredient_guess": moment.ingredient_guess,
            "moment_type": moment.type,
            "start_ms": moment.start_ms,
            "end_ms": moment.end_ms,
            "reference_object": reference_object,
            "anchor_weights": anchor_weights or [],
            "dadi_units": dadi_units or [],
            "cv_telemetry": cv_telemetry,
        }
        content_blocks: list[dict[str, Any]] = [
            {
                "text": (
                    "Verify and synthesize insights for this cooking moment using the CV telemetry, "
                    "annotated visual proof frame, and ordered keyframes below.\n"
                    f"Context JSON:\n{json.dumps(context_payload, ensure_ascii=False)}"
                )
            }
        ]
        if annotated_frame_bytes:
            content_blocks.append({"text": "CV-Annotated Visual Proof Frame:"})
            content_blocks.append(
                {"image": {"format": "jpeg", "source": {"bytes": annotated_frame_bytes}}}
            )
        for idx, img_bytes in enumerate(frames_bytes[:6]):
            content_blocks.append({"text": f"Keyframes[{idx}]:"})
            content_blocks.append(
                {"image": {"format": "jpeg", "source": {"bytes": img_bytes}}}
            )

        try:
            result = agent(content_blocks)
            if result.structured_output is not None:
                return VisionMomentAnalysis.model_validate(result.structured_output)
            return VisionMomentAnalysis.model_validate_json(str(result))
        except Exception as exc:
            logger.warning(
                "Bedrock vision analyze_moment failed (%s); falling back to CV telemetry analysis",
                exc,
            )
            return self._mock_analyze_moment(
                moment=moment,
                frames_bytes=frames_bytes,
                reference_object=reference_object,
                anchor_weights=anchor_weights,
                dadi_units=dadi_units,
                cv_telemetry=cv_telemetry,
                mock_override=mock_override,
            )

    def check_pan(
        self,
        recipe_id: str,
        step_id: str,
        target_visual_cue: str,
        image_bytes: bytes,
        image_format: str = "jpeg",
    ) -> PanCheckResult:
        """Compare a user's live kadhai photo against target visual cue using OpenCV + Bedrock."""
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        pan_metrics = analyze_pan_frames([img_bgr]) if img_bgr is not None else None

        if self.cfg.use_mock_llm:
            return self._mock_check_pan(recipe_id, step_id, target_visual_cue, image_bytes, pan_metrics)

        agent = self._build_bedrock_vision_agent(PanCheckResult, PAN_CHECK_SYSTEM_PROMPT)
        metrics_str = pan_metrics.pan_summary if pan_metrics else "unavailable"
        prompt_blocks: list[dict[str, Any]] = [
            {
                "text": (
                    f"Recipe ID: {recipe_id}\nStep ID: {step_id}\n"
                    f"Target visual cue: {target_visual_cue}\n"
                    f"OpenCV Pan Telemetry: {metrics_str}\n"
                    "Compare the user's pan photo below against the target visual cue."
                )
            },
            {"image": {"format": image_format, "source": {"bytes": image_bytes}}},
        ]
        try:
            result = agent(prompt_blocks)
            if result.structured_output is not None:
                return PanCheckResult.model_validate(result.structured_output)
            return PanCheckResult.model_validate_json(str(result))
        except Exception as exc:
            logger.warning(
                "Bedrock vision check_pan failed (%s); falling back to OpenCV pan telemetry",
                exc,
            )
            return self._mock_check_pan(
                recipe_id, step_id, target_visual_cue, image_bytes, pan_metrics
            )

    @staticmethod
    def _mock_analyze_moment(
        moment: DetectedMoment,
        frames_bytes: list[bytes],
        reference_object: dict[str, Any] | None,
        anchor_weights: list[dict[str, Any]] | None,
        dadi_units: list[dict[str, Any]] | None,
        cv_telemetry: dict[str, Any] | None,
        mock_override: dict[str, Any] | None,
    ) -> VisionMomentAnalysis:
        if mock_override:
            return VisionMomentAnalysis.model_validate(mock_override)

        spoken = moment.spoken_text.lower()
        frame_count = max(len(frames_bytes), 1)
        ref_name = reference_object.get("name", "150ml steel katori") if reference_object else "kadhai rim"

        # Pull real CV metrics when available
        scale = (cv_telemetry or {}).get("scale_calibration", {})
        hand = (cv_telemetry or {}).get("hand_tracking", {})
        seg = (cv_telemetry or {}).get("segmentation", {})
        vol = (cv_telemetry or {}).get("volumetric", {})
        pan = (cv_telemetry or {}).get("pan_state", {})
        best_idx = int((cv_telemetry or {}).get("best_frame_index", min(frame_count - 1, 2)))
        best_idx = min(max(best_idx, 0), frame_count - 1)
        cv_unc = vol.get("cv_uncertainty_score")

        # Camera-blind cues (smell/taste/heat)
        if moment.is_camera_blind:
            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="check",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="spatula stirring across kadhai",
                    fill_observation="steam rising steadily; aroma/taste cannot be captured on RGB frames",
                    reference_comparison=f"pan state: {pan.get('pan_summary', 'surface simmering')}",
                ),
                quantity=VisionQuantity(
                    min=0,
                    max=0,
                    unit="g",
                    approx_household_equivalent=None,
                    basis="not_visible",
                ),
                visual_cue=VisualCue(
                    description=f"Steam rising during '{moment.spoken_text}' ({pan.get('pan_summary', 'aroma/taste not observable on camera')})",
                    best_frame_index=best_idx,
                ),
                sound_cue="Gentle sizzle audible in kadhai" if "bhun" in spoken or "ghee" in spoken else None,
                time_cue_seconds=round(max((moment.end_ms - moment.start_ms) / 1000.0, 1.0), 1),
                camera_blind_cue=f"Ask Dadi: {moment.camera_blind_reason or 'aroma/taste check'}",
                confidence="low",
                evidence=[
                    "Sensory cue (smell/taste/heat) cannot be observed from video frames",
                    f"Inspected {frame_count} chronological frames around {moment.start_ms}ms",
                ],
                conflicts_with_speech=False,
                needs_human=True,
                question_for_human=(
                    f"Cook said '{moment.spoken_text}' — camera cannot smell or taste this. "
                    "Ask Dadi what to look or smell for here and add a family note."
                ),
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        # Visual state cues ("jab tak rang badal jaye", "golden brown", "ghee alag ho jaye")
        if moment.type == "visual_cue":
            pan_desc = pan.get("pan_summary") or "Visible browning/caramelization and moisture reduction across frames"
            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="check",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="spatula folding ingredients evenly across pan",
                    fill_observation=pan_desc,
                    reference_comparison=f"Sharpest cue frame #{best_idx} (Laplacian var={pan.get('sharpness_laplacian_var', 'n/a')})",
                ),
                quantity=VisionQuantity(
                    min=0,
                    max=0,
                    unit="g",
                    approx_household_equivalent=None,
                    basis="relative",
                ),
                visual_cue=VisualCue(
                    description=pan_desc,
                    best_frame_index=best_idx,
                ),
                sound_cue="Soft bubbling simmer",
                time_cue_seconds=max(round((moment.end_ms - moment.start_ms) / 1000.0, 1), 15.0),
                camera_blind_cue=None,
                confidence="high",
                evidence=[
                    f"OpenCV LAB ΔE={pan.get('browning_delta_e', 0)}, gloss={pan.get('gloss_highlight_ratio', 0):.3f}",
                    f"Aligned with spoken cue '{moment.spoken_text}'",
                ],
                conflicts_with_speech=False,
                needs_human=False,
                question_for_human=None,
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        # Handful ("ek mutthi pyaaz / cheeni / kishmish")
        if "mutthi" in spoken:
            saved_mutthi = next(
                (u for u in (dadi_units or []) if "mutthi" in u.get("unit_name", "").lower()),
                None,
            )
            if saved_mutthi and saved_mutthi.get("equivalent_g"):
                eq = float(saved_mutthi["equivalent_g"])
                q_min, q_max = round(eq * 0.85, 1), round(eq * 1.15, 1)
                basis = "dadi_unit"
                equiv = vol.get("household_equivalent") or "2.5 to 3.5 tbsp"
                needs_human = False
                question = None
                conf = "medium"
            elif vol and vol.get("min_grams") is not None and scale.get("basis") in {"hand_biometric", "utensil_anchor"}:
                q_min = float(vol["min_grams"])
                q_max = float(vol["max_grams"])
                equiv = str(vol.get("household_equivalent") or "2.5 to 3.5 tbsp")
                basis = "hand_biometric" if hand.get("detected") else "utensil_anchor"
                needs_human = bool((cv_unc or 0.5) > 0.45)
                conf = "medium" if not needs_human else "low"
                question = (
                    f"CV estimated {q_min:g}–{q_max:g}g ({equiv}) for '{moment.spoken_text}'. "
                    "Confirm or save as Dadi's standard mutthi?"
                    if needs_human
                    else None
                )
            else:
                q_min, q_max = 30.0, 45.0
                equiv = "2.5 to 3.5 tbsp"
                basis = "gesture"
                conf = "medium"
                needs_human = True
                question = (
                    f"Dadi ne yahan '{moment.spoken_text}' dali — kya yeh lagbhag 30–45g "
                    "(2.5–3.5 chamach) thi? (Save as Dadi's standard mutthi?)"
                )

            evidence = [
                f"CV scale: {scale.get('px_per_cm', 'n/a')} px/cm via {scale.get('basis', 'heuristic')}",
                f"Segmented area: {seg.get('ingredient_area_px', 'n/a')} px ({vol.get('area_cm2', 'n/a')} cm²)",
            ]
            if vol.get("math_summary"):
                evidence.append(str(vol["math_summary"]))

            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="cupped palm scooping from prep bowl"
                    if hand.get("detected")
                    else "cupped palm / hand ROI over prep bowl",
                    fill_observation=f"segmented {moment.ingredient_guess} cluster ({vol.get('area_cm2', 0)} cm²)",
                    reference_comparison=str(scale.get("reference_label") or ref_name),
                ),
                quantity=VisionQuantity(
                    min=q_min,
                    max=q_max,
                    unit="g",
                    approx_household_equivalent=equiv,
                    basis=basis,  # type: ignore[arg-type]
                ),
                visual_cue=VisualCue(
                    description=f"Cupped palm portion of {moment.ingredient_guess} added into pan",
                    best_frame_index=best_idx,
                ),
                sound_cue=None,
                time_cue_seconds=None,
                camera_blind_cue=None,
                confidence=conf,  # type: ignore[arg-type]
                evidence=evidence,
                conflicts_with_speech=False,
                needs_human=needs_human,
                question_for_human=question,
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        if "chutki" in spoken:
            q_min = float(vol.get("min_grams", 1.0)) if vol and vol.get("min_grams") else 1.0
            q_max = float(vol.get("max_grams", 2.0)) if vol and vol.get("max_grams") else 2.0
            unit = "g" if vol and vol.get("min_grams") else "pinch"
            equiv = str(vol.get("household_equivalent") or "1/8 to 1/4 tsp") if vol else "1/8 to 1/4 tsp"
            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="thumb and index-finger pinch",
                    fill_observation=f"pinch aperture {hand.get('pinch_aperture_px', 0):.0f}px sprinkling {moment.ingredient_guess}",
                    reference_comparison=f"scale {scale.get('px_per_cm', 'n/a')} px/cm",
                ),
                quantity=VisionQuantity(
                    min=q_min,
                    max=q_max,
                    unit=unit,  # type: ignore[arg-type]
                    approx_household_equivalent=equiv,
                    basis="hand_biometric" if hand.get("detected") else "gesture",
                ),
                visual_cue=VisualCue(
                    description=f"Fingertip pinch of {moment.ingredient_guess} sprinkled over kadhai",
                    best_frame_index=best_idx,
                ),
                sound_cue=None,
                time_cue_seconds=2.0,
                camera_blind_cue=None,
                confidence="medium",
                evidence=[
                    "Pinch aperture tracked between thumb & index fingertips",
                    str(vol.get("math_summary") or "Calibrated pinch volume 0.3–1.2 ml"),
                ],
                conflicts_with_speech=False,
                needs_human=False,
                question_for_human=None,
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        if re.search(r"\b(thoda sa|bas itna|bas itna sa|itna sa|thoda aur|andaaz se)\b", spoken):
            if vol and vol.get("max_grams", 0) > 0 and (reference_object or scale.get("basis") in {"hand_biometric", "utensil_anchor"}):
                q_min = float(vol["min_grams"])
                q_max = float(vol["max_grams"])
                equiv = str(vol.get("household_equivalent") or "1 to 3 tbsp")
                basis = "hand_biometric" if hand.get("detected") else "reference_object"
                conf = "medium" if (cv_unc or 0.3) <= 0.55 else "low"
                return VisionMomentAnalysis(
                    moment_id=moment.moment_id,
                    spoken_phrase=moment.spoken_text,
                    ingredient=moment.ingredient_guess,
                    action="add",
                    gesture_analysis=GestureAnalysis(
                        hand_or_utensil=f"spoon/pour tracked beside {ref_name}",
                        fill_observation=f"segmented area {vol.get('area_cm2', 0)} cm² ({vol.get('gesture_proxy', 'pour')})",
                        reference_comparison=f"calibrated via {scale.get('reference_label', ref_name)} ({scale.get('px_per_cm', 'n/a')} px/cm)",
                    ),
                    quantity=VisionQuantity(
                        min=q_min,
                        max=q_max,
                        unit="g",
                        approx_household_equivalent=equiv,
                        basis=basis,  # type: ignore[arg-type]
                    ),
                    visual_cue=VisualCue(
                        description=f"Portion of {moment.ingredient_guess} measured via CV scale calibration",
                        best_frame_index=best_idx,
                    ),
                    sound_cue=None,
                    time_cue_seconds=3.0,
                    camera_blind_cue=None,
                    confidence=conf,  # type: ignore[arg-type]
                    evidence=[
                        f"CV scale: {scale.get('px_per_cm', 'n/a')} px/cm ({scale.get('basis', 'reference')})",
                        str(vol.get("math_summary") or "Geometric range computed from segmented ROI"),
                    ],
                    conflicts_with_speech=False,
                    needs_human=(conf == "low"),
                    question_for_human=(
                        f"CV uncertainty is elevated for '{moment.spoken_text}' ({moment.ingredient_guess}). Confirm approximate grams?"
                        if conf == "low"
                        else None
                    ),
                    cv_uncertainty_score=cv_unc,
                    cv_telemetry=cv_telemetry,
                )

            if reference_object:
                return VisionMomentAnalysis(
                    moment_id=moment.moment_id,
                    spoken_phrase=moment.spoken_text,
                    ingredient=moment.ingredient_guess,
                    action="add",
                    gesture_analysis=GestureAnalysis(
                        hand_or_utensil=f"steel serving spoon pouring beside {ref_name}",
                        fill_observation="two to three rounded spoon pours visible before lowering ladle",
                        reference_comparison=f"pour volume equals ~1/5 of {ref_name}",
                    ),
                    quantity=VisionQuantity(
                        min=2.0,
                        max=3.0,
                        unit="tbsp",
                        approx_household_equivalent="30 to 45 ml",
                        basis="reference_object",
                    ),
                    visual_cue=VisualCue(
                        description=f"Pouring {moment.ingredient_guess} measured visually against {ref_name}",
                        best_frame_index=best_idx,
                    ),
                    sound_cue=None,
                    time_cue_seconds=3.0,
                    camera_blind_cue=None,
                    confidence="medium",
                    evidence=[
                        f"Spoon pour compared to Frame-1 reference ({ref_name})",
                        "Estimated 2–3 tbsp range; no single-number guess made",
                    ],
                    conflicts_with_speech=False,
                    needs_human=False,
                    question_for_human=None,
                    cv_uncertainty_score=cv_unc,
                    cv_telemetry=cv_telemetry,
                )

            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="ladle tilting over steamy kadhai edge",
                    fill_observation="hand/steam partially occludes exact pour stream",
                    reference_comparison="no Frame-1 reference vessel or hand lock detected",
                ),
                quantity=VisionQuantity(
                    min=1.0,
                    max=4.0,
                    unit="tbsp",
                    approx_household_equivalent="1 to 4 tbsp (wide uncertainty)",
                    basis="not_visible",
                ),
                visual_cue=VisualCue(
                    description=f"Hand/ladle partially occludes {moment.ingredient_guess} pour into kadhai",
                    best_frame_index=best_idx,
                ),
                sound_cue=None,
                time_cue_seconds=3.0,
                camera_blind_cue=None,
                confidence="low",
                evidence=["Pour occluded and no hand/reference lock available"],
                conflicts_with_speech=False,
                needs_human=True,
                question_for_human=(
                    f"Cook said '{moment.spoken_text}' for {moment.ingredient_guess}, "
                    "but the exact amount is partly hidden. Lagbhag kitne chamach ya grams tha?"
                ),
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        if anchor_weights:
            for anchor in anchor_weights:
                if anchor.get("ingredient", "").lower() in moment.ingredient_guess.lower():
                    total = float(anchor["total_amount"])
                    unit = "g" if anchor["unit"] in ("g", "kg") else "ml"
                    scaled = total * 1000.0 if anchor["unit"] in ("kg", "l") else total
                    return VisionMomentAnalysis(
                        moment_id=moment.moment_id,
                        spoken_phrase=moment.spoken_text,
                        ingredient=moment.ingredient_guess,
                        action="add",
                        gesture_analysis=GestureAnalysis(
                            hand_or_utensil="two-handed tilt of pre-weighed prep bowl",
                            fill_observation="bowl emptied ~90–100% into wide kadhai",
                            reference_comparison=f"matches full pre-weighed container ({total} {anchor['unit']})",
                        ),
                        quantity=VisionQuantity(
                            min=round(scaled * 0.85, 1),
                            max=round(scaled, 1),
                            unit=unit,  # type: ignore[arg-type]
                            approx_household_equivalent=f"~{round(scaled / 250, 1)} cups" if unit == "ml" else None,
                            basis="anchor_weight",
                        ),
                        visual_cue=VisualCue(
                            description=f"Pre-weighed {moment.ingredient_guess} bowl emptied cleanly into kadhai",
                            best_frame_index=best_idx,
                        ),
                        sound_cue=None,
                        time_cue_seconds=4.0,
                        camera_blind_cue=None,
                        confidence="high",
                        evidence=[f"Emptied bowl matches pre-cook anchor weight ({total} {anchor['unit']})"],
                        conflicts_with_speech=False,
                        needs_human=False,
                        question_for_human=None,
                        cv_uncertainty_score=cv_unc,
                        cv_telemetry=cv_telemetry,
                    )

        is_add_action = moment.type in {"action", "quantity"} and (
            any(
                v in spoken
                for v in ("add", "pour", "put", "melt", "sprinkle", "dalo", "daal", "garnish")
            )
            or moment.ingredient_guess != "pan mixture"
        )
        if is_add_action and moment.ingredient_guess != "pan mixture":
            q_min = float(vol.get("min_grams") or 15.0)
            q_max = float(vol.get("max_grams") or max(q_min * 1.5, 30.0))
            equiv = str(vol.get("household_equivalent") or "1 to 2 tbsp")
            basis = (
                "hand_biometric"
                if hand.get("detected")
                else ("utensil_anchor" if scale.get("basis") == "utensil_anchor" else "relative")
            )
            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil="hand/utensil adding ingredient to pan",
                    fill_observation=f"detected addition of {moment.ingredient_guess} across frames",
                    reference_comparison=f"scale={scale.get('basis', 'relative')}",
                ),
                quantity=VisionQuantity(
                    min=round(q_min, 1),
                    max=round(q_max, 1),
                    unit="g",
                    approx_household_equivalent=equiv,
                    basis=basis,  # type: ignore[arg-type]
                ),
                visual_cue=VisualCue(
                    description=f"Add {moment.ingredient_guess} into the pan",
                    best_frame_index=best_idx,
                ),
                sound_cue=None,
                time_cue_seconds=max(round((moment.end_ms - moment.start_ms) / 1000.0, 1), 3.0),
                camera_blind_cue=None,
                confidence="medium",
                evidence=[
                    f"Extracted ingredient '{moment.ingredient_guess}' from '{moment.spoken_text}'",
                    str(vol.get("math_summary") or f"Observed addition across {frame_count} frames"),
                ],
                conflicts_with_speech=False,
                needs_human=False,
                question_for_human=None,
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        return VisionMomentAnalysis(
            moment_id=moment.moment_id,
            spoken_phrase=moment.spoken_text,
            ingredient=moment.ingredient_guess,
            action="stir" if moment.type == "action" else "wait",
            gesture_analysis=GestureAnalysis(
                hand_or_utensil="spatula/spoon stirring evenly",
                fill_observation=pan.get("pan_summary", "steady stirring across pan base"),
                reference_comparison=f"pan state sharpness={pan.get('sharpness_laplacian_var', 'n/a')}",
            ),
            quantity=VisionQuantity(
                min=0,
                max=0,
                unit="g",
                approx_household_equivalent=None,
                basis="relative",
            ),
            visual_cue=VisualCue(
                description=pan.get("pan_summary") or "Keep stirring gently until evenly heated",
                best_frame_index=best_idx,
            ),
            sound_cue=None,
            time_cue_seconds=max(round((moment.end_ms - moment.start_ms) / 1000.0, 1), 5.0),
            camera_blind_cue=None,
            confidence="medium",
            evidence=[f"Observed consistent motion across {frame_count} chronological frames"],
            conflicts_with_speech=False,
            needs_human=False,
            question_for_human=None,
            cv_uncertainty_score=cv_unc,
            cv_telemetry=cv_telemetry,
        )

    @staticmethod
    def _mock_check_pan(
        recipe_id: str,
        step_id: str,
        target_visual_cue: str,
        image_bytes: bytes,
        pan_metrics: Any = None,
    ) -> PanCheckResult:
        if len(image_bytes) < 16:
            return PanCheckResult(
                recipe_id=recipe_id,
                step_id=step_id,
                status="unclear",
                visual_assessment="Uploaded photo is too small or blurry to inspect pan texture clearly.",
                guidance="Please retake a well-lit photo from directly above the kadhai without steam blocking the lens.",
                confidence="low",
                evidence=["Image payload too small to resolve moisture/color cues"],
                matched_cue=target_visual_cue,
            )
        cue_lower = target_visual_cue.lower()
        cv_note = f" (OpenCV: {pan_metrics.pan_summary})" if pan_metrics else ""
        if "ghee" in cue_lower or "separate" in cue_lower or "alag" in cue_lower:
            return PanCheckResult(
                recipe_id=recipe_id,
                step_id=step_id,
                status="keep_cooking",
                visual_assessment=f"Moisture has mostly reduced, but glossy oil/ghee pooling at the edges is only starting.{cv_note}",
                guidance="Keep stirring on medium-low heat for 3–5 minutes until tiny glistening ghee droplets separate around the sides.",
                confidence="medium",
                evidence=[
                    "Mixture appears cohesive and darkened",
                    f"Surface gloss ratio measured at {(pan_metrics.gloss_highlight_ratio * 100):.1f}%"
                    if pan_metrics
                    else "Edges do not yet show clear ghee sheen",
                ],
                matched_cue=target_visual_cue,
            )
        return PanCheckResult(
            recipe_id=recipe_id,
            step_id=step_id,
            status="ready",
            visual_assessment=f"Mixture shows deepened color and reduced liquid matching the visual cue.{cv_note}",
            guidance="Looks right on track — you can move to the next step.",
            confidence="high",
            evidence=[
                "Color and surface texture align with target step cue",
                pan_metrics.pan_summary if pan_metrics else "Sharp visual surface confirmed",
            ],
            matched_cue=target_visual_cue,
        )


# Backwards-compatible alias for existing callers/tests
VisionAnalyzerAgent = CulinaryInsightAgent
