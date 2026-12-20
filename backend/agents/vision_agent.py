"""Stage 6: Strands CulinaryInsightAgent (hybrid CV telemetry + Bedrock multimodal verifier)."""

from __future__ import annotations

import json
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
from backend.shared.hinglish_converter import convert_text_to_bilingual
from backend.shared.schemas import (
    DetectedMoment,
    GestureAnalysis,
    OpenEndedRecipeExtraction,
    PanCheckResult,
    VisionMomentAnalysis,
    VisionQuantity,
    VisualCue,
)

OPEN_ENDED_EXTRACTION_PROMPT = (
    "You are a Bilingual (Hinglish + English) Principal Multimodal Culinary Analyst inspecting full-timeline "
    "video frames and an ASR transcript from ANY cooking video worldwide (Kannada, Bengali, Hindi, Tamil, "
    "Telugu, Marathi, Gujarati, Punjabi, English, or any language/script). "
    "Detect source_language automatically. Infer the exact dish_name (and hinglish_title), cuisine, concise "
    "cooking_method, complete ingredients list, visible cookware/utensils, sequential cooking_stages, and "
    "EVERY event across the full timeline—including silent visual additions/stirring where nothing is spoken, "
    "explicit measurements, vague gestures/quantifiers, heat/flame changes, durations, visual state transitions, "
    "and camera-blind smell/taste cues. "
    "BILINGUAL REQUIREMENT: Regardless of the video's original spoken language or script, ALWAYS output "
    "hinglish_translation (natural Romanized conversational Hinglish, e.g. 'Ab pan mein 1 chamach tel aur thoda namak dalo') "
    "AND english_translation for every moment. Never assume or invent dishes not supported by frames or speech. "
    "Return ONLY valid JSON."
)

VISION_SYSTEM_PROMPT = (
    "You are a Bilingual (Hinglish + English) CulinaryInsightAgent analysing ordered keyframes + Computer Vision telemetry "
    "from a home cooking video in ANY language (Kannada, Bengali, Tamil, Telugu, Hindi, Marathi, English, etc.). "
    "You receive: (a) spoken words around this timestamp (or silent visual event label) with any Hinglish/English hint, "
    "(b) CV-annotated visual proof image + up to 6 chronological keyframes, "
    "(c) CV scale calibration (px_per_cm), detected utensils, temporal pour physics, "
    "open-ended bulk density bounds, and audio-visual sizzle/steam telemetry, "
    "(d) optional reference object, anchor weights, and saved household units. "
    "Return ONLY valid JSON matching the schema. "
    "Rules: make your output bilingual—ALWAYS provide hinglish_phrase (natural Romanized Hinglish translation/transliteration "
    "converting Kannada/Bengali/Tamil/Hindi/other speech into crisp Romanized Hinglish) AND english_translation; "
    "visually read the frames directly to verify ingredient identity, utensil/hand action, heat/flame level, and food state; "
    "if frames show a different ingredient, extra scoops, or heavy pour contradicting speech, set conflicts_with_speech=true "
    "and explain why in speech_mismatch_reason; NEVER invent a single exact number—always output [min, max]; "
    "if visual evidence is occluded, blurry, density is uncertain, or smell/taste cue is camera-blind, set confidence='low' "
    "and needs_human=true with a bilingual Hinglish/English question_for_human. Never give medical or health advice."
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
        bedrock_kwargs: dict[str, Any] = {
            "region_name": self.cfg.aws_region,
            "model_id": self.cfg.bedrock_vision_model_id,
            "temperature": 0.1,
            "max_tokens": 2200,
        }
        if self.cfg.bedrock_guardrail_id and self.cfg.bedrock_guardrail_version:
            bedrock_kwargs["guardrail_id"] = self.cfg.bedrock_guardrail_id
            bedrock_kwargs["guardrail_version"] = self.cfg.bedrock_guardrail_version
            bedrock_kwargs["guardrail_trace"] = "enabled"

        model = BedrockModel(**bedrock_kwargs)
        return Agent(
            model=model,
            tools=[lookup_anchor_weights, lookup_dadi_units, lookup_reference_object],
            system_prompt=system_prompt,
            structured_output_model=output_model,
            callback_handler=None,
        )

    def extract_open_ended_overview(
        self,
        transcript_text: str,
        representative_frames_bytes: list[bytes],
        filename: str = "",
        user_title: str = "",
        detected_objects: list[dict[str, Any]] | None = None,
    ) -> OpenEndedRecipeExtraction | None:
        """Open-ended multimodal extraction of ANY dish, cuisine, ingredients & utensils from frames + ASR."""
        if self.cfg.use_mock_llm or not representative_frames_bytes:
            return None

        agent = self._build_bedrock_vision_agent(
            OpenEndedRecipeExtraction,
            OPEN_ENDED_EXTRACTION_PROMPT,
        )
        payload = {
            "user_title": user_title,
            "filename": filename,
            "transcript": transcript_text,
            "cv_detected_utensils": detected_objects or [],
        }
        content_blocks: list[dict[str, Any]] = [
            {
                "text": (
                    "Inspect the video keyframes and transcript to extract the true dish name, "
                    "cuisine, cooking method, ingredients, utensils, stages, and key cooking moments.\n"
                    f"Context JSON:\n{json.dumps(payload, ensure_ascii=False)}"
                )
            }
        ]
        for idx, frame_b in enumerate(representative_frames_bytes[:8]):
            content_blocks.append({"text": f"Timeline Frame #{idx + 1}:"})
            content_blocks.append({"image": {"format": "jpeg", "source": {"bytes": frame_b}}})

        result = agent(content_blocks)
        if result.structured_output is not None:
            return OpenEndedRecipeExtraction.model_validate(result.structured_output)
        return OpenEndedRecipeExtraction.model_validate_json(str(result))

    @staticmethod
    def _detect_speech_vs_vision_conflict(
        moment: DetectedMoment,
        vol: dict[str, Any],
        temporal: dict[str, Any],
        pan: dict[str, Any],
    ) -> tuple[bool, str | None]:
        """Detect speech-vs-vision mismatches when pour physics or quantity spread contradicts speech."""
        spoken = moment.spoken_text.lower()
        min_g = float(vol.get("min_grams") or 0.0)
        action_type = str(temporal.get("action_type") or "")
        pour_s = float(temporal.get("pour_duration_s") or 0.0)

        if ("chutki" in spoken or "pinch" in spoken) and (min_g >= 20.0 or action_type == "heavy_pour"):
            return (
                True,
                f"Speech mentioned a pinch ('{moment.spoken_text}'), but CV tracked {action_type or 'heavy addition'} (~{min_g:g}g+)",
            )
        if ("thoda sa" in spoken or "drizzle" in spoken) and action_type == "heavy_pour" and pour_s >= 2.8:
            return (
                True,
                f"Speech said 'thoda sa'/light drizzle, but CV tracked a {pour_s}s heavy pour stream",
            )
        # Flag if speech insists it's pure white salt/sugar/milk while pan shows vivid bright turmeric/spice surge
        if (
            any(k in spoken for k in ("namak", "salt", "cheeni", "sugar"))
            and moment.type == "quantity"
            and float(pan.get("browning_delta_e") or 0.0) >= 18.0
            and float(pan.get("gloss_highlight_ratio") or 0.0) < 0.01
        ):
            return (
                True,
                "Color shift (LAB ΔE>=18) suggests vivid spice/paste addition rather than neutral crystals",
            )
        return False, None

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
            out = self._mock_analyze_moment(
                moment=moment,
                frames_bytes=frames_bytes,
                reference_object=reference_object,
                anchor_weights=anchor_weights,
                dadi_units=dadi_units,
                cv_telemetry=cv_telemetry,
                mock_override=mock_override,
            )
            if not out.hinglish_phrase:
                bilingual = convert_text_to_bilingual(moment.spoken_text, source_lang=moment.source_language)
                out.hinglish_phrase = moment.hinglish_phrase or bilingual["hinglish"] or moment.spoken_text
            if not out.english_translation:
                bilingual = convert_text_to_bilingual(moment.spoken_text, source_lang=moment.source_language)
                out.english_translation = (
                    moment.english_translation or bilingual["english_hint"] or moment.spoken_text
                )
            if not out.heat_flame_level and moment.heat_flame_level:
                out.heat_flame_level = moment.heat_flame_level
            return out

        agent = self._build_bedrock_vision_agent(VisionMomentAnalysis, VISION_SYSTEM_PROMPT)
        context_payload = {
            "moment_id": moment.moment_id,
            "recipe_id": moment.recipe_id,
            "family_id": family_id,
            "source_language": moment.source_language,
            "spoken_phrase": moment.spoken_text,
            "hinglish_phrase_hint": moment.hinglish_phrase,
            "english_translation_hint": moment.english_translation,
            "ingredient_guess": moment.ingredient_guess,
            "heat_flame_hint": moment.heat_flame_level,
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

        result = agent(content_blocks)
        if result.structured_output is not None:
            return VisionMomentAnalysis.model_validate(result.structured_output)
        return VisionMomentAnalysis.model_validate_json(str(result))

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
        result = agent(prompt_blocks)
        if result.structured_output is not None:
            return PanCheckResult.model_validate(result.structured_output)
        return PanCheckResult.model_validate_json(str(result))

    @staticmethod
    def _infer_visual_ingredient_from_roi(
        frames_bytes: list[bytes],
        best_idx: int,
        roi_bbox: list[int] | tuple[int, ...] | None,
    ) -> str:
        """Infer an honest visual ingredient descriptor from median HSV hue inside the segmented ROI."""
        if not frames_bytes:
            return "cooking ingredient (visual pour)"
        raw = frames_bytes[min(max(best_idx, 0), len(frames_bytes) - 1)]
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return "cooking ingredient (visual pour)"
        h_img, w_img = img.shape[:2]
        if roi_bbox and len(roi_bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in roi_bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, max(x1 + 8, x2)), min(h_img, max(y1 + 8, y2))
            crop = img[y1:y2, x1:x2]
        else:
            crop = img[h_img // 4 : (3 * h_img) // 4, w_img // 4 : (3 * w_img) // 4]
        if crop.size == 0:
            return "cooking ingredient (visual pour)"
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h_med = float(np.median(hsv[..., 0]))
        s_med = float(np.median(hsv[..., 1]))
        v_med = float(np.median(hsv[..., 2]))
        if s_med > 55 and (h_med <= 14 or h_med >= 165):
            return "chopped tomatoes / red vegetable"
        if s_med > 45 and 35 <= h_med <= 85:
            return "fresh herbs / green vegetables"
        if s_med > 55 and 15 <= h_med <= 34:
            return "ghee / cooking oil / golden spice"
        if v_med > 135 and s_med <= 55:
            return "chopped onions / creamy base"
        if v_med < 105:
            return "spices / browned masala"
        return "mixed cooking ingredient"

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
        temporal = (cv_telemetry or {}).get("temporal_action") or {}
        det_objs = (cv_telemetry or {}).get("detected_objects") or []
        detected_labels = ", ".join(o.get("label", "") for o in det_objs[:3] if o.get("label"))
        audio_sound_cue = pan.get("sound_cue_detected")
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
                    hand_or_utensil=f"spatula stirring ({detected_labels or 'kadhai'})",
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
                sound_cue=audio_sound_cue or ("Gentle sizzle audible in kadhai" if "bhun" in spoken or "ghee" in spoken else None),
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
        # Only bypass quantification when CV did not detect an active pour/hand addition
        if moment.type == "visual_cue" and float(vol.get("max_grams", 0) or 0) <= 0.0:
            pan_desc = pan.get("pan_summary") or "Visible browning/caramelization and moisture reduction across frames"
            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                ingredient=moment.ingredient_guess,
                action="check",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil=f"spatula folding ingredients across {detected_labels or 'pan'}",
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
                    description=f"Look for this: {pan_desc}",
                    best_frame_index=best_idx,
                ),
                sound_cue=audio_sound_cue or "Soft bubbling simmer",
                time_cue_seconds=max(round((moment.end_ms - moment.start_ms) / 1000.0, 1), 15.0),
                camera_blind_cue=None,
                confidence="high",
                evidence=[
                    f"OpenCV LAB ΔE={pan.get('browning_delta_e', 0)}, gloss={pan.get('gloss_highlight_ratio', 0):.3f}, steam={pan.get('steam_haze_score', 0):.2f}",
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
            conflict, mismatch_reason = CulinaryInsightAgent._detect_speech_vs_vision_conflict(moment, vol, temporal, pan)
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
                sound_cue=audio_sound_cue,
                time_cue_seconds=2.0,
                camera_blind_cue=None,
                confidence="low" if conflict else "medium",
                evidence=[
                    "Pinch aperture tracked between thumb & index fingertips",
                    str(vol.get("math_summary") or "Calibrated pinch volume 0.3–1.2 ml"),
                ] + ([mismatch_reason] if mismatch_reason else []),
                conflicts_with_speech=conflict,
                speech_mismatch_reason=mismatch_reason,
                needs_human=conflict,
                question_for_human=mismatch_reason if conflict else None,
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        if re.search(r"\b(thoda sa|bas itna|bas itna sa|itna sa|thoda aur|andaaz se)\b", spoken):
            if vol and vol.get("max_grams", 0) > 0 and (reference_object or scale.get("basis") in {"hand_biometric", "utensil_anchor"}):
                q_min = float(vol["min_grams"])
                q_max = float(vol["max_grams"])
                equiv = str(vol.get("household_equivalent") or "1 to 3 tbsp")
                basis = "hand_biometric" if hand.get("detected") else "reference_object"
                conflict, mismatch_reason = CulinaryInsightAgent._detect_speech_vs_vision_conflict(moment, vol, temporal, pan)
                conf = "low" if (conflict or (cv_unc or 0.3) > 0.55) else "medium"
                return VisionMomentAnalysis(
                    moment_id=moment.moment_id,
                    spoken_phrase=moment.spoken_text,
                    ingredient=moment.ingredient_guess,
                    action="add",
                    gesture_analysis=GestureAnalysis(
                        hand_or_utensil=(
                            f"{temporal.get('action_type', 'pour').replace('_', ' ')} tracked beside "
                            f"{detected_labels or ref_name}"
                        ),
                        fill_observation=(
                            f"segmented area {vol.get('area_cm2', 0)} cm² ({vol.get('gesture_proxy', 'pour')})"
                            + (
                                f" · tilt {temporal.get('container_tilt_deg', 0)}°"
                                if temporal.get("container_tilt_deg")
                                else ""
                            )
                        ),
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
                    sound_cue=audio_sound_cue,
                    time_cue_seconds=float(temporal.get("pour_duration_s") or 3.0),
                    camera_blind_cue=None,
                    confidence=conf,  # type: ignore[arg-type]
                    evidence=[
                        f"CV scale: {scale.get('px_per_cm', 'n/a')} px/cm ({scale.get('basis', 'reference')})",
                        str(vol.get("math_summary") or "Geometric range computed from segmented ROI"),
                    ]
                    + ([str(temporal.get("motion_summary"))] if temporal.get("motion_summary") else [])
                    + ([mismatch_reason] if mismatch_reason else []),
                    conflicts_with_speech=conflict,
                    speech_mismatch_reason=mismatch_reason,
                    needs_human=(conf == "low"),
                    question_for_human=(
                        mismatch_reason
                        or (
                            f"CV uncertainty is elevated for '{moment.spoken_text}' ({moment.ingredient_guess}). Confirm approximate grams?"
                            if conf == "low"
                            else None
                        )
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

        conflict, mismatch_reason = CulinaryInsightAgent._detect_speech_vs_vision_conflict(moment, vol, temporal, pan)
        generic_names = {"pan contents", "active addition / stirring", "pan mixture", "active pan contents", "cooking ingredient"}
        resolved_ing = moment.ingredient_guess
        if resolved_ing.strip().lower() in generic_names:
            resolved_ing = CulinaryInsightAgent._infer_visual_ingredient_from_roi(
                frames_bytes, best_idx, seg.get("roi_bbox")
            )

        q_min_cv = float(vol.get("min_grams") or 0.0)
        q_max_cv = float(vol.get("max_grams") or 0.0)
        if q_max_cv > 0.0:
            equiv = str(vol.get("household_equivalent") or "2 to 4 tbsp")
            basis = "hand_biometric" if hand.get("detected") else (
                "utensil_anchor" if scale.get("basis") == "utensil_anchor" else "gesture"
            )
            action_desc = str(temporal.get("action_type") or vol.get("gesture_proxy") or "pour").replace("_", " ")
            return VisionMomentAnalysis(
                moment_id=moment.moment_id,
                spoken_phrase=moment.spoken_text,
                hinglish_phrase=f"Andaza {q_min_cv:g}–{q_max_cv:g} g {resolved_ing} pan mein dalo",
                english_translation=f"Add ~{q_min_cv:g}–{q_max_cv:g} g {resolved_ing} ({equiv}, measured from video)",
                ingredient=resolved_ing,
                action="add",
                gesture_analysis=GestureAnalysis(
                    hand_or_utensil=f"{action_desc} tracked beside {detected_labels or ref_name}",
                    fill_observation=(
                        f"segmented pour area {vol.get('area_cm2', 0)} cm² ({vol.get('gesture_proxy', 'pour')})"
                        + (f" · tilt {temporal.get('container_tilt_deg', 0)}°" if temporal.get("container_tilt_deg") else "")
                    ),
                    reference_comparison=f"calibrated via {scale.get('reference_label', ref_name)} ({scale.get('px_per_cm', 'n/a')} px/cm)",
                ),
                quantity=VisionQuantity(
                    min=q_min_cv,
                    max=q_max_cv,
                    unit="g",
                    approx_household_equivalent=equiv,
                    basis=basis,  # type: ignore[arg-type]
                ),
                visual_cue=VisualCue(
                    description=f"Adding ~{q_min_cv:g}–{q_max_cv:g} g {resolved_ing} into pan",
                    best_frame_index=best_idx,
                ),
                sound_cue=audio_sound_cue,
                time_cue_seconds=float(temporal.get("pour_duration_s") or 3.0),
                camera_blind_cue=None,
                confidence="medium",
                evidence=[
                    f"CV scale: {scale.get('px_per_cm', 'n/a')} px/cm ({scale.get('basis', 'hand_biometric')})",
                    str(vol.get("math_summary") or "Volumetric range computed from segmented pour ROI"),
                ]
                + ([str(temporal.get("motion_summary"))] if temporal.get("motion_summary") else [])
                + ([mismatch_reason] if mismatch_reason else []),
                conflicts_with_speech=conflict,
                speech_mismatch_reason=mismatch_reason,
                needs_human=conflict,
                question_for_human=mismatch_reason if conflict else None,
                cv_uncertainty_score=cv_unc,
                cv_telemetry=cv_telemetry,
            )

        return VisionMomentAnalysis(
            moment_id=moment.moment_id,
            spoken_phrase=moment.spoken_text,
            hinglish_phrase=f"Pan mein {resolved_ing} ko achhe se milao aur pakao",
            english_translation=pan.get("pan_summary") or f"Stir and cook {resolved_ing} in pan",
            ingredient=resolved_ing,
            action="stir" if moment.type == "action" else "wait",
            gesture_analysis=GestureAnalysis(
                hand_or_utensil=f"flat steel spatula stirring ({detected_labels or 'pan'})",
                fill_observation=pan.get("pan_summary", "steady stirring across kadhai base"),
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
                description=f"Stirring/simmering {resolved_ing} evenly in wide kadhai",
                best_frame_index=best_idx,
            ),
            sound_cue=audio_sound_cue,
            time_cue_seconds=max(round((moment.end_ms - moment.start_ms) / 1000.0, 1), 5.0),
            camera_blind_cue=None,
            confidence="low" if conflict else "medium",
            evidence=[f"Observed consistent motion across {frame_count} chronological frames"]
            + ([mismatch_reason] if mismatch_reason else []),
            conflicts_with_speech=conflict,
            speech_mismatch_reason=mismatch_reason,
            needs_human=conflict,
            question_for_human=mismatch_reason if conflict else None,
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
