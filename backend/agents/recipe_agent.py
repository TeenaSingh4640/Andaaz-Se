"""Strands RecipeWriterAgent synthesizing strictly grounded beginner-proof recipes."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from strands import Agent
from strands.models import BedrockModel

from backend.agents.tools import (
    lookup_anchor_weights,
    lookup_dadi_units,
    lookup_reference_object,
    validate_recipe_grounding_logic,
    verify_grounding,
)
from backend.lambdas.hinglish_normalizer import enrich_recipe_bilingual_fields
from backend.lambdas.polly_service import humanize_hinglish_for_voice
from backend.shared.config import AppConfig, load_config
from backend.shared.schemas import (
    AnchorWeight,
    PublishedRecipe,
    RecipeIngredient,
    RecipeStep,
    ReferenceObject,
    VerifiedMoment,
)

RECIPE_WRITER_SYSTEM_PROMPT = (
    "You are the Bilingual (Hinglish + English) RecipeWriterAgent for 'Andaaz Se — Culinary Computer Vision Analyzer'. "
    "Generate a clear, beginner-proof bilingual recipe strictly from the verified moments provided across ANY dish or language "
    "(including videos originally spoken in Kannada, Bengali, Tamil, Telugu, Marathi, Hindi, English, etc.). "
    "Rules: "
    "1) Include ONLY ingredients, quantities, cues, heat/flame notes, and actions present in verified moments—never invent quantities. "
    "2) Every ingredient must carry its numeric min-max range, unit, approx_household_equivalent, source, confidence, trust_badge, and moment_id. "
    "3) Every step MUST be bilingual: set instruction in clear English, hinglish_instruction in natural Romanized Hinglish "
    "(e.g. 'Ab pan mein 30-45 g cheeni dalo aur medium aanch par milao'), hinglish_cue (Romanized Hinglish cue), "
    "english_translation, exact transcript_snippet, start_ms, end_ms, and clip_key from its moment. "
    "4) Any camera-blind sensory cue (smell/taste/heat) MUST keep 'Ask Dadi' in ask_dadi_cue and surface any family note. "
    "5) Never include medical, dietary, or health claims. "
    "Always call verify_grounding before returning the final JSON."
)


class GroundingValidationError(ValueError):
    """Raised when a generated recipe fails strict grounding or safety validation."""


class RecipeWriterAgent:
    """Builds PublishedRecipe from verified moments using Strands + Bedrock Guardrails (or mock)."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.cfg = config or load_config()

    def _build_bedrock_recipe_agent(self) -> Agent:
        bedrock_kwargs: dict[str, Any] = {
            "region_name": self.cfg.aws_region,
            "model_id": self.cfg.bedrock_text_model_id,
            "temperature": 0.1,
            "max_tokens": 4000,
        }
        if self.cfg.bedrock_guardrail_id and self.cfg.bedrock_guardrail_version:
            bedrock_kwargs["guardrail_id"] = self.cfg.bedrock_guardrail_id
            bedrock_kwargs["guardrail_version"] = self.cfg.bedrock_guardrail_version
            bedrock_kwargs["guardrail_trace"] = "enabled"

        model = BedrockModel(**bedrock_kwargs)
        return Agent(
            model=model,
            tools=[
                lookup_anchor_weights,
                lookup_dadi_units,
                lookup_reference_object,
                verify_grounding,
            ],
            system_prompt=RECIPE_WRITER_SYSTEM_PROMPT,
            structured_output_model=PublishedRecipe,
            callback_handler=None,
        )

    def write_recipe(
        self,
        recipe_id: str,
        title: str,
        owner_id: str,
        verified_moments: list[VerifiedMoment],
        reference_object: ReferenceObject | None = None,
        anchor_weights: list[AnchorWeight] | None = None,
        is_demo: bool = False,
        require_human_confirmation: bool = False,
        subtitle: str = "Andaaz Se — Culinary Computer Vision Recipe",
    ) -> PublishedRecipe:
        """Synthesize and deterministically validate the final recipe."""
        if require_human_confirmation:
            unresolved = [
                vm.moment.moment_id
                for vm in verified_moments
                if vm.gate.status == "NEEDS_HUMAN" and vm.human_confirmation is None
            ]
            if unresolved:
                raise GroundingValidationError(
                    f"Cannot generate recipe while moments await human confirmation: {unresolved}"
                )

        if self.cfg.use_mock_llm:
            recipe = self._mock_write_recipe(
                recipe_id=recipe_id,
                title=title,
                owner_id=owner_id,
                verified_moments=verified_moments,
                reference_object=reference_object,
                anchor_weights=anchor_weights or [],
                is_demo=is_demo,
                subtitle=subtitle,
            )
        else:
            agent = self._build_bedrock_recipe_agent()
            serialized_moments = [vm.model_dump() for vm in verified_moments]
            prompt = (
                f"Create PublishedRecipe JSON for recipe_id='{recipe_id}', title='{title}', "
                f"subtitle='{subtitle}', owner_id='{owner_id}', is_demo={is_demo}.\n"
                f"Verified Moments:\n{json.dumps(serialized_moments, ensure_ascii=False)}"
            )
            result = agent(prompt)
            if result.structured_output is not None:
                recipe = PublishedRecipe.model_validate(result.structured_output)
            else:
                recipe = PublishedRecipe.model_validate_json(str(result))

        enrich_recipe_bilingual_fields(recipe.steps, detected_language=recipe.detected_language)
        check = validate_recipe_grounding_logic(
            recipe.model_dump(), [vm.model_dump() for vm in verified_moments]
        )
        if not check["valid"]:
            raise GroundingValidationError(
                "Generated recipe failed grounding validation: " + "; ".join(check["errors"])
            )
        return recipe

    @staticmethod
    def _mock_write_recipe(
        recipe_id: str,
        title: str,
        owner_id: str,
        verified_moments: list[VerifiedMoment],
        reference_object: ReferenceObject | None,
        anchor_weights: list[AnchorWeight],
        is_demo: bool,
        subtitle: str = "Andaaz Se — Culinary Computer Vision Recipe",
    ) -> PublishedRecipe:
        now = datetime.now(timezone.utc).isoformat()
        ordered = sorted(verified_moments, key=lambda vm: vm.moment.start_ms)

        ingredients: list[RecipeIngredient] = []
        steps: list[RecipeStep] = []
        human_confirmed_count = 0

        for idx, vm in enumerate(ordered, start=1):
            if vm.human_confirmation is not None:
                human_confirmed_count += 1

            step_ingredients: list[RecipeIngredient] = []
            if vm.vision.action == "add" or vm.calibrated_quantity.max > 0:
                ing = RecipeIngredient(
                    name=vm.vision.ingredient,
                    quantity=vm.calibrated_quantity,
                    moment_id=vm.moment.moment_id,
                    transcript_snippet=vm.moment.spoken_text,
                    start_ms=vm.moment.start_ms,
                    end_ms=vm.moment.end_ms,
                )
                ingredients.append(ing)
                step_ingredients.append(ing)

            ask_dadi_cue = (
                f"Ask Dadi — {vm.vision.camera_blind_cue or vm.moment.camera_blind_reason or 'Sensory check (smell/taste/heat)'}"
                if vm.moment.is_camera_blind
                else None
            )
            family_note = vm.human_confirmation.ask_dadi_note if vm.human_confirmation else None

            if vm.vision.action == "add":
                qty = vm.calibrated_quantity
                qty_str = (
                    f"{qty.min:g}–{qty.max:g} {qty.unit}"
                    if qty.min != qty.max
                    else f"{qty.min:g} {qty.unit}"
                )
                equiv = (
                    f" ({qty.approx_household_equivalent})"
                    if qty.approx_household_equivalent
                    else ""
                )
                instruction = (
                    f"Add {qty_str}{equiv} of {vm.vision.ingredient}. "
                    f"Gesture observed: {vm.vision.gesture_analysis.hand_or_utensil} — "
                    f"{vm.vision.gesture_analysis.fill_observation}."
                )
                hinglish_instruction = humanize_hinglish_for_voice(
                    f"Ab {qty_str}{equiv} {vm.vision.ingredient} pan mein dalo, "
                    f"{vm.vision.gesture_analysis.hand_or_utensil} se {vm.vision.gesture_analysis.fill_observation}."
                )
                step_title = f"Add {vm.vision.ingredient}"
            elif vm.vision.action == "check":
                instruction = (
                    f"Watch the cooking pan closely: {vm.vision.visual_cue.description}."
                )
                hinglish_instruction = (
                    f"Pan ko dhyan se dekho: {vm.vision.visual_cue.description}."
                )
                step_title = f"Look for this: {vm.vision.ingredient}"
            else:
                duration_hint = (
                    f" for ~{int(vm.vision.time_cue_seconds)}s"
                    if vm.vision.time_cue_seconds and vm.vision.time_cue_seconds > 0
                    else ""
                )
                hinglish_dur = (
                    f" lagbhag {int(vm.vision.time_cue_seconds)} second tak"
                    if vm.vision.time_cue_seconds and vm.vision.time_cue_seconds > 0
                    else ""
                )
                instruction = (
                    f"{vm.vision.action.title()} {vm.vision.ingredient}{duration_hint}. "
                    f"Look for this: {vm.vision.visual_cue.description}."
                )
                hinglish_instruction = (
                    f"{vm.vision.ingredient} ko{hinglish_dur} achhe se {vm.vision.action} karo. "
                    f"Dhyaan rakho: {vm.vision.visual_cue.description}."
                )
                step_title = f"{vm.vision.action.title()} {vm.vision.ingredient}"

            steps.append(
                RecipeStep(
                    step_number=idx,
                    step_id=f"step_{idx:02d}",
                    title=step_title,
                    instruction=instruction,
                    english_text=instruction,
                    hinglish_instruction=hinglish_instruction,
                    hinglish_text=hinglish_instruction,
                    original_text=vm.moment.original_text or vm.moment.spoken_text,
                    detected_language=vm.moment.detected_language or "Hinglish",
                    hinglish_cue=vm.vision.hinglish_phrase or vm.moment.hinglish_phrase or vm.moment.spoken_text,
                    english_translation=vm.vision.english_translation or vm.moment.english_translation,
                    visual_cue_description=vm.vision.visual_cue.description,
                    heat_flame_level=vm.vision.heat_flame_level or vm.moment.heat_flame_level,
                    sound_cue=vm.vision.sound_cue,
                    moment_id=vm.moment.moment_id,
                    transcript_snippet=vm.moment.spoken_text,
                    start_ms=vm.moment.start_ms,
                    end_ms=vm.moment.end_ms,
                    clip_key=vm.moment.clip_key,
                    keyframe_keys=list(vm.moment.keyframe_keys),
                    best_frame_index=min(
                        vm.vision.visual_cue.best_frame_index,
                        max(len(vm.moment.keyframe_keys) - 1, 0),
                    ),
                    ask_dadi_cue=ask_dadi_cue,
                    family_note=family_note,
                    trust_badge=vm.calibrated_quantity.trust_badge,
                    ingredients_used=step_ingredients,
                )
            )

        det_lang = next(
            (vm.moment.detected_language for vm in ordered if vm.moment.detected_language),
            "Hinglish",
        )
        return PublishedRecipe(
            recipe_id=recipe_id,
            title=title,
            subtitle=subtitle,
            detected_language=det_lang,
            owner_id=owner_id,
            is_demo=is_demo,
            status="PUBLISHED",
            created_at=now,
            updated_at=now,
            reference_object=reference_object,
            anchor_weights=anchor_weights,
            ingredients=ingredients,
            steps=steps,
            moments_count=len(ordered),
            human_confirmed_count=human_confirmed_count,
        )
