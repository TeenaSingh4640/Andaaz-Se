"""Dedicated Strands/Bedrock + deterministic multi-language -> Hinglish normalizer.

Preserves exact timestamps, original_text, detected_language, hinglish_text, and english_text
without ever modifying or rounding CV-measured numeric quantity ranges.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field
from strands import Agent
from strands.models import BedrockModel

from backend.shared.config import AppConfig, load_config
from backend.shared.hinglish_converter import (
    LANGUAGE_DISPLAY_NAMES,
    convert_text_to_bilingual,
    detect_script_language,
)
from backend.shared.schemas import DetectedMoment, NormalizedSegment, RecipeStep


class BatchNormalizedOutput(BaseModel):
    """Structured Bedrock output normalizing regional cooking segments into Hinglish & English."""

    detected_language: str
    segments: list[NormalizedSegment] = Field(default_factory=list)


HINGLISH_NORMALIZER_SYSTEM_PROMPT = (
    "You are the Multilingual-to-Hinglish Culinary Normalizer for 'Andaaz Se'. "
    "Convert cooking transcript segments from ANY language (Urdu, Kannada, Bengali, Tamil, Telugu, "
    "Marathi, Gujarati, Punjabi, Malayalam, Hindi, English) into clear, natural conversational Romanized Hinglish "
    "(e.g., 'Ab kadhai mein 2-3 tbsp ghee garam karo aur ek mutthi pyaaz golden brown hone tak bhuno') "
    "plus accurate English. "
    "STRICT GROUNDING RULES: "
    "1) NEVER alter, round, or invent numbers, gram/tbsp/ml ranges, timings, or confidence flags. "
    "2) ALWAYS copy start_ms, end_ms, segment_id, and original_text verbatim. "
    "3) Preserve regional dish/ingredient names authentically (e.g., panch phoron, saaru, khoya, elaichi, ghee) "
    "with short bracketed English context only if helpful."
)


def _extract_numeric_tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", text)


class HinglishNormalizer:
    """Normalizes moments, review questions, and recipe steps into Hinglish + English."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.cfg = config or load_config()

    def normalize_segments(
        self,
        segments: list[dict[str, Any]],
        language_hint: str | None = None,
    ) -> list[NormalizedSegment]:
        """Convert timestamped segments into NormalizedSegment items with original/hinglish/english."""
        if not segments:
            return []

        if self.cfg.use_mock_llm:
            return self._deterministic_normalize(segments, language_hint=language_hint)

        try:
            bedrock_kwargs: dict[str, Any] = {
                "region_name": self.cfg.aws_region,
                "model_id": self.cfg.bedrock_text_model_id,
                "temperature": 0.1,
                "max_tokens": 2500,
            }
            if self.cfg.bedrock_guardrail_id and self.cfg.bedrock_guardrail_version:
                bedrock_kwargs["guardrail_id"] = self.cfg.bedrock_guardrail_id
                bedrock_kwargs["guardrail_version"] = self.cfg.bedrock_guardrail_version
            agent = Agent(
                model=BedrockModel(**bedrock_kwargs),
                system_prompt=HINGLISH_NORMALIZER_SYSTEM_PROMPT,
                structured_output_model=BatchNormalizedOutput,
                callback_handler=None,
            )
            prompt = (
                f"Detected language hint: {language_hint or 'auto'}.\n"
                f"Normalize these timestamped segments strictly preserving segment_id, start_ms, end_ms, "
                f"original_text, and all numeric quantities:\n{json.dumps(segments, ensure_ascii=False)}"
            )
            res = agent(prompt)
            parsed = (
                BatchNormalizedOutput.model_validate(res.structured_output)
                if res.structured_output is not None
                else BatchNormalizedOutput.model_validate_json(str(res))
            )
            if len(parsed.segments) == len(segments):
                # Integrity guard: ensure verbatim original_text, timestamps, and numeric preservation
                by_id = {s["segment_id"]: s for s in segments}
                out: list[NormalizedSegment] = []
                for ns in parsed.segments:
                    src = by_id.get(ns.segment_id)
                    if not src:
                        continue
                    orig_nums = _extract_numeric_tokens(src["text"])
                    h_nums = _extract_numeric_tokens(ns.hinglish_text)
                    safe_hinglish = (
                        ns.hinglish_text
                        if orig_nums == h_nums
                        else convert_text_to_bilingual(src["text"], source_lang=language_hint)["hinglish"]
                    )
                    raw_lang = str(src.get("language") or parsed.detected_language or language_hint or "auto")
                    lang_label = LANGUAGE_DISPLAY_NAMES.get(raw_lang.lower(), raw_lang)
                    out.append(
                        NormalizedSegment(
                            segment_id=src["segment_id"],
                            start_ms=int(src["start_ms"]),
                            end_ms=int(src["end_ms"]),
                            original_text=src["text"],
                            detected_language=lang_label,
                            hinglish_text=safe_hinglish or src["text"],
                            english_text=ns.english_text or src["text"],
                        )
                    )
                if len(out) == len(segments):
                    return out
        except Exception:
            pass

        return self._deterministic_normalize(segments, language_hint=language_hint)

    @staticmethod
    def _deterministic_normalize(
        segments: list[dict[str, Any]],
        language_hint: str | None = None,
    ) -> list[NormalizedSegment]:
        out: list[NormalizedSegment] = []
        for seg in segments:
            orig = str(seg.get("text") or "").strip()
            if not orig:
                continue
            code = str(seg.get("language") or language_hint or "").split("-")[0].lower()
            if not code or code == "auto":
                code = detect_script_language(orig)
            bilingual = convert_text_to_bilingual(orig, source_lang=code)
            det_code = bilingual.get("source_language") or code or "en"
            lang_label = LANGUAGE_DISPLAY_NAMES.get(det_code.lower(), det_code.title())
            out.append(
                NormalizedSegment(
                    segment_id=str(seg.get("segment_id") or "seg_0"),
                    start_ms=int(seg.get("start_ms", 0)),
                    end_ms=int(seg.get("end_ms", 0)),
                    original_text=orig,
                    detected_language=lang_label,
                    hinglish_text=bilingual["hinglish"] or orig,
                    english_text=bilingual["english_hint"] or orig,
                )
            )
        return out


def normalize_detected_moments(
    moments: list[DetectedMoment],
    language_hint: str | None = None,
    config: AppConfig | None = None,
) -> list[DetectedMoment]:
    """Attach original_text, detected_language, hinglish_text, and english_text onto DetectedMoments."""
    if not moments:
        return moments
    normalizer = HinglishNormalizer(config=config)
    payload = [
        {
            "segment_id": m.moment_id,
            "start_ms": m.start_ms,
            "end_ms": m.end_ms,
            "text": m.original_text or m.spoken_text,
            "language": m.source_language or language_hint or "auto",
        }
        for m in moments
    ]
    normalized = {n.segment_id: n for n in normalizer.normalize_segments(payload, language_hint=language_hint)}
    for m in moments:
        n = normalized.get(m.moment_id)
        if n is None:
            continue
        m.original_text = n.original_text
        m.detected_language = n.detected_language
        m.hinglish_text = n.hinglish_text
        m.hinglish_phrase = m.hinglish_phrase or n.hinglish_text
        m.english_text = m.english_translation or n.english_text
        m.english_translation = m.english_translation or n.english_text
    return moments


def enrich_recipe_bilingual_fields(
    steps: list[RecipeStep],
    detected_language: str = "Hinglish",
) -> list[RecipeStep]:
    """Ensure every RecipeStep exposes hinglish_text, english_text, original_text, and detected_language."""
    for s in steps:
        if not s.english_text:
            s.english_text = s.instruction
        if not s.hinglish_text:
            s.hinglish_text = s.hinglish_instruction or s.hinglish_cue or s.instruction
        if not s.hinglish_instruction:
            s.hinglish_instruction = s.hinglish_text
        if not s.original_text:
            s.original_text = s.transcript_snippet
        if not s.detected_language:
            s.detected_language = detected_language
    return steps
