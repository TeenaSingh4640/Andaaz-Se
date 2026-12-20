"""Stage A: Open-ended, recipe-agnostic timeline segmentation & multimodal extraction builder."""

from __future__ import annotations

import re
from typing import Any

from backend.shared.config import load_config
from backend.shared.hinglish_converter import (
    LANGUAGE_DISPLAY_NAMES,
    convert_text_to_bilingual,
    detect_script_language,
    normalize_token_to_hinglish,
)
from backend.shared.schemas import DetectedMoment, MomentType, OpenEndedRecipeExtraction, VideoExtractionSummary
from backend.shared.store import RecipeStore, get_store

# Structural (non-recipe-specific) linguistic cues used only to tag pause-segmented ASR clauses
_SENSORY_BLIND_REGEX = re.compile(
    r"\b(aroma|smell|fragrance|scent|taste|tasting|savor|khushboo|mehak|chakh|heat\s*feel|aanch\s*mehsoos)\b",
    re.IGNORECASE,
)
_VISUAL_CUE_REGEX = re.compile(
    r"\b(until|turn(?:s|ed)?|color|colour|golden|brown|crisp|thick|reduce|simmer|boil|bubbl|foam|separat|soft|translucent|char|gloss|jab\s+tak|rang|ho\s+jaye|alag\s+ho|sukh\s+jaye|dikhe)\b",
    re.IGNORECASE,
)
_TIME_HEAT_REGEX = re.compile(
    r"\b(\d+\s*(?:sec|secs|second|seconds|min|mins|minute|minutes|hour|hr)|low\s*flame|medium\s*flame|high\s*flame|simmer|low\s*heat|medium\s*heat|high\s*heat|dheemi|tez\s*aanch|thodi\s*der)\b",
    re.IGNORECASE,
)
_QUANTIFIER_REGEX = re.compile(
    r"\b(\d+(?:\.\d+)?|half|quarter|one|two|three|some|little|bit|pinch|handful|splash|drizzle|dash|spoon|tsp|tbsp|cup|bowl|ladle|katori|chamach|chamcha|mutthi|chutki|thoda|itna|bas\s+itna|andaaz|aise)\b",
    re.IGNORECASE,
)
_ACTION_CUE_REGEX = re.compile(
    r"\b(add|pour|mix|stir|fold|toss|whip|whisk|beat|knead|roast|fry|saute|sauté|sear|simmer|boil|steam|bake|grill|garnish|sprinkle|drizzle|temper|mash|chop|grate|blend|drain|coat|spread|flip|heat|dalo|daal\s*do|milao|bhuno|pakao|seko|tadka)\b",
    re.IGNORECASE,
)

# Functional grammar words excluded when pulling structural noun phrases from spoken clauses
_GRAMMAR_STOPWORDS = {
    "the", "a", "an", "and", "or", "with", "into", "in", "on", "to", "for", "of", "from",
    "until", "it", "this", "that", "these", "some", "little", "bit", "about", "roughly",
    "more", "less", "very", "well", "slowly", "gently", "evenly", "now", "then", "next",
    "first", "finally", "half", "quarter", "one", "two", "three", "pinch", "handful",
    "splash", "drizzle", "dash", "spoon", "ladle", "cup", "bowl", "golden", "brown",
    "soft", "ready", "heat", "flame", "medium", "low", "high", "minute", "minutes",
    "second", "seconds", "add", "pour", "mix", "stir", "fold", "toss", "whisk", "roast",
    "fry", "saute", "simmer", "boil", "steam", "bake", "grill", "garnish", "sprinkle",
    "temper", "mash", "chop", "grate", "blend", "spread", "flip",
    "ek", "do", "teen", "thoda", "sa", "si", "se", "aur", "mutthi", "chutki", "bhar",
    "bas", "itna", "andaaz", "aise", "dalo", "daal", "milao", "bhuno", "pakao", "karo",
    "seko", "jab", "tak", "ho", "jaye", "na", "ab", "yahan", "yeh", "mein", "me", "ke",
    "ka", "ki", "ko", "katori", "chamach", "chamcha", "dheemi", "tej", "aanch", "der",
}


def extract_word_tokens(transcribe_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ordered pronunciation words with millisecond timestamps from Transcribe/Whisper JSON."""
    items = transcribe_json.get("results", {}).get("items", [])
    words: list[dict[str, Any]] = []
    for item in items:
        if item.get("type") != "pronunciation":
            continue
        alts = item.get("alternatives") or []
        raw_content = alts[0].get("raw_content") or alts[0].get("content", "") if alts else ""
        content = alts[0].get("content", "") if alts else ""
        hinglish_tok, _ = normalize_token_to_hinglish(raw_content or content)
        conf = float(alts[0].get("confidence", "1.0")) if alts else 0.0
        start_s = float(item["start_time"]) if "start_time" in item else None
        end_s = float(item["end_time"]) if "end_time" in item else None
        if not (raw_content or content) or start_s is None or end_s is None:
            continue
        norm_word = hinglish_tok or content
        words.append(
            {
                "word": norm_word,
                "raw_word": raw_content or content,
                "lower": norm_word.lower(),
                "start_ms": int(round(start_s * 1000)),
                "end_ms": int(round(end_s * 1000)),
                "confidence": conf,
            }
        )
    return words


def _extract_clause_noun_phrase(text: str) -> str:
    """Dynamically extract up to a 2-word content noun phrase from any speech clause."""
    tokens = re.findall(r"[^\W\d_]+(?:-[^\W\d_]+)?", text.lower(), flags=re.UNICODE)
    nouns: list[str] = []
    for tok in tokens:
        if tok in _GRAMMAR_STOPWORDS or len(tok) <= 2:
            if nouns:
                break
            continue
        nouns.append(tok)
        if len(nouns) >= 2:
            break
    return " ".join(nouns) if nouns else "cooking ingredient"


def _classify_camera_blind(clause_text: str) -> tuple[bool, str | None]:
    match = _SENSORY_BLIND_REGEX.search(clause_text)
    if match:
        marker = match.group(0)
        return True, f"Sensory cue '{marker}' cannot be observed cleanly on camera alone"
    return False, None


def _classify_clause_moment(clause_text: str) -> tuple[MomentType, str | None]:
    """Determine moment type and matched structural marker for any culinary utterance."""
    if _SENSORY_BLIND_REGEX.search(clause_text) or _VISUAL_CUE_REGEX.search(clause_text):
        m = _SENSORY_BLIND_REGEX.search(clause_text) or _VISUAL_CUE_REGEX.search(clause_text)
        return "visual_cue", (m.group(0) if m else None)
    q_match = _QUANTIFIER_REGEX.search(clause_text)
    if q_match:
        return "quantity", q_match.group(0)
    t_match = _TIME_HEAT_REGEX.search(clause_text)
    if t_match:
        return "time", t_match.group(0)
    a_match = _ACTION_CUE_REGEX.search(clause_text)
    if a_match:
        return "action", a_match.group(0)
    return "action", None


def _extract_heat_hint(clause_text: str) -> str | None:
    lower = clause_text.lower()
    if any(k in lower for k in ("high heat", "high flame", "tej aanch", "boil", "sear")):
        return "High heat"
    if any(k in lower for k in ("low heat", "low flame", "simmer", "dheemi", "gentle")):
        return "Low / gentle heat"
    if any(k in lower for k in ("medium heat", "medium flame", "madhyam")):
        return "Medium heat"
    return None


def infer_dish_name_and_method(
    full_text: str,
    filename: str = "",
    user_title: str = "",
    ingredients: list[str] | None = None,
    multimodal_extraction: OpenEndedRecipeExtraction | None = None,
) -> tuple[str, str]:
    """Infer dish name & cooking style dynamically without any hardcoded dish regex tables."""
    if multimodal_extraction is not None and multimodal_extraction.dish_name.strip():
        return multimodal_extraction.dish_name.strip(), multimodal_extraction.cooking_method.strip()

    generic_titles = {
        "",
        "home cooking recipe",
        "uploaded cooking recipe",
        "home-style recipe",
        "recipe",
    }
    if user_title.strip().lower() not in generic_titles:
        ing_preview = ", ".join((ingredients or [])[:4]) or "observed kitchen ingredients"
        return user_title.strip(), f"Prepared dynamically using {ing_preview}"

    clean_file = re.sub(r"[_\-.]+", " ", filename.rsplit(".", 1)[0]).strip()
    if clean_file and not re.match(
        r"^(?:video|vid|img|clip|cooking|recipe|sample|test|recording)\s*\d*$",
        clean_file.lower(),
    ):
        pretty = clean_file.title()
        ing_preview = ", ".join((ingredients or [])[:4]) or "observed ingredients"
        return pretty, f"Prepared from video using {ing_preview}"

    if ingredients:
        lead = ingredients[0].strip().title()
        return f"Home-Style {lead} Dish", f"Prepared with {', '.join(ingredients[:4])}"

    return "Uploaded Cooking Recipe", "Analyzed across full video timeline"


def detect_moments_from_transcript(
    recipe_id: str,
    transcribe_json: dict[str, Any],
    pause_gap_ms: int = 950,
    max_clause_words: int = 8,
) -> list[DetectedMoment]:
    """Segment the FULL timestamped transcript into culinary events without hardcoded ingredient lists."""
    words = extract_word_tokens(transcribe_json)
    if not words:
        return []

    clauses: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for tok in words:
        if current:
            gap = tok["start_ms"] - current[-1]["end_ms"]
            if gap >= pause_gap_ms or len(current) >= max_clause_words:
                clauses.append(current)
                current = []
        current.append(tok)
    if current:
        clauses.append(current)

    moments: list[DetectedMoment] = []
    for idx, cl in enumerate(clauses, start=1):
        raw_items_str = " ".join(w.get("raw_word", w["word"]) for w in cl)
        hinglish_text = " ".join(w["word"] for w in cl)
        raw_text = raw_items_str or hinglish_text
        bilingual = convert_text_to_bilingual(raw_text)
        final_hinglish = bilingual["hinglish"] or hinglish_text
        lang_code = bilingual["source_language"]
        lang_label = LANGUAGE_DISPLAY_NAMES.get(lang_code.lower(), lang_code)
        eng_hint = bilingual["english_hint"] if lang_code != "en" else raw_text
        m_type, matched = _classify_clause_moment(final_hinglish)
        is_blind, blind_reason = _classify_camera_blind(final_hinglish)
        ingredient = _extract_clause_noun_phrase(final_hinglish)
        moments.append(
            DetectedMoment(
                moment_id=f"m_{idx:03d}",
                recipe_id=recipe_id,
                start_ms=cl[0]["start_ms"],
                end_ms=max(cl[-1]["end_ms"], cl[0]["start_ms"] + 500),
                spoken_text=final_hinglish if raw_text != final_hinglish else raw_text,
                original_text=raw_text,
                hinglish_phrase=final_hinglish,
                hinglish_text=final_hinglish,
                english_translation=eng_hint if lang_code != "en" else None,
                english_text=eng_hint,
                source_language=lang_code,
                detected_language=lang_label,
                matched_phrase=matched,
                ingredient_guess=ingredient,
                heat_flame_level=_extract_heat_hint(final_hinglish),
                type=m_type,
                is_camera_blind=is_blind,
                camera_blind_reason=blind_reason,
            )
        )
    return moments


def merge_open_ended_moments(
    recipe_id: str,
    base_moments: list[DetectedMoment],
    multimodal_extraction: OpenEndedRecipeExtraction | None,
    visual_timeline_events: list[dict[str, Any]] | None = None,
    duration_ms: int = 0,
) -> list[DetectedMoment]:
    """Fuse speech clauses + model-driven open-ended moments + silent visual timeline events."""
    merged = list(base_moments)
    max_ms = max(duration_ms, 10_000)

    def _overlaps_existing(t_ms: int, ingredient: str) -> bool:
        ing_low = ingredient.lower().strip()
        for existing in merged:
            if abs(existing.start_ms - t_ms) <= 2200:
                if not ing_low or ing_low in existing.ingredient_guess.lower() or existing.ingredient_guess.lower() in ing_low:
                    return True
        return False

    if multimodal_extraction is not None:
        for cand in multimodal_extraction.open_ended_moments:
            t_ms = min(max(0, int(round(cand.approx_timestamp_s * 1000))), max(0, max_ms - 1000))
            end_ms = (
                min(max_ms, int(round(cand.end_timestamp_s * 1000)))
                if cand.end_timestamp_s and cand.end_timestamp_s > cand.approx_timestamp_s
                else min(max_ms, t_ms + 3000)
            )
            # If an ASR moment overlaps closely, enrich its metadata rather than duplicating
            matched_existing = next(
                (m for m in merged if abs(m.start_ms - t_ms) <= 2200),
                None,
            )
            if matched_existing is not None:
                if cand.ingredient and matched_existing.ingredient_guess == "cooking ingredient":
                    matched_existing.ingredient_guess = cand.ingredient
                if cand.hinglish_translation:
                    matched_existing.hinglish_phrase = cand.hinglish_translation
                if cand.english_translation and not matched_existing.english_translation:
                    matched_existing.english_translation = cand.english_translation
                if cand.heat_flame_level and not matched_existing.heat_flame_level:
                    matched_existing.heat_flame_level = cand.heat_flame_level
                if cand.is_camera_blind:
                    matched_existing.is_camera_blind = True
                    matched_existing.camera_blind_reason = (
                        cand.camera_blind_reason or matched_existing.camera_blind_reason
                    )
                continue

            conv = convert_text_to_bilingual(cand.spoken_or_visual_cue)
            merged.append(
                DetectedMoment(
                    moment_id=f"m_{len(merged) + 1:03d}",
                    recipe_id=recipe_id,
                    start_ms=t_ms,
                    end_ms=max(t_ms + 500, end_ms),
                    spoken_text=cand.spoken_or_visual_cue,
                    hinglish_phrase=cand.hinglish_translation or conv["hinglish"],
                    english_translation=cand.english_translation or conv["english_hint"],
                    source_language=conv["source_language"],
                    matched_phrase=cand.utensil or "multimodal_timeline",
                    ingredient_guess=cand.ingredient,
                    heat_flame_level=cand.heat_flame_level,
                    type=cand.moment_type,
                    is_camera_blind=cand.is_camera_blind,
                    camera_blind_reason=cand.camera_blind_reason,
                )
            )

    # Also fill any uncovered gaps with silent visual activity change-points so full timeline is covered
    for ve in visual_timeline_events or []:
        t_ms = int(ve.get("start_ms", 0))
        if any(abs(m.start_ms - t_ms) <= 1800 for m in merged):
            continue
        label = str(ve.get("summary") or "Silent visual cooking transition observed in frame")
        ing_guess = str(ve.get("ingredient_guess") or "active pan contents")
        merged.append(
            DetectedMoment(
                moment_id=f"m_{len(merged) + 1:03d}",
                recipe_id=recipe_id,
                start_ms=t_ms,
                end_ms=min(max_ms, int(ve.get("end_ms", t_ms + 3000))),
                spoken_text=label,
                original_text=label,
                hinglish_phrase=f"{ing_guess} pan action — {label}",
                hinglish_text=f"{ing_guess} pan action — {label}",
                english_translation=label,
                english_text=label,
                source_language="visual",
                detected_language="Visual Timeline",
                matched_phrase="silent_visual_event",
                ingredient_guess=ing_guess,
                type=ve.get("moment_type", "action"),
            )
        )

    merged.sort(key=lambda m: m.start_ms)
    for idx, m in enumerate(merged, start=1):
        m.moment_id = f"m_{idx:03d}"
    return merged


def build_extraction_summary(
    recipe_id: str,
    transcribe_json: dict[str, Any],
    moments: list[DetectedMoment],
    video_metadata: dict[str, Any] | None = None,
    filename: str = "",
    user_title: str = "",
    multimodal_extraction: OpenEndedRecipeExtraction | None = None,
    detected_utensils: list[str] | None = None,
) -> VideoExtractionSummary:
    """Construct Stage A structured VideoExtractionSummary dynamically from moments, CV, and Bedrock."""
    video_metadata = video_metadata or {}
    transcripts = transcribe_json.get("results", {}).get("transcripts", [])
    full_text = transcripts[0].get("transcript", "") if transcripts else ""
    if not full_text:
        full_text = " ".join(w["word"] for w in extract_word_tokens(transcribe_json))

    ingredients: list[str] = []
    if multimodal_extraction:
        for ing in multimodal_extraction.ingredients:
            cleaned = ing.strip()
            if cleaned and cleaned not in ingredients:
                ingredients.append(cleaned)
    for m in moments:
        g = m.ingredient_guess.strip()
        if g and g not in {"cooking ingredient", "active pan contents"} and g not in ingredients:
            ingredients.append(g)

    utensils: list[str] = []
    for ut in (multimodal_extraction.utensils if multimodal_extraction else []) + (detected_utensils or []):
        cleaned = ut.strip()
        if cleaned and cleaned not in utensils:
            utensils.append(cleaned)

    stages: list[str] = []
    if multimodal_extraction and multimodal_extraction.cooking_stages:
        stages = [s.strip() for s in multimodal_extraction.cooking_stages if s.strip()]
    else:
        for m in moments[:6]:
            stage_label = f"{m.type.replace('_', ' ').title()}: {m.ingredient_guess}"
            if stage_label not in stages:
                stages.append(stage_label)
        if not stages:
            stages = ["Full-video visual & culinary timeline inspection"]

    dish_name, cooking_method = infer_dish_name_and_method(
        full_text=full_text,
        filename=filename,
        user_title=user_title,
        ingredients=ingredients,
        multimodal_extraction=multimodal_extraction,
    )
    cuisine = (
        multimodal_extraction.cuisine.strip()
        if multimodal_extraction and multimodal_extraction.cuisine
        else "Recipe-Agnostic Culinary Video"
    )
    extraction_mode = (
        "bedrock_multimodal" if multimodal_extraction is not None else "open_ended_cv_timeline"
    )

    vague_phrases = [
        {
            "moment_id": m.moment_id,
            "phrase": m.matched_phrase or m.spoken_text,
            "spoken_text": m.spoken_text,
            "ingredient": m.ingredient_guess,
            "start_ms": m.start_ms,
        }
        for m in moments
        if m.type == "quantity"
    ]
    visual_cues = [
        {
            "moment_id": m.moment_id,
            "spoken_text": m.spoken_text,
            "start_ms": m.start_ms,
        }
        for m in moments
        if m.type == "visual_cue" and not m.is_camera_blind
    ]
    time_flame_cues = [
        {
            "moment_id": m.moment_id,
            "spoken_text": m.spoken_text,
            "start_ms": m.start_ms,
        }
        for m in moments
        if m.type == "time" or m.heat_flame_level is not None
    ]
    camera_blind_cues = [
        {
            "moment_id": m.moment_id,
            "spoken_text": m.spoken_text,
            "reason": m.camera_blind_reason,
            "start_ms": m.start_ms,
        }
        for m in moments
        if m.is_camera_blind
    ]

    raw_items = " ".join(
        str((it.get("alternatives") or [{}])[0].get("content", ""))
        for it in transcribe_json.get("results", {}).get("items", [])
        if it.get("type") == "pronunciation"
    ).strip()
    raw_full = (
        (transcripts[0].get("raw_transcript") if transcripts else "")
        or raw_items
        or full_text
    )
    results_lang = str(transcribe_json.get("results", {}).get("language_code") or "").split("-")[0]
    moment_lang = next((m.source_language for m in moments if getattr(m, "source_language", None) and m.source_language != "en"), "")
    script_lang = detect_script_language(raw_full)
    lang_code = str(
        (multimodal_extraction.source_language if multimodal_extraction and multimodal_extraction.source_language != "auto" else "")
        or transcribe_json.get("detected_language")
        or (script_lang if script_lang != "en" else "")
        or results_lang
        or moment_lang
        or "en"
    )
    lang_label = LANGUAGE_DISPLAY_NAMES.get(lang_code.lower(), lang_code)
    bilingual_full = convert_text_to_bilingual(raw_full or full_text, source_lang=lang_code)
    hinglish_transcript = bilingual_full["hinglish"] or full_text

    return VideoExtractionSummary(
        recipe_id=recipe_id,
        dish_name=dish_name,
        cuisine=cuisine,
        source_language=lang_label,
        detected_language=lang_label,
        hinglish_transcript=hinglish_transcript,
        original_transcript=raw_full or full_text,
        cooking_method=cooking_method,
        extraction_mode=extraction_mode,
        duration_ms=int(video_metadata.get("duration_ms", 0)),
        fps=float(video_metadata.get("fps", 0.0)),
        resolution=str(video_metadata.get("resolution", "unknown")),
        full_transcript=full_text,
        ingredients_mentioned=ingredients,
        utensils_mentioned=utensils,
        cooking_stages=stages,
        vague_phrases=vague_phrases,
        visual_cues=visual_cues,
        time_flame_cues=time_flame_cues,
        camera_blind_cues=camera_blind_cues,
    )


def lambda_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions DETECT_MOMENTS handler saving moments + VideoExtractionSummary."""
    recipe_id = event["recipe_id"]
    transcribe_json = event.get("transcript_json")
    if transcribe_json is None:
        import json
        from backend.shared.aws_clients import make_boto_client

        cfg = load_config()
        s3 = make_boto_client("s3", cfg)
        obj = s3.get_object(Bucket=cfg.s3_bucket, Key=event["transcript_key"])
        transcribe_json = json.loads(obj["Body"].read().decode("utf-8"))

    moments = detect_moments_from_transcript(recipe_id=recipe_id, transcribe_json=transcribe_json)
    active_store = get_store(store)
    recipe_doc = active_store.get_recipe(recipe_id) or {}
    vmeta = event.get("video_metadata") or recipe_doc.get("video_metadata") or {}
    if not moments:
        dur_ms = max(int(vmeta.get("duration_ms", 0) or 15000), 6000)
        spans = [(0, min(dur_ms, int(dur_ms * 0.33))), (int(dur_ms * 0.33), int(dur_ms * 0.66)), (int(dur_ms * 0.66), dur_ms)]
        for idx, (s_ms, e_ms) in enumerate(spans, start=1):
            moments.append(
                DetectedMoment(
                    moment_id=f"m_vis_{idx:03d}",
                    recipe_id=recipe_id,
                    start_ms=s_ms,
                    end_ms=max(e_ms, s_ms + 1500),
                    spoken_text=f"Visual cooking stage {idx}",
                    hinglish_phrase=f"Pan aur ingredients stage {idx}",
                    hinglish_text=f"Pan aur ingredients stage {idx}",
                    english_translation=f"Observe pan and ingredients at stage {idx}",
                    english_text=f"Observe pan and ingredients at stage {idx}",
                    source_language="auto",
                    detected_language="Visual Timeline",
                    ingredient_guess="active pan contents",
                    type="visual_cue",
                )
            )
    summary = build_extraction_summary(
        recipe_id=recipe_id,
        transcribe_json=transcribe_json,
        moments=moments,
        video_metadata=vmeta,
        filename=recipe_doc.get("video_key", "").split("/")[-1],
        user_title=recipe_doc.get("title", ""),
    )

    for m in moments:
        active_store.save_moment(m.model_dump())
    active_store.update_recipe(
        recipe_id,
        {"extraction_summary": summary.model_dump(), "title": summary.dish_name},
    )

    return {
        "recipe_id": recipe_id,
        "moments": [m.model_dump() for m in moments],
        "moments_count": len(moments),
        "extraction_summary": summary.model_dump(),
    }
