"""Stage A: Recipe-agnostic Hinglish moment detection, dish inference, and VideoExtractionSummary."""

from __future__ import annotations

import re
from typing import Any

from backend.shared.config import load_config
from backend.shared.schemas import (
    DetectedMoment,
    MomentType,
    OpenEndedRecipeExtraction,
    VideoExtractionSummary,
)
from backend.shared.store import RecipeStore, get_store

QUANTITY_PHRASES = (
    "thoda sa",
    "bas itna sa",
    "bas itna",
    "ek mutthi",
    "ek katori",
    "ek chamach",
    "ek cup",
    "chutki bhar",
    "andaaz se",
    "itna sa",
    "thoda aur",
    "aise",
    "a little",
    "little bit",
    "a pinch",
    "pinch of",
    "a handful",
    "handful of",
    "a splash",
    "splash of",
    "drizzle of",
    "half cup",
    "one cup",
    "one spoon",
    "two spoons",
    "one ladle",
)

CUE_PHRASES = (
    "jab tak",
    "ho jaye",
    "rang badal jaye",
    "golden brown",
    "khushboo aaye",
    "ghee alag ho jaye",
    "tel alag ho jaye",
    "sukh jaye",
    "aise na dikhe",
    "tak bhuno",
    "until soft",
    "until golden",
    "oil separates",
)

TIME_PHRASES = (
    "10 minute",
    "5 minute",
    "minute",
    "minutes",
    "thodi der",
    "dheemi aanch",
    "tej aanch",
    "low flame",
    "medium flame",
)

ACTION_VERBS = (
    "dalo",
    "daal do",
    "milao",
    "bhuno",
    "pakao",
    "mash",
    "mash karo",
    "seko",
    "tadka",
    "mix",
    "stir",
    "roast",
    "add",
    "pour",
    "drizzle",
    "sprinkle",
    "simmer",
    "boil",
    "toss",
    "spread",
    "fold",
    "whisk",
    "saute",
    "fry",
    "temper",
    "garnish",
)

CAMERA_BLIND_MARKERS = (
    "khushboo",
    "mehak",
    "aroma",
    "smell",
    "taste",
    "chakh",
    "meetha check",
    "aanch mehsoos",
)

INGREDIENT_KEYWORDS = {
    "pav": "pav (bread rolls)",
    "pau": "pav (bread rolls)",
    "bhaji": "bhaji vegetables",
    "makkhan": "butter (makkhan)",
    "butter": "butter (makkhan)",
    "tamatar": "tamatar (tomatoes)",
    "tomato": "tamatar (tomatoes)",
    "aloo": "aloo (potatoes)",
    "potato": "aloo (potatoes)",
    "matar": "matar (green peas)",
    "peas": "matar (green peas)",
    "shimla": "shimla mirch (capsicum)",
    "capsicum": "shimla mirch (capsicum)",
    "masala": "masala blend",
    "adrak": "adrak-lahsun (ginger-garlic)",
    "lahsun": "lahsun (garlic)",
    "ginger": "adrak (ginger)",
    "garlic": "lahsun (garlic)",
    "nimbu": "nimbu (lemon)",
    "lemon": "nimbu (lemon)",
    "pyaaz": "pyaaz (onions)",
    "onion": "pyaaz (onions)",
    "namak": "namak (salt)",
    "salt": "namak (salt)",
    "haldi": "haldi (turmeric)",
    "mirch": "mirch (chilli)",
    "jeera": "jeera (cumin)",
    "dhania": "dhania (coriander)",
    "paneer": "paneer",
    "dal": "dal (lentils)",
    "sarson": "sarson (mustard greens)",
    "tel": "tel (cooking oil)",
    "oil": "tel (cooking oil)",
    "gajar": "gajar (carrots)",
    "carrot": "gajar (carrots)",
    "khoya": "khoya (mawa)",
    "mawa": "khoya (mawa)",
    "elaichi": "elaichi (cardamom)",
    "ghee": "ghee",
    "doodh": "milk (doodh)",
    "milk": "milk (doodh)",
    "cheeni": "sugar (cheeni)",
    "sugar": "sugar (cheeni)",
    "pista": "pistachios (pista)",
    "badam": "almonds (badam)",
    "kishmish": "raisins (kishmish)",
    "kaju": "cashews (kaju)",
    "kadhai": "kadhai mixture",
}

UTENSIL_KEYWORDS = (
    "tawa",
    "dosa tawa",
    "masher",
    "cooker",
    "pressure cooker",
    "kadhai",
    "handi",
    "wok",
    "skillet",
    "saucepan",
    "pan",
    "pot",
    "katori",
    "chamcha",
    "chamach",
    "parat",
    "kalchi",
    "ladle",
    "whisk",
    "spatula",
    "colander",
    "bowl",
    "spoon",
    "kaddukas",
)

DISH_PATTERNS: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("pav", "pau", "bhaji", "bhajji", "masher"),
        "Pav Bhaji",
        "Boiled vegetables mashed on a buttered tawa with onions, tomatoes & pav bhaji masala, served with toasted pav",
    ),
    (
        ("gajar", "halwa", "khoya", "mawa"),
        "Gajar Ka Halwa",
        "Grated carrots roasted in ghee, simmered in milk, and finished with khoya & cardamom",
    ),
    (
        ("dal", "tadka", "jeera"),
        "Dal Tadka",
        "Simmered lentils tempered with sizzling ghee, cumin, onions, tomatoes & spices",
    ),
    (
        ("paneer", "bhurji"),
        "Paneer Bhurji",
        "Crumbled paneer sautéed with onions, tomatoes, turmeric & green chillies",
    ),
    (
        ("sarson", "saag", "makki"),
        "Sarson Ka Saag",
        "Slow-simmered mustard greens finished with ginger-garlic & ghee tempering",
    ),
    (
        ("aloo", "paratha"),
        "Aloo Paratha",
        "Spiced mashed potato stuffed into whole-wheat flatbread and roasted on a tawa",
    ),
    (
        ("chole", "chana"),
        "Punjabi Chole",
        "Spiced chickpea curry simmered with onion-tomato masala & aromatic tempering",
    ),
]


def infer_dish_name_and_method(
    full_text: str,
    filename: str = "",
    user_title: str = "",
    ingredients: list[str] | None = None,
) -> tuple[str, str]:
    """Infer what dish is being cooked and how from speech + filename + title + ingredients."""
    clean_file = re.sub(r"[_\-.]+", " ", filename.rsplit(".", 1)[0]).strip()
    combined = f"{user_title} {clean_file} {full_text}".lower()

    # Check explicit Pav/Pau Bhaji aliases (e.g. "pau bajji", "pav bhaji", "pao bhaji")
    if re.search(r"\b(pav|pau|pao)\s*(bhaji|bhajji|bajji|baji)\b", combined) or (
        "bhaji" in combined and ("tawa" in combined or "mash" in combined or "butter" in combined or "makkhan" in combined)
    ):
        return (
            "Pav Bhaji",
            "Spiced vegetables mashed on a buttered tawa with onions, tomatoes & masala, served with toasted pav",
        )

    best_dish: tuple[int, str, str] | None = None
    for keywords, dish_name, method in DISH_PATTERNS:
        hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", combined))
        if hits > 0 and (best_dish is None or hits > best_dish[0]):
            best_dish = (hits, dish_name, method)

    if best_dish is not None:
        return best_dish[1], best_dish[2]

    # If the user gave a specific custom title (not generic default), preserve it
    generic_titles = {"", "dadi's winter recipe", "home cooking recipe", "dadi's recipe"}
    if user_title.strip().lower() not in generic_titles:
        ing_preview = ", ".join((ingredients or [])[:4]) or "home-style ingredients"
        return user_title.strip(), f"Cooked in pan/tawa using {ing_preview}"

    if clean_file and not re.match(r"^(video|vid|img|clip|dadi|cooking|recipe)\d*$", clean_file.lower()):
        pretty = clean_file.title()
        ing_preview = ", ".join((ingredients or [])[:4]) or "detected ingredients"
        return pretty, f"Prepared using {ing_preview}"

    if ingredients:
        lead = ingredients[0].split("(")[0].strip().title()
        return f"Home-Style {lead} Dish", f"Cooked with {', '.join(ingredients[:4])}"

    return "Home-Style Cooking Recipe", "Prepared from uploaded cooking video"


def extract_word_tokens(transcribe_json: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract ordered pronunciation words with millisecond timestamps from Transcribe/Whisper JSON."""
    items = transcribe_json.get("results", {}).get("items", [])
    words: list[dict[str, Any]] = []
    for item in items:
        if item.get("type") != "pronunciation":
            continue
        alts = item.get("alternatives") or []
        content = alts[0].get("content", "") if alts else ""
        conf = float(alts[0].get("confidence", "1.0")) if alts else 0.0
        start_s = float(item["start_time"]) if "start_time" in item else None
        end_s = float(item["end_time"]) if "end_time" in item else None
        if not content or start_s is None or end_s is None:
            continue
        words.append(
            {
                "word": content,
                "lower": content.lower(),
                "start_ms": int(round(start_s * 1000)),
                "end_ms": int(round(end_s * 1000)),
                "confidence": conf,
            }
        )
    return words


NON_INGREDIENT_STOPWORDS = {
    "thoda", "sa", "ek", "mutthi", "chutki", "bhar", "bas", "itna", "andaaz", "se",
    "dalo", "daal", "do", "milao", "bhuno", "pakao", "karo", "seko", "aur",
    "jab", "tak", "ho", "jaye", "aise", "na", "ab", "yahan", "yeh", "mein", "me",
    "ke", "ka", "ki", "ko", "the", "a", "an", "some", "little", "bit", "of", "in",
    "into", "to", "until", "is", "are", "add", "pour", "mix", "stir", "roast",
    "boil", "simmer", "toss", "spread", "fold", "whisk", "drizzle", "sprinkle",
    "garnish", "fry", "saute", "pan", "tawa", "kadhai", "bowl", "spoon", "ladle",
    "cup", "katori", "minute", "minutes", "der", "flame", "heat", "dheemi", "tej",
    "aanch", "golden", "brown", "soft", "ready", "now", "then", "well", "slowly",
}


def _extract_open_ended_noun_phrase(text: str) -> str | None:
    """Extract an unlisted ingredient noun phrase (e.g. 'dosa batter', 'parmesan', 'curry leaves')."""
    tokens = re.findall(r"[a-zA-Z]+(?:-[a-zA-Z]+)?", text.lower())
    filtered: list[str] = []
    for tok in tokens:
        if tok in NON_INGREDIENT_STOPWORDS or len(tok) <= 2:
            if filtered:
                break
            continue
        filtered.append(tok)
        if len(filtered) >= 2:
            break
    if filtered:
        return " ".join(filtered)
    return None


def _guess_ingredient(window_text: str, focus_text: str | None = None) -> str:
    for candidate in ([focus_text] if focus_text else []) + [window_text]:
        lower = candidate.lower()
        for kw, canonical in INGREDIENT_KEYWORDS.items():
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                return canonical
    # Open-ended noun extraction when not present in pre-listed dictionary
    for candidate in ([focus_text] if focus_text else []) + [window_text]:
        open_guess = _extract_open_ended_noun_phrase(candidate)
        if open_guess:
            return open_guess
    return "pan mixture"


def merge_open_ended_moments(
    recipe_id: str,
    rule_moments: list[DetectedMoment],
    multimodal_extraction: OpenEndedRecipeExtraction | None,
    duration_ms: int = 0,
) -> list[DetectedMoment]:
    """Merge regex-detected transcript moments with open-ended visual/text moments from Bedrock."""
    merged = list(rule_moments)
    if multimodal_extraction is None or not multimodal_extraction.open_ended_moments:
        return merged

    next_num = len(merged) + 1
    max_ms = max(duration_ms, 10_000)
    for cand in multimodal_extraction.open_ended_moments:
        t_ms = int(round(cand.approx_timestamp_s * 1000))
        t_ms = min(max(0, t_ms), max(0, max_ms - 1000))
        # Avoid duplicate moments within +-3s of an existing moment on same ingredient
        if any(
            abs(m.start_ms - t_ms) <= 3000
            and (cand.ingredient.lower() in m.ingredient_guess.lower() or m.ingredient_guess == cand.ingredient)
            for m in merged
        ):
            continue
        is_blind, blind_reason = _classify_camera_blind(cand.spoken_or_visual_cue)
        merged.append(
            DetectedMoment(
                moment_id=f"m_{next_num:03d}",
                recipe_id=recipe_id,
                start_ms=t_ms,
                end_ms=min(max_ms, t_ms + 3000),
                spoken_text=cand.spoken_or_visual_cue,
                matched_phrase=cand.utensil or "visual+speech",
                ingredient_guess=cand.ingredient,
                type=cand.moment_type,
                is_camera_blind=is_blind,
                camera_blind_reason=blind_reason,
            )
        )
        next_num += 1
    merged.sort(key=lambda m: m.start_ms)
    return merged


def _classify_camera_blind(window_text: str) -> tuple[bool, str | None]:
    lower = window_text.lower()
    for marker in CAMERA_BLIND_MARKERS:
        if marker in lower:
            return True, f"Sensory cue '{marker}' cannot be verified from video frames alone"
    return False, None


def detect_moments_from_transcript(
    recipe_id: str,
    transcribe_json: dict[str, Any],
    context_words: int = 4,
) -> list[DetectedMoment]:
    """Scan word-level Hinglish/English transcript for quantity, visual cue, time, and action moments."""
    words = extract_word_tokens(transcribe_json)
    if not words:
        return []

    raw_hits: list[dict[str, Any]] = []

    for idx in range(len(words)):
        max_span = min(5, len(words) - idx)
        matched_phrase: str | None = None
        matched_type: MomentType | None = None
        span_len = 1

        for length in range(max_span, 0, -1):
            phrase = " ".join(w["lower"] for w in words[idx : idx + length])
            if phrase in QUANTITY_PHRASES:
                matched_phrase, matched_type, span_len = phrase, "quantity", length
                break
            if phrase in CUE_PHRASES:
                matched_phrase, matched_type, span_len = phrase, "visual_cue", length
                break
            if phrase in TIME_PHRASES:
                matched_phrase, matched_type, span_len = phrase, "time", length
                break
            if phrase in ACTION_VERBS:
                matched_phrase, matched_type, span_len = phrase, "action", length
                break

        if not matched_phrase or not matched_type:
            continue

        win_start = max(0, idx - context_words)
        win_end = min(len(words), idx + span_len + context_words)
        snippet = " ".join(w["word"] for w in words[win_start:win_end])
        start_ms = words[win_start]["start_ms"]
        end_ms = words[win_end - 1]["end_ms"]
        focus_end = min(len(words), idx + span_len + 2)
        focus_snippet = " ".join(w["word"] for w in words[idx:focus_end])

        raw_hits.append(
            {
                "start_ms": start_ms,
                "end_ms": end_ms,
                "spoken_text": snippet,
                "focus_text": focus_snippet,
                "matched_phrase": matched_phrase,
                "type": matched_type,
                "hit_center_ms": words[idx]["start_ms"],
            }
        )

    priority = {"quantity": 4, "visual_cue": 3, "time": 2, "action": 1}
    merged: list[dict[str, Any]] = []
    for hit in raw_hits:
        if merged and abs(hit["hit_center_ms"] - merged[-1]["hit_center_ms"]) <= 2000:
            prev = merged[-1]
            if priority[hit["type"]] > priority[prev["type"]]:
                merged[-1] = {
                    **hit,
                    "start_ms": min(prev["start_ms"], hit["start_ms"]),
                    "end_ms": max(prev["end_ms"], hit["end_ms"]),
                }
            else:
                prev["end_ms"] = max(prev["end_ms"], hit["end_ms"])
        else:
            merged.append(hit)

    moments: list[DetectedMoment] = []
    for idx, m in enumerate(merged, start=1):
        is_blind, blind_reason = _classify_camera_blind(m["spoken_text"])
        moments.append(
            DetectedMoment(
                moment_id=f"m_{idx:03d}",
                recipe_id=recipe_id,
                start_ms=m["start_ms"],
                end_ms=m["end_ms"],
                spoken_text=m["spoken_text"],
                matched_phrase=m.get("matched_phrase"),
                ingredient_guess=_guess_ingredient(m["spoken_text"], m.get("focus_text")),
                type=m["type"],
                is_camera_blind=is_blind,
                camera_blind_reason=blind_reason,
            )
        )
    return moments


def build_extraction_summary(
    recipe_id: str,
    transcribe_json: dict[str, Any],
    moments: list[DetectedMoment],
    video_metadata: dict[str, Any] | None = None,
    filename: str = "",
    user_title: str = "",
    multimodal_extraction: OpenEndedRecipeExtraction | None = None,
) -> VideoExtractionSummary:
    """Construct Stage A structured VideoExtractionSummary with open-ended dish & method detection."""
    video_metadata = video_metadata or {}
    transcripts = transcribe_json.get("results", {}).get("transcripts", [])
    full_text = transcripts[0].get("transcript", "") if transcripts else ""
    if not full_text:
        full_text = " ".join(w["word"] for w in extract_word_tokens(transcribe_json))
    lower = full_text.lower()

    ingredients: list[str] = []
    for kw, canonical in INGREDIENT_KEYWORDS.items():
        if kw not in {"kadhai"} and re.search(rf"\b{re.escape(kw)}\b", lower) and canonical not in ingredients:
            ingredients.append(canonical)
    # Include open-ended moment ingredients not in static table
    for m in moments:
        g = m.ingredient_guess.strip()
        if g and g != "pan mixture" and g not in ingredients:
            ingredients.append(g)

    utensils = [u for u in UTENSIL_KEYWORDS if re.search(rf"\b{re.escape(u)}\b", lower)]

    stages: list[str] = []
    if "makkhan" in lower or "butter" in lower or "ghee" in lower or "tel" in lower or "oil" in lower:
        stages.append("Heat butter / ghee / oil")
    if "jeera" in lower or "tadka" in lower or "temper" in lower:
        stages.append("Temper spices (tadka)")
    if "pyaaz" in lower or "onion" in lower:
        stages.append("Sauté onions until golden")
    if "tamatar" in lower or "tomato" in lower or "shimla" in lower:
        stages.append("Cook tomatoes & veggies")
    if "aloo" in lower or "matar" in lower or "bhaji" in lower or "mash" in lower:
        stages.append("Mash bhaji & simmer with masala")
    if "pav" in lower or "pau" in lower or "seko" in lower:
        stages.append("Toast buttered pav on tawa")
    if "gajar" in lower or "carrot" in lower:
        stages.append("Roast grated carrots (bhunna)")
    if "dal" in lower or "paneer" in lower or "sarson" in lower or "simmer" in lower or "boil" in lower:
        stages.append("Simmer & fold primary base")
    if "doodh" in lower or "milk" in lower:
        stages.append("Simmer in milk")
    if "cheeni" in lower or "sugar" in lower or "namak" in lower or "salt" in lower or "season" in lower:
        stages.append("Season & balance flavour")
    if "khoya" in lower or "mawa" in lower or "elaichi" in lower or "dhania" in lower or "nimbu" in lower or "garnish" in lower:
        stages.append("Finish with aromatics & garnish")
    if not stages:
        stages.append("Prep & cook ingredients in pan")

    cuisine = "Indian / Hinglish Home Cooking"
    extraction_mode = "hybrid_cv_rule"

    if multimodal_extraction is not None:
        dish_name = multimodal_extraction.dish_name
        cuisine = multimodal_extraction.cuisine or cuisine
        cooking_method = multimodal_extraction.cooking_method
        extraction_mode = "bedrock_multimodal"
        for ing in multimodal_extraction.ingredients:
            if ing and ing not in ingredients:
                ingredients.append(ing)
        for ut in multimodal_extraction.utensils:
            if ut and ut not in utensils:
                utensils.append(ut)
        if multimodal_extraction.cooking_stages:
            stages = list(multimodal_extraction.cooking_stages)
    else:
        dish_name, cooking_method = infer_dish_name_and_method(
            full_text=full_text,
            filename=filename,
            user_title=user_title,
            ingredients=ingredients,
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
        if m.type == "time" or any(t in m.spoken_text.lower() for t in TIME_PHRASES)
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

    return VideoExtractionSummary(
        recipe_id=recipe_id,
        dish_name=dish_name,
        cuisine=cuisine,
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
    summary = build_extraction_summary(
        recipe_id=recipe_id,
        transcribe_json=transcribe_json,
        moments=moments,
        video_metadata=event.get("video_metadata") or recipe_doc.get("video_metadata"),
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
