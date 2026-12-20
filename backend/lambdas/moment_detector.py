"""Stage A: Recipe-agnostic Hinglish moment detection, dish inference, and VideoExtractionSummary."""

from __future__ import annotations

import re
from typing import Any

from backend.shared.config import load_config
from backend.shared.schemas import DetectedMoment, MomentType, VideoExtractionSummary
from backend.shared.store import RecipeStore, get_store

QUANTITY_PHRASES = (
    "thoda sa",
    "bas itna sa",
    "bas itna",
    "ek mutthi",
    "ek katori",
    "chutki bhar",
    "andaaz se",
    "itna sa",
    "thoda aur",
    "aise",
    "aadha",
    "a little",
    "a pinch",
    "a handful",
    "a splash",
    "a drop",
    "a bit",
    "one spoon",
    "two spoons",
    "half cup",
    "one cup",
    "two cups",
    "cup",
    "cups",
    "tbsp",
    "tablespoon",
    "tablespoons",
    "tsp",
    "teaspoon",
    "teaspoons",
    "grams",
    "gram",
    "ml",
    "pinch",
    "handful",
    "spoon",
    "chamach",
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
    "melt",
    "whisk",
    "boil",
    "simmer",
    "heat",
    "chop",
    "slice",
    "grate",
    "blend",
    "fold",
    "sprinkle",
    "garnish",
    "serve",
    "put",
    "cook",
    "fry",
    "saute",
    "bake",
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
    "chocolate": "chocolate",
    "cocoa": "cocoa powder",
    "cream": "cream",
    "vanilla": "vanilla extract",
    "cinnamon": "cinnamon (dalchini)",
    "dalchini": "cinnamon (dalchini)",
    "honey": "honey",
    "coffee": "coffee",
    "tea": "tea",
    "chai": "tea (chai)",
    "water": "water (paani)",
    "paani": "water (paani)",
    "flour": "flour (maida/atta)",
    "maida": "refined flour (maida)",
    "atta": "whole wheat flour (atta)",
    "cornstarch": "cornstarch",
    "cornflour": "cornflour",
    "egg": "eggs",
    "eggs": "eggs",
    "anda": "eggs",
    "cheese": "cheese",
    "rice": "rice (chawal)",
    "chawal": "rice (chawal)",
    "chicken": "chicken",
    "bread": "bread",
    "pepper": "black pepper (kali mirch)",
    "vinegar": "vinegar",
    "pasta": "pasta",
    "noodles": "noodles",
    "oats": "oats",
    "yogurt": "yogurt (dahi)",
    "dahi": "yogurt (dahi)",
    "curd": "yogurt (dahi)",
    "coconut": "coconut (nariyal)",
    "nariyal": "coconut (nariyal)",
    "cardamom": "cardamom (elaichi)",
    "nutmeg": "nutmeg (jaiphal)",
    "caramel": "caramel",
    "jaggery": "jaggery (gud)",
    "gud": "jaggery (gud)",
    "suji": "semolina (suji)",
    "sooji": "semolina (suji)",
    "besan": "gram flour (besan)",
    "mint": "mint (pudina)",
    "pudina": "mint (pudina)",
    "spinach": "spinach (palak)",
    "palak": "spinach (palak)",
    "mushroom": "mushrooms",
    "corn": "corn",
    "kadhai": "kadhai mixture",
}

UTENSIL_KEYWORDS = (
    "tawa",
    "masher",
    "cooker",
    "kadhai",
    "pan",
    "katori",
    "chamcha",
    "chamach",
    "parat",
    "kalchi",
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


def _guess_ingredient(window_text: str, focus_text: str | None = None) -> str:
    for candidate in ([focus_text] if focus_text else []) + [window_text]:
        lower = candidate.lower()
        for kw, canonical in INGREDIENT_KEYWORDS.items():
            if re.search(rf"\b{re.escape(kw)}\b", lower):
                return canonical
    # Dynamic fallback: extract noun phrase right after add/pour/melt/mix/dalo
    m = re.search(
        r"\b(?:add|pour|melt|put|sprinkle|whisk|mix)\s+(?:some|the|a|an)?\s*([a-z]{3,20}(?:\s+[a-z]{3,20})?)",
        window_text.lower(),
    )
    if m:
        candidate_noun = m.group(1).strip()
        stop = {"this", "that", "into", "until", "well", "slowly", "together", "more"}
        words = [w for w in candidate_noun.split() if w not in stop]
        if words:
            return " ".join(words)
    return "pan mixture"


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
) -> VideoExtractionSummary:
    """Construct Stage A structured VideoExtractionSummary with dynamic dish & method detection."""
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

    utensils = [u for u in UTENSIL_KEYWORDS if re.search(rf"\b{re.escape(u)}\b", lower)]

    stages: list[str] = []
    if "makkhan" in lower or "butter" in lower or "ghee" in lower or "tel" in lower:
        stages.append("Heat butter / ghee / oil")
    if "jeera" in lower or "tadka" in lower:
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
    if "dal" in lower or "paneer" in lower or "sarson" in lower:
        stages.append("Simmer & fold primary base")
    if "doodh" in lower or "milk" in lower:
        stages.append("Simmer in milk")
    if "cheeni" in lower or "sugar" in lower or "namak" in lower or "salt" in lower:
        stages.append("Season & balance flavour")
    if "khoya" in lower or "mawa" in lower or "elaichi" in lower or "dhania" in lower or "nimbu" in lower:
        stages.append("Finish with aromatics & garnish")
    if not stages:
        stages.append("Prep & cook ingredients in pan")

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
        cooking_method=cooking_method,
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
    video_meta = event.get("video_metadata") or recipe_doc.get("video_metadata") or {}
    video_key = event.get("video_key") or recipe_doc.get("video_key", "")
    if not moments:
        dur = max(int(video_meta.get("duration_ms", 0)), 3000)
        num_slices = max(4, min(8, dur // 10_000 or 4))
        step = dur // num_slices
        full_t = (transcribe_json.get("results", {}).get("transcripts") or [{}])[0].get("transcript", "")
        moments = [
            DetectedMoment(
                moment_id=f"m_{i + 1:03d}",
                recipe_id=recipe_id,
                start_ms=i * step,
                end_ms=dur if i == num_slices - 1 else (i + 1) * step,
                spoken_text=full_t[:90] or f"Cooking stage {i + 1}",
                ingredient_guess="pan mixture",
                type="action" if i == 0 else ("visual_cue" if i == num_slices - 1 else "quantity"),  # type: ignore[arg-type]
            )
            for i in range(num_slices)
        ]
    summary = build_extraction_summary(
        recipe_id=recipe_id,
        transcribe_json=transcribe_json,
        moments=moments,
        video_metadata=video_meta,
        filename=video_key.split("/")[-1],
        user_title=recipe_doc.get("title", ""),
    )

    for m in moments:
        active_store.save_moment(m.model_dump())
    active_store.update_recipe(
        recipe_id,
        {
            "status": "ANALYZING",
            "extraction_summary": summary.model_dump(),
            "title": summary.dish_name,
        },
    )

    cfg = load_config()
    manifest_key = f"recipes/{recipe_id}/moments_manifest.json"
    manifest_items = [
        {
            "recipe_id": recipe_id,
            "video_key": video_key,
            "video_metadata": video_meta,
            "moment": m.model_dump(),
        }
        for m in moments
    ]
    try:
        import json
        from backend.shared.aws_clients import make_boto_client

        s3 = make_boto_client("s3", cfg)
        s3.put_object(
            Bucket=cfg.s3_bucket,
            Key=manifest_key,
            Body=json.dumps(manifest_items, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )
    except Exception:
        if not cfg.use_mock_llm:
            raise

    return {
        "recipe_id": recipe_id,
        "manifest_bucket": cfg.s3_bucket,
        "manifest_key": manifest_key,
        "moments": [m.model_dump() for m in moments],
        "moments_count": len(moments),
        "extraction_summary": summary.model_dump(),
    }
