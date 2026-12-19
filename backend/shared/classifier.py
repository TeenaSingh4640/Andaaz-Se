"""Automatic recipe classification into Sweet/Savory, Cooking Time buckets, and Folders."""

from __future__ import annotations

import re
from typing import Any, Literal

DishType = Literal["sweet", "savory"]
CookingTimeBucket = Literal[
    "Quick (Under 15 min)",
    "Medium (15-30 min)",
    "Slow Cook (30+ min)",
]

COOKING_TIME_BUCKETS: tuple[CookingTimeBucket, ...] = (
    "Quick (Under 15 min)",
    "Medium (15-30 min)",
    "Slow Cook (30+ min)",
)

SWEET_KEYWORDS = (
    "halwa",
    "gajar",
    "kheer",
    "gulab jamun",
    "ladoo",
    "laddu",
    "barfi",
    "burfi",
    "jalebi",
    "payasam",
    "rasmalai",
    "rasgulla",
    "peda",
    "mithai",
    "sheera",
    "suji",
    "sooji",
    "khoya",
    "mawa",
    "cheeni",
    "sugar",
    "jaggery",
    "gud",
    "chocolate",
    "hot chocolate",
    "cocoa",
    "cake",
    "brownie",
    "cookie",
    "pudding",
    "custard",
    "ice cream",
    "dessert",
    "sweet",
    "meetha",
    "caramel",
    "honey",
    "nutella",
    "condensed milk",
    "vanilla",
)

SAVORY_KEYWORDS = (
    "namak",
    "salt",
    "pyaaz",
    "onion",
    "garlic",
    "lehsun",
    "adrak",
    "ginger",
    "jeera",
    "cumin",
    "haldi",
    "turmeric",
    "mirch",
    "chilli",
    "masala",
    "tadka",
    "dal",
    "daal",
    "paneer",
    "bhurji",
    "bhaji",
    "pav",
    "pau",
    "aloo",
    "potato",
    "tamatar",
    "tomato",
    "saag",
    "sarson",
    "paratha",
    "roti",
    "chole",
    "chana",
    "rajma",
    "biryani",
    "pulao",
    "rice",
    "sabzi",
    "curry",
    "pasta",
    "pizza",
    "noodles",
    "soup",
    "omelette",
    "egg",
    "chicken",
    "mutton",
    "fish",
    "fry",
    "roast",
    "savory",
    "savoury",
    "spicy",
    "chatpata",
)

SLOW_DISH_KEYWORDS = (
    "halwa",
    "saag",
    "biryani",
    "rajma",
    "chole",
    "kheer",
    "nihari",
    "slow",
    "simmer",
    "kadhai",
    "dum",
)

QUICK_DISH_KEYWORDS = (
    "hot chocolate",
    "chocolate",
    "tadka",
    "bhurji",
    "omelette",
    "sandwich",
    "toast",
    "maggi",
    "noodles",
    "chai",
    "tea",
    "coffee",
    "shake",
    "smoothie",
    "salad",
    "quick",
    "instant",
    "easy",
)


def _bucket_for_minutes(minutes: int) -> CookingTimeBucket:
    if minutes <= 15:
        return "Quick (Under 15 min)"
    if minutes <= 30:
        return "Medium (15-30 min)"
    return "Slow Cook (30+ min)"


def _estimate_cook_minutes(
    combined_text: str,
    moments_count: int = 0,
    video_duration_ms: int = 0,
) -> int:
    # 1. Explicit minute mentions in transcript/title (e.g., "10 min", "25 minutes")
    min_matches = re.findall(r"\b(\d{1,3})\s*(?:min|mins|minute|minutes)\b", combined_text)
    if min_matches:
        total = sum(int(m) for m in min_matches[:4])
        if 1 <= total <= 240:
            return total

    # 2. Explicit hour mentions (e.g., "1 hour", "aadha ghanta")
    if "aadha ghanta" in combined_text or "half hour" in combined_text:
        return 30
    hr_matches = re.findall(r"\b(\d)\s*(?:hr|hrs|hour|hours|ghanta)\b", combined_text)
    if hr_matches:
        return max(30, min(180, int(hr_matches[0]) * 60))

    # 3. Dish/method heuristics
    if any(kw in combined_text for kw in QUICK_DISH_KEYWORDS):
        return 10
    if any(kw in combined_text for kw in SLOW_DISH_KEYWORDS):
        return 40

    # 4. Fallback based on detected cooking moments or video length
    if moments_count >= 6:
        return 25
    if moments_count >= 3:
        return 18
    if video_duration_ms > 90_000:
        return 25
    return 15


def classify_recipe(
    title: str = "",
    transcript: str = "",
    ingredients: list[str] | None = None,
    cooking_method: str = "",
    moments_count: int = 0,
    video_duration_ms: int = 0,
    existing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Classify a recipe into sweet/savory, cooking time bucket, and auto-folder."""
    if existing and existing.get("user_overridden"):
        return dict(existing)

    ing_text = " ".join(ingredients or [])
    combined = f"{title} {cooking_method} {ing_text} {transcript}".lower()

    sweet_hits = sum(1 for kw in SWEET_KEYWORDS if kw in combined)
    savory_hits = sum(1 for kw in SAVORY_KEYWORDS if kw in combined)
    dish_type: DishType = "sweet" if sweet_hits > savory_hits else "savory"

    est_minutes = _estimate_cook_minutes(
        combined,
        moments_count=moments_count,
        video_duration_ms=video_duration_ms,
    )
    time_bucket = _bucket_for_minutes(est_minutes)
    dish_label = "Sweet" if dish_type == "sweet" else "Savory"
    auto_folder = f"{dish_label} · {time_bucket}"

    return {
        "dish_type": dish_type,
        "cooking_time_bucket": time_bucket,
        "estimated_cook_minutes": est_minutes,
        "folder": auto_folder,
        "custom_folder": (existing or {}).get("custom_folder"),
        "user_overridden": False,
    }
