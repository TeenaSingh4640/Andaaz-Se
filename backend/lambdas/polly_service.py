"""Amazon Polly EN/HI recipe narration service with offline browser TTS fallback."""

from __future__ import annotations

from typing import Any

from backend.shared.aws_clients import make_boto_client
from backend.shared.config import AppConfig, load_config
from backend.shared.schemas import PublishedRecipe


def build_narration_script(recipe: PublishedRecipe, lang: str = "en") -> str:
    """Build a beginner-friendly spoken recipe script from grounded steps only."""
    if lang == "hi":
        lines = [f"{recipe.title}. {recipe.subtitle}."]
        for s in recipe.steps:
            dadi_line = f" Cook ne kaha: {s.hinglish_cue}." if s.hinglish_cue else ""
            note = f" Tip: {s.family_note}." if s.family_note else ""
            lines.append(f"Step {s.step_number}: {s.instruction}{dadi_line}{note}")
        return " ".join(lines)

    lines = [f"{recipe.title} — {recipe.subtitle}."]
    for s in recipe.steps:
        cue = f" Dadi said: {s.hinglish_cue}." if s.hinglish_cue else ""
        note = f" Family note: {s.family_note}." if s.family_note else ""
        lines.append(f"Step {s.step_number}: {s.instruction}{cue}{note}")
    return " ".join(lines)


def synthesize_recipe_audio(
    recipe: PublishedRecipe,
    lang: str = "en",
    config: AppConfig | None = None,
) -> dict[str, Any]:
    """Synthesize MP3 narration via Amazon Polly (Kajal/Aditi) or return browser TTS script offline."""
    cfg = config or load_config()
    lang_norm = "hi" if lang.lower().startswith("hi") else "en"
    script = build_narration_script(recipe, lang=lang_norm)

    if cfg.use_mock_llm:
        return {
            "recipe_id": recipe.recipe_id,
            "lang": lang_norm,
            "mode": "browser_tts",
            "voice": "Kajal (hi-IN)" if lang_norm == "hi" else "Kajal (en-IN)",
            "script": script,
            "audio_url": None,
        }

    polly = make_boto_client("polly", cfg)
    s3 = make_boto_client("s3", cfg)
    voice_id = "Kajal"
    language_code = "hi-IN" if lang_norm == "hi" else "en-IN"
    resp = polly.synthesize_speech(
        Text=script[:2900],
        OutputFormat="mp3",
        VoiceId=voice_id,
        Engine="neural",
        LanguageCode=language_code,
    )
    audio_bytes = resp["AudioStream"].read()
    key = f"recipes/{recipe.recipe_id}/audio_{lang_norm}.mp3"
    s3.put_object(
        Bucket=cfg.s3_bucket,
        Key=key,
        Body=audio_bytes,
        ContentType="audio/mpeg",
    )
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": cfg.s3_bucket, "Key": key},
        ExpiresIn=3600,
    )
    return {
        "recipe_id": recipe.recipe_id,
        "lang": lang_norm,
        "mode": "polly_s3",
        "voice": f"{voice_id} ({language_code})",
        "script": script,
        "audio_key": key,
        "audio_url": url,
    }
