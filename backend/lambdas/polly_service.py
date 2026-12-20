"""Amazon Polly bilingual Hinglish/English SSML narration with Kajal/Aditi & S3 MP3 caching."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from botocore.exceptions import BotoCoreError, ClientError, NoCredentialsError

LOCAL_AUDIO_CACHE_ROOT = Path(__file__).resolve().parents[2] / ".local_media" / "recipes"

from backend.shared.aws_clients import make_boto_client
from backend.shared.config import AppConfig, load_config
from backend.shared.schemas import PublishedRecipe, RecipeStep


def _normalize_audio_lang(lang: str) -> tuple[str, bool]:
    """Return canonical API lang string and whether Hindi/Hinglish voice pronunciation applies."""
    low = (lang or "hinglish").strip().lower()
    if low == "hinglish":
        return "hinglish", True
    if low.startswith("hi"):
        return "hi", True
    if low == "english":
        return "english", False
    return "en", False


def _ssml_rate_attr(speed: float) -> str:
    clamped = max(0.75, min(1.5, float(speed or 1.0)))
    return f"{int(round(clamped * 100))}%"


def _wrap_ssml(inner_xml: str, speed: float = 1.0) -> str:
    rate = _ssml_rate_attr(speed)
    return f"<speak><prosody rate=\"{rate}\">{inner_xml}</prosody></speak>"


def humanize_hinglish_for_voice(text: str) -> str:
    """Convert dry units/dashes (e.g. '0.2–1.0 tbsp', '35–48 g') into warm conversational Hinglish speech."""
    if not text:
        return ""
    out = text.strip()
    # Replace range dashes or 'to' between numbers with conversational Hindi 'se'
    out = re.sub(r"(\d+(?:\.\d+)?)\s*(?:[–—-]|\bto\b)\s*(\d+(?:\.\d+)?)", r"\1 se \2", out)
    # Approximate signs -> lagbhag
    out = re.sub(r"[~≈]\s*", "lagbhag ", out)
    out = re.sub(r"\bapprox\.?\b", "lagbhag", out, flags=re.IGNORECASE)
    # Replace English measurement abbreviations with natural Indian kitchen Hinglish words
    out = re.sub(r"\btbsp\b\.?|\btablespoons?\b", "bada chamach", out, flags=re.IGNORECASE)
    out = re.sub(r"\btsp\b\.?|\bteaspoons?\b", "chota chamach", out, flags=re.IGNORECASE)
    out = re.sub(r"(\d+(?:\.\d+)?)\s*g\b", r"\1 gram", out)
    out = re.sub(r"\bpinches?\b", "chutki", out, flags=re.IGNORECASE)
    out = re.sub(r"\bhandfuls?\b", "mutthi", out, flags=re.IGNORECASE)
    # Warm culinary phrasing substitutions
    out = re.sub(r"\bLook for this:\s*", "Dhyan se dekhiye: ", out, flags=re.IGNORECASE)
    out = re.sub(r"\bmeasured visually against\b", "ka andaza liya gaya", out, flags=re.IGNORECASE)
    out = re.sub(r"\bvisually measured\b", "video se andaza liya gaya", out, flags=re.IGNORECASE)
    out = re.sub(r"\s*\(([^)]+)\)", r", \1", out)
    out = re.sub(r"\s{2,}", " ", out)
    return out.strip()


def build_narration_script(recipe: PublishedRecipe, lang: str = "en") -> str:
    """Build a beginner-friendly spoken recipe script from grounded steps only."""
    _, use_hinglish = _normalize_audio_lang(lang)
    if use_hinglish:
        lines = [
            f"Namaste! Chaliye banate hain {recipe.title}. {humanize_hinglish_for_voice(recipe.subtitle)}."
        ]
        for s in recipe.steps:
            spoken_step = humanize_hinglish_for_voice(
                s.hinglish_instruction or s.hinglish_text or s.instruction
            )
            dadi_line = (
                f" Cook ne kaha: {humanize_hinglish_for_voice(s.hinglish_cue)}."
                if s.hinglish_cue
                else ""
            )
            cue_line = (
                f" Dhyan se dekhiye: {humanize_hinglish_for_voice(s.visual_cue_description)}."
                if s.visual_cue_description
                else ""
            )
            note = (
                f" Dadi ka khaas tip: {humanize_hinglish_for_voice(s.family_note)}."
                if s.family_note
                else ""
            )
            lines.append(f"Step {s.step_number}, {spoken_step}{dadi_line}{cue_line}{note}")
        return " ".join(lines)

    lines = [f"{recipe.title} — {recipe.subtitle}."]
    for s in recipe.steps:
        cue = f" Dadi said: {s.hinglish_cue}." if s.hinglish_cue else ""
        note = f" Family note: {s.family_note}." if s.family_note else ""
        lines.append(f"Step {s.step_number}: {s.instruction}{cue}{note}")
    return " ".join(lines)


def build_recipe_ssml(recipe: PublishedRecipe, lang: str = "hinglish", speed: float = 1.0) -> str:
    """Build natural kitchen-paced SSML for the full recipe."""
    _, use_hinglish = _normalize_audio_lang(lang)
    if use_hinglish:
        parts: list[str] = [
            f"Namaste! Aaj hum bana rahe hain {xml_escape(recipe.title)}. "
            f"<break time=\"350ms\"/> {xml_escape(humanize_hinglish_for_voice(recipe.subtitle))}."
        ]
    else:
        parts = [
            f"{xml_escape(recipe.title)}. <break time=\"300ms\"/> {xml_escape(recipe.subtitle)}."
        ]
    for s in recipe.steps:
        parts.append("<break time=\"450ms\"/>")
        step_body = (
            humanize_hinglish_for_voice(s.hinglish_instruction or s.hinglish_text or s.instruction)
            if use_hinglish
            else s.instruction
        )
        step_intro = (
            f"Step {s.step_number}, {xml_escape(humanize_hinglish_for_voice(s.title))}."
            if use_hinglish
            else f"Step {s.step_number}: {xml_escape(s.title)}."
        )
        line = f"{step_intro} <break time=\"300ms\"/> {xml_escape(step_body)}"
        if s.visual_cue_description:
            prefix = "Look for this" if not use_hinglish else "Dhyan se dekhiye"
            cue_txt = (
                humanize_hinglish_for_voice(s.visual_cue_description)
                if use_hinglish
                else s.visual_cue_description
            )
            line += f" <break time=\"300ms\"/> {prefix}: {xml_escape(cue_txt)}."
        if s.family_note:
            note_txt = humanize_hinglish_for_voice(s.family_note) if use_hinglish else s.family_note
            line += f" <break time=\"250ms\"/> Dadi ka khaas tip: {xml_escape(note_txt)}."
        parts.append(line)
    return _wrap_ssml(" ".join(parts), speed=speed)


def build_overview_ssml_and_script(
    recipe: PublishedRecipe,
    lang: str = "hinglish",
    speed: float = 1.0,
) -> tuple[str, str]:
    """Build Hinglish/English overview + calibrated ingredients summary script and SSML."""
    _, use_hinglish = _normalize_audio_lang(lang)
    ing_phrases_plain: list[str] = []
    ing_phrases_ssml: list[str] = []
    for ing in recipe.ingredients:
        q = ing.quantity
        if use_hinglish:
            unit_spoken = humanize_hinglish_for_voice(q.unit)
            qty_text = (
                f"{q.min:g} se {q.max:g} {unit_spoken}"
                if q.min != q.max
                else f"{q.min:g} {unit_spoken}"
            )
            equiv = (
                f", lagbhag {humanize_hinglish_for_voice(q.approx_household_equivalent)}"
                if q.approx_household_equivalent
                else ""
            )
        else:
            qty_text = f"{q.min:g} to {q.max:g} {q.unit}" if q.min != q.max else f"{q.min:g} {q.unit}"
            equiv = f", approx {q.approx_household_equivalent}" if q.approx_household_equivalent else ""
        ing_phrases_plain.append(f"{ing.name}: {qty_text}{equiv}")
        ing_phrases_ssml.append(
            f"{xml_escape(ing.name)}, {xml_escape(qty_text)}{xml_escape(equiv)}. <break time=\"300ms\"/>"
        )

    if use_hinglish:
        intro_plain = (
            f"Namaste! Chaliye {recipe.title} ki samagri note kar lijiye ({len(recipe.ingredients)} items): "
            + "; ".join(ing_phrases_plain)
        )
        intro_ssml = (
            f"Namaste! Chaliye {xml_escape(recipe.title)} ki samagri note kar lijiye. <break time=\"400ms\"/> "
            + " ".join(ing_phrases_ssml)
        )
    else:
        intro_plain = (
            f"Calibrated ingredients for {recipe.title} ({len(recipe.ingredients)} items): "
            + "; ".join(ing_phrases_plain)
        )
        intro_ssml = (
            f"Calibrated ingredients for {xml_escape(recipe.title)}. <break time=\"350ms\"/> "
            + " ".join(ing_phrases_ssml)
        )
    return _wrap_ssml(intro_ssml, speed=speed), intro_plain


def build_step_ssml_and_script(
    step: RecipeStep,
    lang: str = "hinglish",
    speed: float = 1.0,
) -> tuple[str, str]:
    """Build Hinglish/English step narration SSML + plain script including visual cues."""
    _, use_hinglish = _normalize_audio_lang(lang)
    raw_body = (
        (step.hinglish_instruction or step.hinglish_text or step.instruction)
        if use_hinglish
        else step.instruction
    )
    body = humanize_hinglish_for_voice(raw_body) if use_hinglish else raw_body
    title_spoken = humanize_hinglish_for_voice(step.title) if use_hinglish else step.title
    cue_desc = (
        humanize_hinglish_for_voice(step.visual_cue_description)
        if (use_hinglish and step.visual_cue_description)
        else step.visual_cue_description
    )
    cue_prefix = "Dhyan se dekhiye" if use_hinglish else "Look for this"
    header = (
        f"Step {step.step_number}: chaliye {title_spoken} karte hain."
        if use_hinglish
        else f"Step {step.step_number}: {title_spoken}."
    )
    plain_parts = [header, body]
    ssml_parts = [
        xml_escape(header),
        "<break time=\"350ms\"/>",
        xml_escape(body),
    ]
    if cue_desc:
        plain_parts.append(f"{cue_prefix}: {cue_desc}.")
        ssml_parts.append(
            f"<break time=\"350ms\"/> {cue_prefix}: {xml_escape(cue_desc)}."
        )
    if step.ask_dadi_cue:
        note_txt = step.family_note or step.ask_dadi_cue
        note_spoken = humanize_hinglish_for_voice(note_txt) if use_hinglish else note_txt
        label = "Dadi se poochhne wali baat" if use_hinglish else "Ask Dadi note"
        plain_parts.append(f"{label}: {note_spoken}.")
        ssml_parts.append(f"<break time=\"300ms\"/> {label}: {xml_escape(note_spoken)}.")
    elif step.family_note:
        note_spoken = humanize_hinglish_for_voice(step.family_note) if use_hinglish else step.family_note
        label = "Dadi ka khaas tip" if use_hinglish else "Dadi note"
        plain_parts.append(f"{label}: {note_spoken}.")
        ssml_parts.append(f"<break time=\"300ms\"/> {label}: {xml_escape(note_spoken)}.")
    return _wrap_ssml(" ".join(ssml_parts), speed=speed), " ".join(plain_parts)


def build_review_prompt_ssml_and_script(
    question_text: str,
    hinglish_phrase: str | None = None,
    lang: str = "hinglish",
    speed: float = 1.0,
) -> tuple[str, str]:
    """Build Hinglish human-review prompt audio SSML + plain script."""
    _, use_hinglish = _normalize_audio_lang(lang)
    if use_hinglish and hinglish_phrase:
        plain = f"Cook ne kaha: {hinglish_phrase}. {question_text}"
        ssml = (
            f"Cook ne kaha: {xml_escape(hinglish_phrase)}. <break time=\"350ms\"/> "
            f"{xml_escape(question_text)}"
        )
    else:
        plain = question_text
        ssml = xml_escape(question_text)
    return _wrap_ssml(ssml, speed=speed), plain


def _synthesize_polly_mp3(
    polly: Any,
    ssml_text: str,
    language_code: str,
) -> tuple[bytes, str]:
    """Invoke Amazon Polly with Neural Kajal (requested lang -> en-IN) and Aditi fallback."""
    trimmed = ssml_text if len(ssml_text) <= 2950 else f"{ssml_text[:2930]}</prosody></speak>"
    attempts = [
        ("Kajal", "neural", language_code),
        ("Kajal", "neural", "en-IN"),
        ("Aditi", "standard", language_code),
        ("Aditi", "standard", "en-IN"),
    ]
    seen: set[tuple[str, str, str]] = set()
    last_exc: Exception | None = None
    for vid, eng, lcode in attempts:
        if (vid, eng, lcode) in seen:
            continue
        seen.add((vid, eng, lcode))
        try:
            resp = polly.synthesize_speech(
                Text=trimmed,
                TextType="ssml",
                OutputFormat="mp3",
                VoiceId=vid,
                Engine=eng,
                LanguageCode=lcode,
            )
            return resp["AudioStream"].read(), f"{vid} {eng.title()} ({lcode})"
        except ClientError as exc:
            last_exc = exc
            continue
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("No Amazon Polly voices available")


def _synthesize_gtts_bytes(script: str, use_hinglish: bool) -> bytes:
    """Synthesize MP3 audio locally via gTTS for offline/non-AWS fallback playback."""
    from gtts import gTTS

    tts_lang = "hi" if use_hinglish else "en"
    tts = gTTS(text=script[:2800], lang=tts_lang, tld="co.in")
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    return buf.getvalue()


def _cache_local_mp3(recipe_id: str, filename: str, audio_bytes: bytes) -> str:
    root = (
        Path("/tmp/andaaz_media/recipes")
        if os.environ.get("AWS_LAMBDA_FUNCTION_NAME")
        else LOCAL_AUDIO_CACHE_ROOT
    )
    target_dir = root / recipe_id / "audio"
    target_dir.mkdir(parents=True, exist_ok=True)
    target_file = target_dir / filename
    target_file.write_bytes(audio_bytes)
    return f"/api/recipes/{recipe_id}/audio-cache/{filename}"


def synthesize_audio_payload(
    recipe_id: str,
    scope_slug: str,
    ssml: str,
    script: str,
    lang: str = "hinglish",
    config: AppConfig | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Synthesize SSML via Amazon Polly (Kajal -> Aditi) with S3 caching + gTTS fallback."""
    cfg = config or load_config()
    lang_norm, use_hinglish = _normalize_audio_lang(lang)
    language_code = "hi-IN" if use_hinglish else "en-IN"
    default_voice = f"Kajal Neural ({language_code})"
    filename = f"{scope_slug}_{lang_norm}.mp3"

    use_live_polly = os.environ.get("USE_LIVE_POLLY", "false").lower() == "true"
    use_gtts_local = os.environ.get("USE_GTTS_LOCAL", "false").lower() == "true"
    use_s3_audio = os.environ.get("USE_S3_PRESIGN", "false").lower() == "true"

    if cfg.use_mock_llm and use_live_polly and not use_s3_audio:
        try:
            local_file = LOCAL_AUDIO_CACHE_ROOT / recipe_id / "audio" / filename
            if not force_refresh and local_file.exists():
                return {
                    "recipe_id": recipe_id,
                    "scope": scope_slug,
                    "lang": lang_norm,
                    "mode": "polly_local",
                    "voice": f"Amazon Polly · {default_voice}",
                    "script": script,
                    "ssml": ssml,
                    "cached": True,
                    "audio_url": f"/api/recipes/{recipe_id}/audio-cache/{filename}",
                }
            polly = make_boto_client("polly", cfg)
            audio_bytes, used_voice = _synthesize_polly_mp3(polly, ssml, language_code)
            url = _cache_local_mp3(recipe_id, filename, audio_bytes)
            return {
                "recipe_id": recipe_id,
                "scope": scope_slug,
                "lang": lang_norm,
                "mode": "polly_local",
                "voice": f"Amazon Polly · {used_voice}",
                "script": script,
                "ssml": ssml,
                "cached": False,
                "audio_url": url,
            }
        except Exception:
            pass

    if cfg.use_mock_llm and (use_gtts_local or use_live_polly) and not (use_live_polly and use_s3_audio):
        try:
            gtts_file = LOCAL_AUDIO_CACHE_ROOT / recipe_id / "audio" / f"{scope_slug}_{lang_norm}_gtts.mp3"
            if not force_refresh and gtts_file.exists():
                url = f"/api/recipes/{recipe_id}/audio-cache/{gtts_file.name}"
                cached_flag = True
            else:
                audio_bytes = _synthesize_gtts_bytes(script, use_hinglish=use_hinglish)
                url = _cache_local_mp3(recipe_id, gtts_file.name, audio_bytes)
                cached_flag = False
            return {
                "recipe_id": recipe_id,
                "scope": scope_slug,
                "lang": lang_norm,
                "mode": "gtts_local",
                "voice": f"gTTS ({'hi-IN' if use_hinglish else 'en-IN'})",
                "script": script,
                "ssml": ssml,
                "cached": cached_flag,
                "audio_url": url,
            }
        except Exception:
            pass

    if cfg.use_mock_llm and not (use_live_polly and use_s3_audio):
        return {
            "recipe_id": recipe_id,
            "scope": scope_slug,
            "lang": lang_norm,
            "mode": "browser_tts",
            "voice": default_voice,
            "script": script,
            "ssml": ssml,
            "cached": False,
            "audio_url": None,
        }

    s3 = make_boto_client("s3", cfg)
    polly = make_boto_client("polly", cfg)
    key = f"recipes/{recipe_id}/audio/{filename}"

    try:
        if not force_refresh:
            try:
                s3.head_object(Bucket=cfg.s3_bucket, Key=key)
                url = s3.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": cfg.s3_bucket, "Key": key},
                    ExpiresIn=3600,
                )
                return {
                    "recipe_id": recipe_id,
                    "scope": scope_slug,
                    "lang": lang_norm,
                    "mode": "polly_s3",
                    "voice": default_voice,
                    "script": script,
                    "ssml": ssml,
                    "audio_key": key,
                    "cached": True,
                    "audio_url": url,
                }
            except ClientError:
                pass

        audio_bytes, used_voice = _synthesize_polly_mp3(polly, ssml, language_code)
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
            "recipe_id": recipe_id,
            "scope": scope_slug,
            "lang": lang_norm,
            "mode": "polly_s3",
            "voice": used_voice,
            "script": script,
            "ssml": ssml,
            "audio_key": key,
            "cached": False,
            "audio_url": url,
        }
    except (NoCredentialsError, BotoCoreError, ClientError):
        try:
            gtts_name = f"{scope_slug}_{lang_norm}_gtts.mp3"
            audio_bytes = _synthesize_gtts_bytes(script, use_hinglish=use_hinglish)
            if use_s3_audio:
                gkey = f"recipes/{recipe_id}/audio/{gtts_name}"
                s3.put_object(Bucket=cfg.s3_bucket, Key=gkey, Body=audio_bytes, ContentType="audio/mpeg")
                url = s3.generate_presigned_url(
                    "get_object", Params={"Bucket": cfg.s3_bucket, "Key": gkey}, ExpiresIn=3600
                )
            else:
                url = _cache_local_mp3(recipe_id, gtts_name, audio_bytes)
            return {
                "recipe_id": recipe_id,
                "scope": scope_slug,
                "lang": lang_norm,
                "mode": "gtts_local",
                "voice": f"gTTS ({'hi-IN' if use_hinglish else 'en-IN'})",
                "script": script,
                "ssml": ssml,
                "cached": False,
                "audio_url": url,
            }
        except Exception:
            return {
                "recipe_id": recipe_id,
                "scope": scope_slug,
                "lang": lang_norm,
                "mode": "browser_tts",
                "voice": default_voice,
                "script": script,
                "ssml": ssml,
                "cached": False,
                "audio_url": None,
            }


def synthesize_recipe_audio(
    recipe: PublishedRecipe,
    lang: str = "hinglish",
    config: AppConfig | None = None,
    scope: str = "full",
    step_index: int | None = None,
    speed: float = 1.0,
) -> dict[str, Any]:
    """Synthesize full recipe, overview/ingredients, or individual step narration via Polly/S3."""
    if scope == "overview":
        ssml, script = build_overview_ssml_and_script(recipe, lang=lang, speed=speed)
        slug = "overview"
    elif scope == "step" and step_index is not None:
        matched = next(
            (s for s in recipe.steps if s.step_number == step_index),
            recipe.steps[step_index - 1] if 1 <= step_index <= len(recipe.steps) else None,
        )
        if matched is None:
            raise KeyError(f"Step {step_index} not found in recipe {recipe.recipe_id}")
        ssml, script = build_step_ssml_and_script(matched, lang=lang, speed=speed)
        slug = f"step_{matched.step_number:02d}"
    else:
        script = build_narration_script(recipe, lang=lang)
        ssml = build_recipe_ssml(recipe, lang=lang, speed=speed)
        slug = "full"

    return synthesize_audio_payload(
        recipe_id=recipe.recipe_id,
        scope_slug=slug,
        ssml=ssml,
        script=script,
        lang=lang,
        config=config,
    )
