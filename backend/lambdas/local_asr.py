"""Local Hindi/Hinglish/English speech-to-text with culinary prompt conditioning using faster-whisper."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Any | None = None
_WHISPER_LOADED_SIZE: str = ""
_WHISPER_CACHE = Path(__file__).resolve().parents[2] / ".tools" / "whisper_cache"

HINGLISH_CULINARY_PROMPT = (
    "Home kitchen cooking video in Hinglish, Hindi, and English: "
    "tadka, bhunna, tawa, kadhai, steel katori, ek mutthi, thoda sa, chutki bhar, "
    "bas itna sa, andaaz se, ghee, makkhan, tel, jeera, haldi, mirch, dhania, "
    "namak, cheeni, doodh, khoya, mawa, pyaaz, tamatar, aloo, matar, paneer, "
    "pav bhaji, gajar ka halwa, dal tadka, biryani, masala dosa, sambar, pasta, "
    "dheemi aanch, jab tak golden brown ho jaye, khushboo aaye, dalo, milao, bhuno."
)

DEVANAGARI_TO_HINGLISH: dict[str, str] = {
    "थोड़ा": "thoda",
    "थोडा": "thoda",
    "सा": "sa",
    "एक": "ek",
    "मुट्ठी": "mutthi",
    "चुटकी": "chutki",
    "भर": "bhar",
    "कटोरी": "katori",
    "चम्मच": "chamach",
    "नमक": "namak",
    "प्याज": "pyaaz",
    "प्याज़": "pyaaz",
    "हल्दी": "haldi",
    "जीरा": "jeera",
    "घी": "ghee",
    "तेल": "tel",
    "चीनी": "cheeni",
    "गाजर": "gajar",
    "दूध": "doodh",
    "खोया": "khoya",
    "मावा": "mawa",
    "पाव": "pav",
    "भाजी": "bhaji",
    "मक्खन": "makkhan",
    "टमाटर": "tamatar",
    "आलू": "aloo",
    "मटर": "matar",
    "मिर्च": "mirch",
    "धनिया": "dhania",
    "दाल": "dal",
    "तड़का": "tadka",
    "तडका": "tadka",
    "पनीर": "paneer",
    "अदरक": "adrak",
    "लहसुन": "lahsun",
    "कड़ाही": "kadhai",
    "कढ़ाई": "kadhai",
    "तवा": "tawa",
    "डालो": "dalo",
    "डालें": "dalo",
    "मिलाओ": "milao",
    "भूनो": "bhuno",
    "पकाओ": "pakao",
    "जब": "jab",
    "तक": "tak",
    "खुशबू": "khushboo",
    "बिरयानी": "biryani",
    "डोसा": "dosa",
    "सांभर": "sambar",
    "पास्ता": "pasta",
    "नारियल": "coconut",
    "चावल": "rice",
    "नींबू": "nimbu",
}


def normalize_hinglish_token(token: str) -> str:
    """Transliterate common Devanagari culinary words cleanly into Romanized Hinglish."""
    cleaned = token.strip(".,!?;:\"'।")
    if not cleaned:
        return ""
    if cleaned in DEVANAGARI_TO_HINGLISH:
        return DEVANAGARI_TO_HINGLISH[cleaned]
    for dev, rom in DEVANAGARI_TO_HINGLISH.items():
        if dev in cleaned and len(cleaned) <= len(dev) + 2:
            return rom
    return cleaned


def _get_whisper_model(preferred_size: str | None = None) -> tuple[Any | None, str]:
    """Load Whisper model (small/medium for precision, falling back cleanly to cached tiny offline)."""
    global _WHISPER_MODEL, _WHISPER_LOADED_SIZE
    target_size = (preferred_size or os.environ.get("WHISPER_MODEL_SIZE", "small")).strip() or "small"

    if _WHISPER_MODEL is not None and _WHISPER_LOADED_SIZE == target_size:
        return _WHISPER_MODEL, _WHISPER_LOADED_SIZE

    with _WHISPER_LOCK:
        if _WHISPER_MODEL is not None and _WHISPER_LOADED_SIZE == target_size:
            return _WHISPER_MODEL, _WHISPER_LOADED_SIZE
        try:
            from faster_whisper import WhisperModel

            _WHISPER_CACHE.mkdir(parents=True, exist_ok=True)
            allow_dl = os.environ.get("WHISPER_ALLOW_DOWNLOAD", "false").lower() == "true"

            candidates: list[tuple[str, bool]] = [(target_size, True)]
            if allow_dl:
                candidates.append((target_size, False))
            if target_size != "tiny":
                candidates.append(("tiny", True))
                if allow_dl:
                    candidates.append(("tiny", False))

            for size_name, local_only in candidates:
                try:
                    _WHISPER_MODEL = WhisperModel(
                        size_name,
                        device="cpu",
                        compute_type="int8",
                        download_root=str(_WHISPER_CACHE),
                        local_files_only=local_only,
                    )
                    _WHISPER_LOADED_SIZE = size_name
                    return _WHISPER_MODEL, _WHISPER_LOADED_SIZE
                except Exception:
                    continue
        except Exception:
            return None, ""
    return _WHISPER_MODEL, _WHISPER_LOADED_SIZE


def transcribe_audio_local(
    audio_wav_path: Path,
    model_size: str | None = None,
    beam_size: int | None = None,
    initial_prompt: str = HINGLISH_CULINARY_PROMPT,
) -> dict[str, Any] | None:
    """Transcribe a WAV audio file into Amazon-Transcribe-compatible word-timestamp JSON."""
    if not audio_wav_path.exists() or audio_wav_path.stat().st_size < 1000:
        return None

    model, active_size = _get_whisper_model(preferred_size=model_size)
    if model is None:
        return None

    active_beam = beam_size if beam_size is not None else max(
        1, int(os.environ.get("WHISPER_BEAM_SIZE", "3"))
    )

    try:
        with _WHISPER_LOCK:
            segments, info = model.transcribe(
                str(audio_wav_path),
                word_timestamps=True,
                vad_filter=True,
                beam_size=active_beam,
                initial_prompt=initial_prompt,
                condition_on_previous_text=True,
                task="transcribe",
            )
            items: list[dict[str, Any]] = []
            words_text: list[str] = []
            raw_text_parts: list[str] = []
            for seg in segments:
                for w in getattr(seg, "words", None) or []:
                    raw_token = (w.word or "").strip().strip(".,!?;:\"'।")
                    if not raw_token:
                        continue
                    clean = normalize_hinglish_token(raw_token)
                    if not clean:
                        continue
                    raw_text_parts.append(raw_token)
                    words_text.append(clean)
                    items.append(
                        {
                            "type": "pronunciation",
                            "start_time": f"{max(0.0, float(w.start)):.2f}",
                            "end_time": f"{max(float(w.start) + 0.05, float(w.end)):.2f}",
                            "alternatives": [
                                {
                                    "confidence": f"{float(getattr(w, 'probability', 0.85)):.2f}",
                                    "content": clean,
                                    "raw_content": raw_token,
                                }
                            ],
                        }
                    )
            if not items:
                return None
            return {
                "jobName": f"local-whisper-{active_size}-{getattr(info, 'language', 'multi')}",
                "whisper_model": active_size,
                "detected_language": getattr(info, "language", "hi"),
                "prompt_conditioned": True,
                "results": {
                    "transcripts": [{"transcript": " ".join(words_text)}],
                    "raw_transcript": " ".join(raw_text_parts),
                    "items": items,
                },
            }
    except Exception:
        return None
