"""Local Hindi/Hinglish/English speech-to-text with word-level timestamps using faster-whisper."""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

_WHISPER_LOCK = threading.Lock()
_WHISPER_MODEL: Any | None = None
_DEFAULT_CACHE = Path(__file__).resolve().parents[2] / ".tools" / "whisper_cache"
_WHISPER_CACHE = Path(os.environ.get("WHISPER_CACHE_DIR") or str(_DEFAULT_CACHE))
_WHISPER_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "tiny")


def _get_whisper_model() -> Any | None:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is None:
        with _WHISPER_LOCK:
            if _WHISPER_MODEL is None:
                try:
                    from faster_whisper import WhisperModel

                    cache_dir = _WHISPER_CACHE
                    try:
                        cache_dir.mkdir(parents=True, exist_ok=True)
                    except OSError:
                        cache_dir = Path("/tmp/whisper_cache")
                        cache_dir.mkdir(parents=True, exist_ok=True)

                    try:
                        _WHISPER_MODEL = WhisperModel(
                            _WHISPER_SIZE,
                            device="cpu",
                            compute_type="int8",
                            download_root=str(cache_dir),
                            local_files_only=True,
                        )
                    except Exception:
                        _WHISPER_MODEL = WhisperModel(
                            _WHISPER_SIZE,
                            device="cpu",
                            compute_type="int8",
                            download_root=str(cache_dir),
                        )
                except Exception:
                    return None
    return _WHISPER_MODEL


def transcribe_audio_local(audio_wav_path: Path) -> dict[str, Any] | None:
    """Transcribe a WAV audio file into Amazon-Transcribe-compatible word-timestamp JSON."""
    if not audio_wav_path.exists() or audio_wav_path.stat().st_size < 1000:
        return None

    model = _get_whisper_model()
    if model is None:
        return None

    try:
        with _WHISPER_LOCK:
            segments, info = model.transcribe(
                str(audio_wav_path),
                word_timestamps=True,
                vad_filter=True,
                beam_size=1,
            )
            items: list[dict[str, Any]] = []
            words_text: list[str] = []
            for seg in segments:
                for w in getattr(seg, "words", None) or []:
                    token = (w.word or "").strip()
                    if not token:
                        continue
                    # Strip trailing punctuation cleanly for phrase matching
                    clean = token.strip(".,!?;:\"'")
                    if not clean:
                        continue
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
                                }
                            ],
                        }
                    )
            if not items:
                return None
            return {
                "jobName": f"local-whisper-{getattr(info, 'language', 'multi')}",
                "detected_language": getattr(info, "language", "hi"),
                "results": {
                    "transcripts": [{"transcript": " ".join(words_text)}],
                    "items": items,
                },
            }
    except Exception:
        return None
