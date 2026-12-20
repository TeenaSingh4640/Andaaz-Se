"""Amazon Transcribe Hinglish service with Custom Vocabulary and hi-IN / en-IN merge fallback."""

from __future__ import annotations

import json
import time
from typing import Any

from backend.lambdas.moment_detector import extract_word_tokens
from backend.shared.aws_clients import make_boto_client
from backend.shared.config import AppConfig, load_config

HINGLISH_CUSTOM_VOCAB = [
    "katori",
    "kadhai",
    "tawa",
    "mutthi",
    "chutki",
    "chamcha",
    "chamach",
    "bhunna",
    "tadka",
    "aanch",
    "dheemi",
    "andaaz",
    "simmer",
    "drizzle",
    "pinch",
    "handful",
    "ladle",
    "tablespoon",
    "teaspoon",
    "caramelize",
]

REGIONAL_LANGUAGE_OPTIONS = [
    "hi-IN",
    "en-IN",
    "ur-IN",
    "kn-IN",
    "bn-IN",
    "ta-IN",
    "te-IN",
    "mr-IN",
    "gu-IN",
    "pa-IN",
    "ml-IN",
]


def ensure_custom_vocabulary(
    vocab_name: str,
    language_code: str = "hi-IN",
    config: AppConfig | None = None,
) -> str:
    """Create the Hinglish custom vocabulary in Amazon Transcribe if it does not already exist."""
    cfg = config or load_config()
    transcribe = make_boto_client("transcribe", cfg)
    try:
        transcribe.get_vocabulary(VocabularyName=vocab_name)
        return vocab_name
    except transcribe.exceptions.BadRequestException:
        pass
    except Exception:
        pass

    transcribe.create_vocabulary(
        VocabularyName=vocab_name,
        LanguageCode=language_code,
        Phrases=HINGLISH_CUSTOM_VOCAB,
    )
    for _ in range(30):
        resp = transcribe.get_vocabulary(VocabularyName=vocab_name)
        state = resp.get("VocabularyState")
        if state == "READY":
            return vocab_name
        if state == "FAILED":
            raise RuntimeError(f"Transcribe custom vocabulary '{vocab_name}' failed: {resp}")
        time.sleep(2)
    return vocab_name


def timestamp_quality_degraded(transcribe_json: dict[str, Any]) -> bool:
    """Check whether multi-language ASR produced degraded word-level timestamps or low confidence."""
    items = [
        i
        for i in transcribe_json.get("results", {}).get("items", [])
        if i.get("type") == "pronunciation"
    ]
    if not items:
        return True
    missing_ts = sum(1 for i in items if "start_time" not in i or "end_time" not in i)
    low_conf = 0
    for i in items:
        alts = i.get("alternatives") or []
        if not alts or float(alts[0].get("confidence", "0")) < 0.45:
            low_conf += 1
    return (missing_ts / len(items)) > 0.25 or (low_conf / len(items)) > 0.40


def merge_dual_transcripts(
    hi_json: dict[str, Any],
    en_json: dict[str, Any],
) -> dict[str, Any]:
    """Fallback merger combining hi-IN primary and en-IN secondary word-level timestamps."""
    hi_words = extract_word_tokens(hi_json)
    en_words = extract_word_tokens(en_json)

    merged_items: list[dict[str, Any]] = []
    used_en: set[int] = set()

    for hw in hi_words:
        best_en_idx: int | None = None
        best_overlap = 0
        for idx, ew in enumerate(en_words):
            if idx in used_en:
                continue
            overlap = min(hw["end_ms"], ew["end_ms"]) - max(hw["start_ms"], ew["start_ms"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_en_idx = idx

        chosen = hw
        if best_en_idx is not None and best_overlap > 0:
            ew = en_words[best_en_idx]
            used_en.add(best_en_idx)
            # Prefer English alternative when Hindi confidence is weak and English is higher
            if ew["confidence"] > hw["confidence"] + 0.12:
                chosen = ew

        merged_items.append(
            {
                "type": "pronunciation",
                "start_time": f"{chosen['start_ms'] / 1000:.3f}",
                "end_time": f"{chosen['end_ms'] / 1000:.3f}",
                "alternatives": [
                    {"confidence": f"{chosen['confidence']:.3f}", "content": chosen["word"]}
                ],
            }
        )

    for idx, ew in enumerate(en_words):
        if idx not in used_en:
            merged_items.append(
                {
                    "type": "pronunciation",
                    "start_time": f"{ew['start_ms'] / 1000:.3f}",
                    "end_time": f"{ew['end_ms'] / 1000:.3f}",
                    "alternatives": [
                        {"confidence": f"{ew['confidence']:.3f}", "content": ew["word"]}
                    ],
                }
            )

    merged_items.sort(key=lambda item: float(item["start_time"]))
    full_text = " ".join(i["alternatives"][0]["content"] for i in merged_items)
    return {
        "jobName": "merged-hi-en-fallback",
        "results": {
            "transcripts": [{"transcript": full_text}],
            "items": merged_items,
        },
    }


def _run_transcribe_job(
    transcribe: Any,
    s3: Any,
    bucket: str,
    job_name: str,
    media_uri: str,
    output_key: str,
    language_code: str | None = None,
    identify_multi: bool = False,
    identify_language: bool = False,
    vocab_name: str | None = None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "TranscriptionJobName": job_name,
        "Media": {"MediaFileUri": media_uri},
        "OutputBucketName": bucket,
        "OutputKey": output_key,
    }
    if identify_language:
        kwargs["IdentifyLanguage"] = True
        kwargs["LanguageOptions"] = REGIONAL_LANGUAGE_OPTIONS
        if vocab_name:
            kwargs["LanguageIdSettings"] = {
                "hi-IN": {"VocabularyName": vocab_name},
            }
    elif identify_multi:
        kwargs["IdentifyMultipleLanguages"] = True
        kwargs["LanguageOptions"] = ["hi-IN", "en-IN"]
        if vocab_name:
            kwargs["LanguageIdSettings"] = {
                "hi-IN": {"VocabularyName": vocab_name},
            }
    else:
        kwargs["LanguageCode"] = language_code or "hi-IN"
        if vocab_name and kwargs["LanguageCode"] == "hi-IN":
            kwargs["Settings"] = {"VocabularyName": vocab_name}

    transcribe.start_transcription_job(**kwargs)
    for _ in range(120):
        status_resp = transcribe.get_transcription_job(TranscriptionJobName=job_name)
        job_meta = status_resp["TranscriptionJob"]
        status = job_meta["TranscriptionJobStatus"]
        if status == "COMPLETED":
            obj = s3.get_object(Bucket=bucket, Key=output_key)
            payload = json.loads(obj["Body"].read().decode("utf-8"))
            detected = (
                job_meta.get("LanguageCode")
                or (payload.get("results") or {}).get("language_code")
                or (job_meta.get("LanguageCodes") or [{}])[0].get("LanguageCode")
            )
            if detected:
                payload["detected_language"] = str(detected).split("-")[0].lower()
                payload.setdefault("results", {})["language_code"] = str(detected)
            return payload
        if status == "FAILED":
            raise RuntimeError(
                f"Transcribe job {job_name} failed: {job_meta.get('FailureReason')}"
            )
        time.sleep(5)
    raise TimeoutError(f"Transcribe job {job_name} timed out")


def lambda_handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Step Functions TRANSCRIBE handler with hi-IN/en-IN multi-language + fallback merge."""
    cfg = load_config()
    recipe_id = event["recipe_id"]
    audio_key = event["audio_key"]

    if cfg.use_mock_llm and "transcript_json" in event:
        return {
            "recipe_id": recipe_id,
            "transcript_key": f"recipes/{recipe_id}/transcript.json",
            "transcript_json": event["transcript_json"],
            "mode": "mock",
        }

    s3 = make_boto_client("s3", cfg)
    transcribe = make_boto_client("transcribe", cfg)
    media_uri = f"s3://{cfg.s3_bucket}/{audio_key}"
    vocab_name = ensure_custom_vocabulary(cfg.transcribe_vocab_name, "hi-IN", cfg)
    suffix = int(time.time())

    output_key = f"recipes/{recipe_id}/transcript.json"
    mode = "auto_identify_language"
    detected_lang = "multi"

    try:
        try:
            transcript = _run_transcribe_job(
                transcribe=transcribe,
                s3=s3,
                bucket=cfg.s3_bucket,
                job_name=f"andaaz-{recipe_id}-autolang-{suffix}",
                media_uri=media_uri,
                output_key=output_key,
                identify_language=True,
                vocab_name=vocab_name,
            )
        except Exception:
            mode = "multi_lang"
            transcript = _run_transcribe_job(
                transcribe=transcribe,
                s3=s3,
                bucket=cfg.s3_bucket,
                job_name=f"andaaz-{recipe_id}-multi-{suffix}",
                media_uri=media_uri,
                output_key=output_key,
                identify_multi=True,
                vocab_name=vocab_name,
            )
        detected_lang = str(transcript.get("detected_language") or "multi")
        if timestamp_quality_degraded(transcript):
            raise ValueError("Auto-detected timestamps degraded; falling back to dual merge")
    except Exception:
        mode = "dual_merge_fallback"
        hi_json = _run_transcribe_job(
            transcribe=transcribe,
            s3=s3,
            bucket=cfg.s3_bucket,
            job_name=f"andaaz-{recipe_id}-hi-{suffix}",
            media_uri=media_uri,
            output_key=f"recipes/{recipe_id}/transcript_hi.json",
            language_code="hi-IN",
            vocab_name=vocab_name,
        )
        en_json = _run_transcribe_job(
            transcribe=transcribe,
            s3=s3,
            bucket=cfg.s3_bucket,
            job_name=f"andaaz-{recipe_id}-en-{suffix}",
            media_uri=media_uri,
            output_key=f"recipes/{recipe_id}/transcript_en.json",
            language_code="en-IN",
        )
        transcript = merge_dual_transcripts(hi_json, en_json)
        detected_lang = "hi-en"
        s3.put_object(
            Bucket=cfg.s3_bucket,
            Key=output_key,
            Body=json.dumps(transcript, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )

    return {
        "recipe_id": recipe_id,
        "transcript_key": output_key,
        "detected_language": detected_lang,
        "mode": mode,
    }
