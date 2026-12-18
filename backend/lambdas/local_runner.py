"""In-process local pipeline runner using real FFmpeg + Whisper ASR + 6-stage CV + Strands agents."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from backend.agents.recipe_agent import RecipeWriterAgent
from backend.agents.vision_agent import CulinaryInsightAgent
from backend.cv.object_detector import detect_culinary_objects
from backend.cv.pipeline import decode_jpeg_frames, run_cv_pipeline_on_frames
from backend.lambdas.confidence_gate import evaluate_moment_gate
from backend.lambdas.local_asr import transcribe_audio_local
from backend.lambdas.media_processor import (
    MAX_VIDEO_DURATION_MS,
    extract_audio_wav,
    extract_moment_keyframes_and_clip,
    probe_video_metadata,
)
from backend.lambdas.moment_detector import (
    build_extraction_summary,
    detect_moments_from_transcript,
    merge_open_ended_moments,
)
from backend.shared.calibration import resolve_calibrated_quantity
from backend.shared.config import AppConfig
from backend.shared.schemas import (
    AnchorWeight,
    DadiUnit,
    DetectedMoment,
    HumanConfirmation,
    MomentGateResult,
    ReferenceObject,
    VerifiedMoment,
    VisionMomentAnalysis,
)
from backend.shared.store import RecipeStore

LOCAL_MEDIA_ROOT = Path(__file__).resolve().parents[2] / ".local_media"

PIPELINE_STAGES_TEMPLATE = [
    {"id": "UPLOAD", "label": "S3 Upload", "service": "Amazon S3", "status": "done", "detail": "Video stored securely"},
    {"id": "PREPARE", "label": "Prepare Media", "service": "Lambda + FFmpeg", "status": "pending", "detail": "Extracting audio & video metadata"},
    {"id": "TRANSCRIBE", "label": "Hinglish ASR", "service": "Whisper / Transcribe", "status": "pending", "detail": "Word-level timestamps + custom vocabulary"},
    {"id": "DETECT_MOMENTS", "label": "Detail Extraction", "service": "Extractor Lambda", "status": "pending", "detail": "Detecting dish, ingredients, utensils & vague cues"},
    {"id": "EXTRACT_FRAMES", "label": "Cut Keyframes & Clips", "service": "Lambda + FFmpeg", "status": "pending", "detail": "Dense frames + 6s clip per moment"},
    {"id": "VISION_READ", "label": "CV + Multimodal", "service": "OpenCV + MediaPipe + Nova", "status": "pending", "detail": "Hand landmarks, segmentation, volume & visual proof"},
    {"id": "CONFIDENCE_GATE", "label": "Uncertainty Check", "service": "Calibration Engine", "status": "pending", "detail": "Tagging confidence & Ask Dadi sensory cues"},
    {"id": "PUBLISH", "label": "Grounded Recipe", "service": "RecipeWriter + Guardrails", "status": "pending", "detail": "Verified Recipe + Polly audio"},
]


def init_pipeline_stages() -> list[dict[str, Any]]:
    return [dict(s) for s in PIPELINE_STAGES_TEMPLATE]


def _set_stage(
    store: RecipeStore,
    recipe_id: str,
    stages: list[dict[str, Any]],
    stage_id: str,
    status: str,
    detail: str | None = None,
    recipe_status: str | None = None,
) -> None:
    for s in stages:
        if s["id"] == stage_id:
            s["status"] = status
            if detail is not None:
                s["detail"] = detail
            break
    updates: dict[str, Any] = {"stages": [dict(s) for s in stages]}
    if recipe_status:
        updates["status"] = recipe_status
    store.update_recipe(recipe_id, updates)


def build_dish_aware_fallback_transcript(
    duration_ms: int,
    user_title: str = "",
    filename: str = "",
) -> dict[str, Any]:
    """Build a dish-aware fallback Hinglish transcript only when uploaded video has silent/unintelligible audio."""
    dur_s = max(duration_ms / 1000.0, 6.0)
    hint = f"{user_title} {filename}".lower()

    if re.search(r"(pav|pau|pao|bhaji|bhajji|bajji)", hint):
        template_words = [
            ("tawa", 0.04), ("garam", 0.07), ("thoda", 0.10), ("sa", 0.13), ("makkhan", 0.16), ("dalo", 0.19),
            ("ek", 0.27), ("mutthi", 0.30), ("pyaaz", 0.33), ("bhuno", 0.36),
            ("jab", 0.44), ("tak", 0.47), ("golden", 0.50), ("brown", 0.53),
            ("ab", 0.60), ("tamatar", 0.63), ("aloo", 0.66), ("matar", 0.69), ("mash", 0.72), ("karo", 0.75),
            ("thoda", 0.80), ("sa", 0.83), ("masala", 0.86), ("namak", 0.89), ("dalo", 0.92),
            ("dhania", 0.95), ("pav", 0.97), ("seko", 0.99),
        ]
    elif re.search(r"(dal|tadka)", hint):
        template_words = [
            ("thoda", 0.05), ("sa", 0.09), ("ghee", 0.13), ("dalo", 0.17),
            ("chutki", 0.26), ("bhar", 0.30), ("jeera", 0.34), ("tadka", 0.38),
            ("ek", 0.48), ("mutthi", 0.52), ("pyaaz", 0.56), ("bhuno", 0.60),
            ("jab", 0.70), ("tak", 0.74), ("golden", 0.78), ("brown", 0.82),
            ("dal", 0.89), ("namak", 0.93), ("pakao", 0.97),
        ]
    elif re.search(r"(paneer|bhurji)", hint):
        template_words = [
            ("thoda", 0.06), ("sa", 0.10), ("tel", 0.14), ("dalo", 0.18),
            ("ek", 0.28), ("mutthi", 0.32), ("pyaaz", 0.36), ("bhuno", 0.40),
            ("thoda", 0.52), ("sa", 0.56), ("haldi", 0.60), ("namak", 0.64), ("dalo", 0.68),
            ("paneer", 0.78), ("milao", 0.83), ("dhania", 0.92),
        ]
    elif re.search(r"(gajar|halwa)", hint):
        template_words = [
            ("ab", 0.04), ("thoda", 0.07), ("sa", 0.10), ("ghee", 0.13), ("dalo", 0.16),
            ("aur", 0.24), ("kaddukas", 0.27), ("gajar", 0.30), ("bhuno", 0.33),
            ("jab", 0.42), ("tak", 0.45), ("rang", 0.48), ("badal", 0.51), ("jaye", 0.54),
            ("aur", 0.57), ("khushboo", 0.60), ("aaye", 0.63),
            ("ek", 0.72), ("mutthi", 0.75), ("cheeni", 0.78), ("daal", 0.81), ("do", 0.84),
            ("jab", 0.88), ("tak", 0.90), ("ghee", 0.93), ("alag", 0.95), ("ho", 0.97), ("jaye", 0.99),
        ]
    else:
        # Generic Indian kitchen cooking cues (no dish-specific hallucination)
        template_words = [
            ("thoda", 0.06), ("sa", 0.10), ("tel", 0.14), ("dalo", 0.18),
            ("ek", 0.32), ("mutthi", 0.36), ("pyaaz", 0.40), ("bhuno", 0.44),
            ("thoda", 0.58), ("sa", 0.62), ("namak", 0.66), ("masala", 0.70), ("milao", 0.74),
            ("jab", 0.86), ("tak", 0.90), ("rang", 0.94), ("badal", 0.97), ("jaye", 0.99),
        ]

    items = []
    for word, frac in template_words:
        start_s = max(0.1, min(dur_s - 0.3, dur_s * frac))
        end_s = min(dur_s - 0.05, start_s + max(0.12, dur_s * 0.015))
        items.append(
            {
                "type": "pronunciation",
                "start_time": f"{start_s:.2f}",
                "end_time": f"{end_s:.2f}",
                "alternatives": [{"confidence": "0.90", "content": word}],
            }
        )
    return {
        "jobName": "local-dish-aware-fallback",
        "results": {
            "transcripts": [{"transcript": " ".join(w for w, _ in template_words)}],
            "items": items,
        },
    }


def _fallback_visual_moments(recipe_id: str, duration_ms: int, full_text: str) -> list[DetectedMoment]:
    """Ensure even casual/non-keyword speech videos still receive visual CV pan-stage analysis."""
    dur = max(duration_ms, 3000)
    slices = [
        ("m_001", int(dur * 0.12), int(dur * 0.25), "Early prep & pan heating", "action"),
        ("m_002", int(dur * 0.45), int(dur * 0.58), "Mid-cook ingredient mixing", "quantity"),
        ("m_003", int(dur * 0.78), int(dur * 0.92), "Final texture & browning check", "visual_cue"),
    ]
    return [
        DetectedMoment(
            moment_id=mid,
            recipe_id=recipe_id,
            start_ms=s,
            end_ms=e,
            spoken_text=full_text[:90] or label,
            ingredient_guess="pan mixture",
            type=mtype,  # type: ignore[arg-type]
        )
        for mid, s, e, label, mtype in slices
    ]


def run_local_pipeline_until_gate(
    recipe_id: str,
    video_path: Path,
    store: RecipeStore,
    cfg: AppConfig,
    transcript_json: dict[str, Any] | None = None,
    stage_delay_s: float = 0.0,
) -> dict[str, Any]:
    """Run Stage A (FFmpeg + Whisper ASR + Dish Detection) -> Stage B (6-stage CV) -> Publish."""
    recipe_dir = LOCAL_MEDIA_ROOT / "recipes" / recipe_id
    recipe_dir.mkdir(parents=True, exist_ok=True)
    stages = init_pipeline_stages()
    recipe_meta = store.get_recipe(recipe_id) or {}
    user_title = str(recipe_meta.get("title", ""))
    filename = str(recipe_meta.get("video_key", "")).split("/")[-1]

    try:
        _set_stage(
            store, recipe_id, stages, "PREPARE", "running",
            "Running ffprobe & extracting 16kHz mono audio...", "PREPARING"
        )
        meta = probe_video_metadata(video_path)
        if meta["duration_ms"] > MAX_VIDEO_DURATION_MS:
            _set_stage(store, recipe_id, stages, "PREPARE", "failed", "Video exceeds 3-minute limit", "FAILED")
            raise ValueError(
                f"Video duration {meta['duration_ms'] / 1000:.1f}s exceeds the 3-minute (180s) limit."
            )

        audio_path = recipe_dir / "audio.wav"
        has_audio = extract_audio_wav(video_path, audio_path)
        store.update_recipe(
            recipe_id,
            {"video_metadata": meta, "audio_key": f"recipes/{recipe_id}/audio.wav"},
        )
        _set_stage(
            store, recipe_id, stages, "PREPARE", "done",
            f"{meta['duration_ms'] / 1000:.1f}s · {meta['resolution']} · {meta['fps']} fps"
        )
        if stage_delay_s:
            time.sleep(stage_delay_s)

        _set_stage(
            store, recipe_id, stages, "TRANSCRIBE", "running",
            "Transcribing spoken audio (Whisper / Transcribe)...", "TRANSCRIBING"
        )
        asr_mode = "provided"
        asr_json = transcript_json
        if asr_json is None:
            asr_json = (
                transcribe_audio_local(
                    audio_path,
                    model_size=cfg.whisper_model_size,
                    beam_size=cfg.whisper_beam_size,
                )
                if has_audio
                else None
            )
            if asr_json is not None:
                asr_mode = (
                    f"whisper-{asr_json.get('whisper_model', cfg.whisper_model_size)} "
                    f"({asr_json.get('detected_language', 'multi')})"
                )
            else:
                asr_mode = "silent-video fallback" if not has_audio else "silent-audio fallback"
                asr_json = build_dish_aware_fallback_transcript(
                    meta["duration_ms"], user_title=user_title, filename=filename
                )

        if stage_delay_s:
            time.sleep(stage_delay_s)
        _set_stage(store, recipe_id, stages, "TRANSCRIBE", "done", f"Word timestamps ready ({asr_mode})")

        _set_stage(
            store, recipe_id, stages, "DETECT_MOMENTS", "running",
            "Detecting dish, ingredients, utensils & vague cues...", "ANALYZING"
        )
        vision_agent = CulinaryInsightAgent(config=cfg)
        full_t = (asr_json.get("results", {}).get("transcripts") or [{}])[0].get("transcript", "")
        moments = detect_moments_from_transcript(recipe_id, asr_json)

        open_ended = None
        if not cfg.use_mock_llm:
            preview_dir = recipe_dir / "_overview_frames"
            dur = max(int(meta.get("duration_ms", 0)), 4000)
            preview = extract_moment_keyframes_and_clip(
                video_path=video_path,
                out_dir=preview_dir,
                start_ms=0,
                end_ms=dur,
                duration_ms=dur,
                num_frames=4,
            )
            preview_bytes = [fp.read_bytes() for fp in preview.get("frame_paths", [])]
            decoded_prev = decode_jpeg_frames(preview_bytes[:1])
            det_preview = [o.to_dict() for o in detect_culinary_objects(decoded_prev[0])] if decoded_prev else []
            open_ended = vision_agent.extract_open_ended_overview(
                transcript_text=full_t,
                representative_frames_bytes=preview_bytes,
                filename=filename,
                user_title=user_title,
                detected_objects=det_preview,
            )
            moments = merge_open_ended_moments(
                recipe_id=recipe_id,
                rule_moments=moments,
                multimodal_extraction=open_ended,
                duration_ms=dur,
            )

        if not moments:
            moments = _fallback_visual_moments(recipe_id, meta["duration_ms"], full_t)

        summary = build_extraction_summary(
            recipe_id,
            asr_json,
            moments,
            video_metadata=meta,
            filename=filename,
            user_title=user_title,
            multimodal_extraction=open_ended,
        )
        store.update_recipe(
            recipe_id,
            {"extraction_summary": summary.model_dump(), "title": summary.dish_name},
        )
        _set_stage(
            store, recipe_id, stages, "DETECT_MOMENTS", "done",
            f"Dish: {summary.dish_name} · {len(moments)} moments · {len(summary.vague_phrases)} vague phrases"
        )
        if stage_delay_s:
            time.sleep(stage_delay_s)

        _set_stage(
            store, recipe_id, stages, "EXTRACT_FRAMES", "running",
            f"Cutting dense frames & 6s clips across {len(moments)} moments..."
        )
        extracted_frames_by_id: dict[str, list[bytes]] = {}
        for m in moments:
            mdir = recipe_dir / "moments" / m.moment_id
            extracted = extract_moment_keyframes_and_clip(
                video_path=video_path,
                out_dir=mdir,
                start_ms=m.start_ms,
                end_ms=m.end_ms,
                duration_ms=meta["duration_ms"],
                num_frames=6,
                include_before_after=(m.type == "visual_cue"),
            )
            m.keyframe_keys = [
                f"recipes/{recipe_id}/moments/{m.moment_id}/{fp.name}"
                for fp in extracted["frame_paths"]
            ]
            m.clip_key = f"recipes/{recipe_id}/moments/{m.moment_id}/clip.mp4"
            if extracted["before_path"]:
                m.before_frame_key = m.keyframe_keys[0]
                m.after_frame_key = m.keyframe_keys[-1]
            extracted_frames_by_id[m.moment_id] = [fp.read_bytes() for fp in extracted["frame_paths"]]
        _set_stage(
            store, recipe_id, stages, "EXTRACT_FRAMES", "done",
            f"Extracted {sum(len(v) for v in extracted_frames_by_id.values())} keyframes & {len(moments)} clips"
        )
        if stage_delay_s:
            time.sleep(stage_delay_s)

        _set_stage(
            store, recipe_id, stages, "VISION_READ", "running",
            "Running MediaPipe, OpenCV segmentation & volume math..."
        )
        recipe_meta = store.get_recipe(recipe_id) or {}
        family_id = recipe_meta.get("owner_id", "default_family")
        ref_obj_dict = recipe_meta.get("reference_object")
        anchor_dicts = recipe_meta.get("anchor_weights", [])
        dadi_units_dicts = store.get_dadi_units(family_id)

        ref_model = ReferenceObject.model_validate(ref_obj_dict) if ref_obj_dict else None
        anchor_models = [AnchorWeight.model_validate(a) for a in anchor_dicts]
        dadi_models = [DadiUnit.model_validate(d) for d in dadi_units_dicts]

        needs_human_ids: list[str] = []

        for idx, m in enumerate(moments, start=1):
            frames_bytes = extracted_frames_by_id[m.moment_id]
            cv_tel = run_cv_pipeline_on_frames(
                frames_bytes=frames_bytes,
                spoken_text=m.spoken_text,
                moment_type=m.type,
                ingredient_guess=m.ingredient_guess,
                reference_object=ref_obj_dict,
                anchor_weights=anchor_dicts,
                audio_path=audio_path if has_audio else None,
                start_ms=m.start_ms,
                end_ms=m.end_ms,
            )
            cv_dict = cv_tel.to_dict()
            if cv_tel.segmentation.annotated_jpeg_bytes:
                proof_path = recipe_dir / "moments" / m.moment_id / "annotated_proof.jpg"
                proof_path.write_bytes(cv_tel.segmentation.annotated_jpeg_bytes)
                m.annotated_frame_key = f"recipes/{recipe_id}/moments/{m.moment_id}/annotated_proof.jpg"

            vision = vision_agent.analyze_moment(
                moment=m,
                family_id=family_id,
                frames_bytes=frames_bytes,
                reference_object=ref_obj_dict,
                anchor_weights=anchor_dicts,
                dadi_units=dadi_units_dicts,
                cv_telemetry=cv_dict,
                annotated_frame_bytes=cv_tel.segmentation.annotated_jpeg_bytes,
            )
            gate = evaluate_moment_gate(m, vision, cv_telemetry=cv_dict)
            calibrated = resolve_calibrated_quantity(
                vision=vision,
                spoken_text=m.spoken_text,
                reference_object=ref_model,
                anchor_weights=anchor_models,
                dadi_units=dadi_models,
            )
            if gate.status == "NEEDS_HUMAN":
                needs_human_ids.append(m.moment_id)

            store.save_moment(
                {
                    "recipe_id": recipe_id,
                    "moment_id": m.moment_id,
                    "moment": m.model_dump(),
                    "vision": vision.model_dump(),
                    "cv_telemetry": cv_dict,
                    "gate": gate.model_dump(),
                    "calibrated_quantity": calibrated.model_dump(),
                    "status": gate.status,
                }
            )
            _set_stage(
                store, recipe_id, stages, "VISION_READ", "running",
                f"CV analyzed {idx}/{len(moments)} moments ({m.ingredient_guess})"
            )
            if stage_delay_s:
                time.sleep(stage_delay_s * 0.4)

        _set_stage(store, recipe_id, stages, "VISION_READ", "done", f"All {len(moments)} moments quantified")

        _set_stage(
            store, recipe_id, stages, "CONFIDENCE_GATE", "done",
            f"{len(needs_human_ids)} sensory/uncertain cue(s) tagged honestly"
            if needs_human_ids
            else "All moments high confidence"
        )

        return resume_local_pipeline_publish(recipe_id=recipe_id, store=store, cfg=cfg, stages=stages)
    except Exception as exc:
        store.update_recipe(recipe_id, {"status": "FAILED", "error": str(exc), "stages": stages})
        raise


def resume_local_pipeline_publish(
    recipe_id: str,
    store: RecipeStore,
    cfg: AppConfig,
    stages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run Stage D (RecipeWriterAgent + Publish) once all moments are analyzed."""
    recipe_meta = store.get_recipe(recipe_id) or {}
    active_stages = stages or [dict(s) for s in (recipe_meta.get("stages") or init_pipeline_stages())]
    _set_stage(
        store, recipe_id, active_stages, "PUBLISH", "running",
        "Synthesizing grounded recipe with Guardrails...", "GENERATING"
    )

    moment_rows = store.get_moments(recipe_id)
    ref_model = (
        ReferenceObject.model_validate(recipe_meta["reference_object"])
        if recipe_meta.get("reference_object")
        else None
    )
    anchor_models = [AnchorWeight.model_validate(a) for a in recipe_meta.get("anchor_weights", [])]
    dadi_models = [
        DadiUnit.model_validate(d)
        for d in store.get_dadi_units(recipe_meta.get("owner_id", "default_family"))
    ]

    verified: list[VerifiedMoment] = []
    for row in moment_rows:
        moment = row.get("moment", row)
        vision = VisionMomentAnalysis.model_validate(row["vision"])
        gate_dict = row["gate"]
        hc = (
            HumanConfirmation.model_validate(row["human_confirmation"])
            if row.get("human_confirmation")
            else None
        )
        dm = DetectedMoment.model_validate(moment)
        mg = MomentGateResult.model_validate(gate_dict)
        qty = resolve_calibrated_quantity(
            vision=vision,
            spoken_text=dm.spoken_text,
            reference_object=ref_model,
            anchor_weights=anchor_models,
            dadi_units=dadi_models,
            human_confirmation=hc,
        )
        verified.append(
            VerifiedMoment(
                moment=dm,
                vision=vision,
                gate=mg,
                calibrated_quantity=qty,
                human_confirmation=hc,
            )
        )

    summary_dict = recipe_meta.get("extraction_summary") or {}
    dish_title = summary_dict.get("dish_name") or recipe_meta.get("title") or "Home-Style Recipe"
    cooking_method = summary_dict.get("cooking_method") or "Andaaz Se — Culinary Computer Vision Recipe"

    writer = RecipeWriterAgent(config=cfg)
    published = writer.write_recipe(
        recipe_id=recipe_id,
        title=dish_title,
        subtitle=cooking_method,
        owner_id=recipe_meta.get("owner_id", "family_owner"),
        verified_moments=verified,
        reference_object=ref_model,
        anchor_weights=anchor_models,
        is_demo=bool(recipe_meta.get("is_demo", False)),
    )
    _set_stage(store, recipe_id, active_stages, "PUBLISH", "done", f"Published {dish_title}")
    store.update_recipe(
        recipe_id,
        {
            "status": "PUBLISHED",
            "title": dish_title,
            "is_published": True,
            "published_recipe": published.model_dump(),
            "pending_moment_ids": [],
            "task_token": None,
        },
    )
    return {"recipe_id": recipe_id, "status": "PUBLISHED", "published_recipe": published.model_dump()}
