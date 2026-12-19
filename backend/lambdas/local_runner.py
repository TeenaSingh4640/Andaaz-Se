"""In-process local pipeline runner using real FFmpeg + Whisper ASR + 6-stage CV + Strands agents."""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from backend.agents.recipe_agent import RecipeWriterAgent
from backend.agents.vision_agent import CulinaryInsightAgent
from backend.cv.pipeline import run_cv_pipeline_on_frames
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
)
from backend.shared.calibration import resolve_calibrated_quantity
from backend.shared.classifier import classify_recipe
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


def build_empty_transcript() -> dict[str, Any]:
    """Return an empty transcript when the video has no speech so visual-only moments are used without inventing words."""
    return {
        "jobName": "visual-only-no-speech",
        "results": {
            "transcripts": [{"transcript": ""}],
            "items": [],
        },
    }


def _fallback_visual_moments(recipe_id: str, duration_ms: int, full_text: str) -> list[DetectedMoment]:
    """Slice silent/non-keyword videos into fine-grained windows for visual CV analysis."""
    dur = max(duration_ms, 3000)
    num_slices = max(4, min(8, dur // 10_000 or 4))
    step = dur // num_slices
    out: list[DetectedMoment] = []
    for i in range(num_slices):
        s = i * step
        e = dur if i == num_slices - 1 else (i + 1) * step
        mtype = "action" if i == 0 else ("visual_cue" if i == num_slices - 1 else "quantity")
        label = (
            "Early prep & heating"
            if i == 0
            else ("Final texture & finish check" if i == num_slices - 1 else f"Cooking stage {i + 1}")
        )
        out.append(
            DetectedMoment(
                moment_id=f"m_{i + 1:03d}",
                recipe_id=recipe_id,
                start_ms=s,
                end_ms=e,
                spoken_text=full_text[:90] or label,
                ingredient_guess="pan mixture",
                type=mtype,  # type: ignore[arg-type]
            )
        )
    return out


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
            asr_json = transcribe_audio_local(audio_path) if has_audio else None
            if asr_json is not None:
                asr_mode = f"whisper ({asr_json.get('detected_language', 'multi')})"
            else:
                asr_mode = (
                    "visual-only (silent video)"
                    if not has_audio
                    else "visual-only (no speech / Whisper unavailable)"
                )
                asr_json = build_empty_transcript()

        if stage_delay_s:
            time.sleep(stage_delay_s)
        _set_stage(store, recipe_id, stages, "TRANSCRIBE", "done", f"Word timestamps ready ({asr_mode})")

        _set_stage(
            store, recipe_id, stages, "DETECT_MOMENTS", "running",
            "Detecting dish, ingredients, utensils & vague cues...", "ANALYZING"
        )
        moments = detect_moments_from_transcript(recipe_id, asr_json)
        if not moments:
            full_t = (asr_json.get("results", {}).get("transcripts") or [{}])[0].get("transcript", "")
            moments = _fallback_visual_moments(recipe_id, meta["duration_ms"], full_t)

        summary = build_extraction_summary(
            recipe_id,
            asr_json,
            moments,
            video_metadata=meta,
            filename=filename,
            user_title=user_title,
        )
        classification = classify_recipe(
            title=summary.dish_name,
            transcript=summary.full_transcript,
            ingredients=summary.ingredients_mentioned,
            cooking_method=summary.cooking_method,
            moments_count=len(moments),
            video_duration_ms=meta["duration_ms"],
            existing=recipe_meta.get("classification"),
        )
        store.update_recipe(
            recipe_id,
            {
                "extraction_summary": summary.model_dump(),
                "title": summary.dish_name,
                "classification": classification,
            },
        )
        _set_stage(
            store, recipe_id, stages, "DETECT_MOMENTS", "done",
            f"Dish: {summary.dish_name} · {len(moments)} moments · {len(summary.vague_phrases)} vague phrases"
        )
        if stage_delay_s:
            time.sleep(stage_delay_s)

        _set_stage(
            store, recipe_id, stages, "EXTRACT_FRAMES", "running",
            f"Cutting dense frames & 6s clips in parallel across {len(moments)} moments..."
        )
        extracted_frames_by_id: dict[str, list[bytes]] = {}

        def _extract_one(m: DetectedMoment) -> tuple[str, list[bytes]]:
            mdir = recipe_dir / "moments" / m.moment_id
            extracted = extract_moment_keyframes_and_clip(
                video_path=video_path,
                out_dir=mdir,
                start_ms=m.start_ms,
                end_ms=m.end_ms,
                duration_ms=meta["duration_ms"],
                num_frames=10,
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
            return m.moment_id, [fp.read_bytes() for fp in extracted["frame_paths"]]

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(moments)))) as pool:
            for mid, fbytes in pool.map(_extract_one, moments):
                extracted_frames_by_id[mid] = fbytes
        _set_stage(
            store, recipe_id, stages, "EXTRACT_FRAMES", "done",
            f"Extracted {sum(len(v) for v in extracted_frames_by_id.values())} keyframes & {len(moments)} clips"
        )
        if stage_delay_s:
            time.sleep(stage_delay_s)

        _set_stage(
            store, recipe_id, stages, "VISION_READ", "running",
            "Running parallel MediaPipe, OpenCV segmentation & Vision analysis..."
        )
        recipe_meta = store.get_recipe(recipe_id) or {}
        family_id = recipe_meta.get("owner_id", "default_family")
        ref_obj_dict = recipe_meta.get("reference_object")
        anchor_dicts = recipe_meta.get("anchor_weights", [])
        dadi_units_dicts = store.get_dadi_units(family_id)

        ref_model = ReferenceObject.model_validate(ref_obj_dict) if ref_obj_dict else None
        anchor_models = [AnchorWeight.model_validate(a) for a in anchor_dicts]
        dadi_models = [DadiUnit.model_validate(d) for d in dadi_units_dicts]

        vision_agent = CulinaryInsightAgent(config=cfg)
        needs_human_ids: list[str] = []

        def _analyze_one(m: DetectedMoment) -> tuple[DetectedMoment, dict[str, Any], VisionMomentAnalysis, MomentGateResult, Any]:
            frames_bytes = extracted_frames_by_id[m.moment_id]
            cv_tel = run_cv_pipeline_on_frames(
                frames_bytes=frames_bytes,
                spoken_text=m.spoken_text,
                moment_type=m.type,
                ingredient_guess=m.ingredient_guess,
                reference_object=ref_obj_dict,
                anchor_weights=anchor_dicts,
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
            return m, cv_dict, vision, gate, calibrated

        with ThreadPoolExecutor(max_workers=min(4, max(1, len(moments)))) as pool:
            analyzed_results = list(pool.map(_analyze_one, moments))

        for idx, (m, cv_dict, vision, gate, calibrated) in enumerate(analyzed_results, start=1):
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
