"""In-process full-timeline pipeline runner using FFmpeg + Whisper ASR + OpenCV + MediaPipe + Bedrock."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.agents.recipe_agent import RecipeWriterAgent
from backend.agents.vision_agent import CulinaryInsightAgent
from backend.cv.object_detector import detect_culinary_objects
from backend.cv.pipeline import run_cv_pipeline_on_frames
from backend.lambdas.confidence_gate import evaluate_moment_gate
from backend.lambdas.hinglish_normalizer import normalize_detected_moments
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
    {"id": "TRANSCRIBE", "label": "Speech ASR", "service": "Whisper / Transcribe", "status": "pending", "detail": "Word-level timestamps across full audio"},
    {"id": "DETECT_MOMENTS", "label": "Full-Video Timeline", "service": "Semantic + Visual Scanner", "status": "pending", "detail": "Extracting speech events & silent visual actions"},
    {"id": "EXTRACT_FRAMES", "label": "Cut Keyframes & Clips", "service": "Lambda + FFmpeg", "status": "pending", "detail": "Dense frames + 6s clip per moment"},
    {"id": "VISION_READ", "label": "CV + Multimodal", "service": "OpenCV + MediaPipe + Bedrock", "status": "pending", "detail": "Hand/utensil calibration, segmentation & translation"},
    {"id": "CONFIDENCE_GATE", "label": "Uncertainty Check", "service": "Calibration Engine", "status": "pending", "detail": "Epistemic bounds & human-review flags"},
    {"id": "PUBLISH", "label": "Grounded Recipe", "service": "RecipeWriter + Guardrails", "status": "pending", "detail": "Grounded recipe + Polly audio"},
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


def scan_full_video_timeline(
    video_path: Path,
    duration_ms: int,
    max_samples: int = 8,
) -> tuple[list[bytes], list[dict[str, Any]], list[str]]:
    """Sample frames evenly from 0..100% of video to detect silent actions, state changes & utensils."""
    dur = max(duration_ms, 3000)
    num_samples = max(4, min(max_samples, max(4, int(dur / 3500))))
    sample_times_ms = [
        int(dur * ((i + 0.5) / num_samples))
        for i in range(num_samples)
    ]

    frames_bgr: list[np.ndarray] = []
    frames_jpeg: list[bytes] = []
    timestamps_ms: list[int] = []

    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        for t_ms in sample_times_ms:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t_ms))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames_bgr.append(frame)
                ok_enc, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok_enc:
                    frames_jpeg.append(enc.tobytes())
                timestamps_ms.append(t_ms)
        cap.release()

    detected_utensils: list[str] = []
    visual_events: list[dict[str, Any]] = []
    if not frames_bgr:
        return frames_jpeg, visual_events, detected_utensils

    for f in frames_bgr[:: max(1, len(frames_bgr) // 3)]:
        for obj in detect_culinary_objects(f):
            if obj.label not in detected_utensils:
                detected_utensils.append(obj.label)

    prev_gray = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
    prev_lab = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2LAB)

    for idx in range(1, len(frames_bgr)):
        cur_gray = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2GRAY)
        cur_lab = cv2.cvtColor(frames_bgr[idx], cv2.COLOR_BGR2LAB)
        if cur_gray.shape != prev_gray.shape:
            cur_gray = cv2.resize(cur_gray, (prev_gray.shape[1], prev_gray.shape[0]))
            cur_lab = cv2.resize(cur_lab, (prev_lab.shape[1], prev_lab.shape[0]))

        motion_mag = float(
            np.mean(np.abs(cur_gray.astype(np.float32) - prev_gray.astype(np.float32)))
        )
        delta_e = float(
            np.sqrt(
                (float(np.mean(cur_lab[..., 0])) - float(np.mean(prev_lab[..., 0]))) ** 2
                + (float(np.mean(cur_lab[..., 1])) - float(np.mean(prev_lab[..., 1]))) ** 2
                + (float(np.mean(cur_lab[..., 2])) - float(np.mean(prev_lab[..., 2]))) ** 2
            )
        )
        t_start = max(0, timestamps_ms[idx] - 1500)
        t_end = min(dur, timestamps_ms[idx] + 1500)

        if delta_e >= 8.0:
            visual_events.append(
                {
                    "start_ms": t_start,
                    "end_ms": t_end,
                    "moment_type": "action",
                    "ingredient_guess": "pan contents",
                    "summary": "Visible ingredient addition / browning shift in pan",
                }
            )
        elif motion_mag >= 6.0:
            visual_events.append(
                {
                    "start_ms": t_start,
                    "end_ms": t_end,
                    "moment_type": "action",
                    "ingredient_guess": "active addition / stirring",
                    "summary": "Pouring / stirring motion observed in pan",
                }
            )

        prev_gray = cur_gray
        prev_lab = cur_lab

    # Ensure start, mid, and late timeline coverage even on calm simmer videos
    if not visual_events and dur >= 3000:
        for frac, label, mtype in (
            (0.10, "Early pan prep & heating check", "action"),
            (0.50, "Mid-cook visual mixture & technique check", "action"),
            (0.90, "Late finish & visual readiness check", "visual_cue"),
        ):
            t_mid = int(dur * frac)
            visual_events.append(
                {
                    "start_ms": max(0, t_mid - 1000),
                    "end_ms": min(dur, t_mid + 1000),
                    "moment_type": mtype,
                    "ingredient_guess": "pan mixture",
                    "summary": f"{label} ({t_mid / 1000.0:.1f}s)",
                }
            )

    return frames_jpeg, visual_events, detected_utensils


def run_local_pipeline_until_gate(
    recipe_id: str,
    video_path: Path,
    store: RecipeStore,
    cfg: AppConfig,
    transcript_json: dict[str, Any] | None = None,
    stage_delay_s: float = 0.0,
) -> dict[str, Any]:
    """Run full-video pipeline: FFmpeg + ASR + Full-Timeline Scan + Open-Ended Bedrock + 6-Stage CV + Publish."""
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
            "Transcribing full audio stream (Whisper / Transcribe)...", "TRANSCRIBING"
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
                asr_mode = "no-speech visual timeline" if not has_audio else "no spoken words detected"
                asr_json = {
                    "jobName": "no-speech-detected",
                    "results": {"transcripts": [{"transcript": ""}], "items": []},
                }

        if stage_delay_s:
            time.sleep(stage_delay_s)
        _set_stage(store, recipe_id, stages, "TRANSCRIBE", "done", f"Transcript state: {asr_mode}")

        _set_stage(
            store, recipe_id, stages, "DETECT_MOMENTS", "running",
            "Scanning full video timeline (speech + silent visual transitions)...", "ANALYZING"
        )
        vision_agent = CulinaryInsightAgent(config=cfg)
        full_t = (asr_json.get("results", {}).get("transcripts") or [{}])[0].get("transcript", "")
        speech_moments = detect_moments_from_transcript(recipe_id, asr_json)

        dur = max(int(meta.get("duration_ms", 0)), 3000)
        timeline_frames, visual_events, detected_utensils = scan_full_video_timeline(
            video_path=video_path,
            duration_ms=dur,
            max_samples=8,
        )

        open_ended = None
        if not cfg.use_mock_llm and timeline_frames:
            det_dicts = [{"label": lbl} for lbl in detected_utensils]
            open_ended = vision_agent.extract_open_ended_overview(
                transcript_text=full_t,
                representative_frames_bytes=timeline_frames,
                filename=filename,
                user_title=user_title,
                detected_objects=det_dicts,
            )

        moments = merge_open_ended_moments(
            recipe_id=recipe_id,
            base_moments=speech_moments,
            multimodal_extraction=open_ended,
            visual_timeline_events=visual_events,
            duration_ms=dur,
        )
        moments = normalize_detected_moments(
            moments,
            language_hint=asr_json.get("detected_language"),
            config=cfg,
        )

        summary = build_extraction_summary(
            recipe_id,
            asr_json,
            moments,
            video_metadata=meta,
            filename=filename,
            user_title=user_title,
            multimodal_extraction=open_ended,
            detected_utensils=detected_utensils,
        )
        store.update_recipe(
            recipe_id,
            {"extraction_summary": summary.model_dump(), "title": summary.dish_name},
        )
        _set_stage(
            store, recipe_id, stages, "DETECT_MOMENTS", "done",
            f"Dish: {summary.dish_name} · {len(moments)} full-timeline moments"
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
            "Running CV (MediaPipe, YOLO/OpenCV, Pour Physics) + Multimodal Verification..."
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
            if m.source_language == "visual" or m.matched_phrase == "silent_visual_event":
                m.ingredient_guess = vision.ingredient
                if vision.hinglish_phrase:
                    m.hinglish_phrase = vision.hinglish_phrase
                    m.hinglish_text = vision.hinglish_phrase
                if vision.english_translation:
                    m.english_translation = vision.english_translation
                    m.english_text = vision.english_translation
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
                f"Quantified {idx}/{len(moments)} moments ({m.ingredient_guess})"
            )
            if stage_delay_s:
                time.sleep(stage_delay_s * 0.4)

        _set_stage(store, recipe_id, stages, "VISION_READ", "done", f"All {len(moments)} moments quantified")

        _set_stage(
            store, recipe_id, stages, "CONFIDENCE_GATE", "done",
            f"{len(needs_human_ids)} uncertain/sensory moment(s) flagged"
            if needs_human_ids
            else "All moments passed confidence check"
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
    """Run Stage D (RecipeWriterAgent + Guardrails + Publish) once all moments are analyzed."""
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
    dish_title = summary_dict.get("dish_name") or recipe_meta.get("title") or "Uploaded Cooking Recipe"
    cooking_method = summary_dict.get("cooking_method") or "Andaaz Se — Culinary Computer Vision Recipe"
    det_lang = summary_dict.get("detected_language") or summary_dict.get("source_language") or "Hinglish"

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
    if published.detected_language == "Hinglish" and det_lang not in {"", "auto"}:
        published.detected_language = str(det_lang)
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
