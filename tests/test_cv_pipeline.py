"""Tests for the 6-stage Computer Vision Culinary Analyzer pipeline."""

from __future__ import annotations

import cv2
import numpy as np

from backend.cv.pan_analyzer import analyze_pan_frames
from backend.cv.pipeline import run_cv_pipeline_on_frames
from backend.cv.volume_mass import lookup_ingredient_density


def _make_cooking_frame(
    bg_bgr: tuple[int, int, int],
    circle_bgr: tuple[int, int, int] = (210, 210, 210),
    cluster_bgr: tuple[int, int, int] = (245, 240, 250),
) -> bytes:
    img = np.full((240, 320, 3), bg_bgr, dtype=np.uint8)
    # Steel katori rim
    cv2.circle(img, (160, 120), 68, circle_bgr, 3)
    # Ingredient cluster inside ROI
    cv2.ellipse(img, (160, 120), (26, 18), 0, 0, 360, cluster_bgr, -1)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return enc.tobytes()


def test_density_table_supports_recipe_agnostic_ingredients():
    onion = lookup_ingredient_density("ek mutthi pyaaz (onions)")
    salt = lookup_ingredient_density("thoda sa namak")
    assert onion["density_min"] == 0.55
    assert salt["density_max"] == 1.25


def test_cv_pipeline_calibrates_utensil_segments_and_renders_proof():
    frames = [
        _make_cooking_frame((45, 55, 70)),
        _make_cooking_frame((45, 55, 70), cluster_bgr=(250, 245, 255)),
        _make_cooking_frame((45, 55, 70), cluster_bgr=(240, 238, 248)),
    ]
    tel = run_cv_pipeline_on_frames(
        frames_bytes=frames,
        spoken_text="ek mutthi pyaaz daal do",
        moment_type="quantity",
        ingredient_guess="pyaaz (onions)",
        reference_object={"name": "Steel Katori", "volume_ml": 150},
    )
    assert tel.scale.px_per_cm > 1.0
    assert tel.scale.basis in {"utensil_anchor", "hand_biometric"}
    assert tel.segmentation.ingredient_area_px > 100
    assert len(tel.segmentation.annotated_jpeg_bytes) > 1000
    assert tel.volumetric.min_grams > 0
    assert tel.volumetric.max_grams >= tel.volumetric.min_grams
    assert tel.volumetric.gesture_proxy == "cupped_handful"


def test_pan_analyzer_detects_browning_and_sharpest_frame():
    # Transition from pale raw onions to deep golden-brown caramelized onions
    raw_frame = cv2.imdecode(
        np.frombuffer(_make_cooking_frame((180, 175, 190)), np.uint8), cv2.IMREAD_COLOR
    )
    # Slightly blurred mid frame
    mid_frame = cv2.GaussianBlur(raw_frame, (9, 9), 3)
    # Crisp caramelized final frame with glossy specular highlights
    brown_frame = cv2.imdecode(
        np.frombuffer(_make_cooking_frame((35, 75, 130)), np.uint8), cv2.IMREAD_COLOR
    )
    cv2.circle(brown_frame, (150, 110), 10, (250, 250, 250), -1)

    metrics = analyze_pan_frames([raw_frame, mid_frame, brown_frame])
    assert metrics.browning_delta_e > 10.0
    assert metrics.gloss_highlight_ratio > 0.0
    assert metrics.best_frame_index != 1  # skips blurred frame


def test_recipe_agnostic_dal_tadka_moments_and_cv_agent():
    from backend.agents.vision_agent import CulinaryInsightAgent
    from backend.lambdas.moment_detector import detect_moments_from_transcript
    from backend.shared.config import load_config

    dal_transcript = {
        "results": {
            "items": [
                {"type": "pronunciation", "start_time": "1.0", "end_time": "1.3", "alternatives": [{"content": "ek", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "1.3", "end_time": "1.7", "alternatives": [{"content": "mutthi", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "1.7", "end_time": "2.1", "alternatives": [{"content": "pyaaz", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "2.1", "end_time": "2.5", "alternatives": [{"content": "dalo", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "7.0", "end_time": "7.4", "alternatives": [{"content": "thoda", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "7.4", "end_time": "7.7", "alternatives": [{"content": "sa", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "7.7", "end_time": "8.1", "alternatives": [{"content": "namak", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "12.0", "end_time": "12.4", "alternatives": [{"content": "jab", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "12.4", "end_time": "12.7", "alternatives": [{"content": "tak", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "12.7", "end_time": "13.2", "alternatives": [{"content": "golden", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "13.2", "end_time": "13.7", "alternatives": [{"content": "brown", "confidence": "0.95"}]},
            ]
        }
    }
    moments = detect_moments_from_transcript("rec_dal", dal_transcript)
    assert len(moments) == 3
    assert "pyaaz" in moments[0].ingredient_guess
    assert "namak" in moments[1].ingredient_guess
    assert moments[2].type == "visual_cue"

    frames = [_make_cooking_frame((45, 55, 70)), _make_cooking_frame((45, 55, 70))]
    tel = run_cv_pipeline_on_frames(
        frames_bytes=frames,
        spoken_text=moments[0].spoken_text,
        moment_type=moments[0].type,
        ingredient_guess=moments[0].ingredient_guess,
    )
    agent = CulinaryInsightAgent(config=load_config())
    analysis = agent.analyze_moment(
        moment=moments[0],
        family_id="fam_dal",
        frames_bytes=frames,
        cv_telemetry=tel.to_dict(),
        annotated_frame_bytes=tel.segmentation.annotated_jpeg_bytes,
    )
    assert analysis.cv_telemetry is not None
    assert analysis.quantity.min > 0
    assert analysis.quantity.max >= analysis.quantity.min


def test_pau_bajji_dish_inference_and_fallback_never_hardcodes_halwa(tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.lambdas.api_handlers import create_app
    from backend.lambdas.media_processor import resolve_ffmpeg_bin
    from backend.shared.config import AppConfig
    from backend.shared.store import InMemoryRecipeStore

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    cfg = AppConfig(
        aws_region="ap-south-1",
        s3_bucket="test-bucket",
        recipes_table="AndaazSeRecipes",
        moments_table="AndaazSeMoments",
        dadi_units_table="DadiUnits",
        state_machine_arn="",
        bedrock_vision_model_id="apac.amazon.nova-pro-v1:0",
        bedrock_text_model_id="apac.amazon.nova-lite-v1:0",
        bedrock_guardrail_id=None,
        bedrock_guardrail_version=None,
        use_mock_llm=True,
        localstack_endpoint=None,
        transcribe_vocab_name="andaaz-se-hinglish-vocab",
    )
    client = TestClient(create_app(store=InMemoryRecipeStore(), config=cfg))

    import subprocess

    sample_mp4 = tmp_path / "pau_bajji.mp4"
    subprocess.run(
        [
            resolve_ffmpeg_bin("ffmpeg"),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=red:s=320x240:d=6",
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=16000:cl=mono:d=6",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    hdr = {"x-demo-user-id": "family_pav"}
    up = client.post(
        "/recipes/upload-url",
        headers=hdr,
        json={"title": "pau bajji", "filename": "pau_bajji.mp4", "consent_given": True},
    )
    assert up.status_code == 200
    rid = up.json()["recipe_id"]
    client.put(f"/local-upload/{rid}/pau_bajji.mp4", headers=hdr, content=sample_mp4.read_bytes())
    st = client.post(f"/recipes/{rid}/start", headers=hdr)
    assert st.status_code == 200

    res = client.get(f"/recipes/{rid}", headers=hdr).json()
    assert res["extraction_summary"]["dish_name"] == "Pav Bhaji"
    assert res["recipe"]["title"] == "Pav Bhaji"
    assert "gajar" not in res["extraction_summary"]["full_transcript"].lower()
    client.delete(f"/recipes/{rid}", headers=hdr)
