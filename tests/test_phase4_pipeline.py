"""Phase 4 tests: moment detection, Transcribe fallback merge, Confidence Gate, and API/HITL flow."""

from __future__ import annotations

import base64
import shutil
import subprocess
from pathlib import Path

import boto3
import pytest
from fastapi.testclient import TestClient
from moto import mock_aws

from backend.lambdas.api_handlers import create_app
from backend.lambdas.confidence_gate import evaluate_moment_gate
from backend.lambdas.confidence_gate import lambda_handler as gate_handler
from backend.lambdas.media_processor import (
    extract_audio_wav,
    extract_moment_keyframes_and_clip,
    probe_video_metadata,
    resolve_ffmpeg_bin,
)
from backend.lambdas.moment_detector import detect_moments_from_transcript
from backend.lambdas.moment_detector import lambda_handler as detect_handler
from backend.lambdas.pipeline_handlers import (
    publish_handler,
    recipe_generate_handler,
    vision_read_handler,
    wait_for_human_handler,
)
from backend.lambdas.transcribe_service import (
    merge_dual_transcripts,
    timestamp_quality_degraded,
)
from backend.shared.config import AppConfig
from backend.shared.schemas import (
    DetectedMoment,
    GestureAnalysis,
    VisionMomentAnalysis,
    VisionQuantity,
    VisualCue,
)
from backend.shared.store import InMemoryRecipeStore
from demo.gajar_ka_halwa_fixture import build_demo_transcribe_json


def test_moment_detector_catches_hinglish_cues_and_camera_blind():
    transcript = build_demo_transcribe_json()
    moments = detect_moments_from_transcript("rec_demo", transcript)
    assert len(moments) >= 5
    types = {m.type for m in moments}
    assert "quantity" in types
    assert "visual_cue" in types
    assert any(m.is_camera_blind for m in moments)
    assert any("khushboo" in m.spoken_text.lower() for m in moments)


def test_transcribe_dual_merge_fallback():
    degraded = {
        "results": {
            "items": [
                {"type": "pronunciation", "alternatives": [{"content": "thoda", "confidence": "0.3"}]},
                {"type": "pronunciation", "alternatives": [{"content": "ghee", "confidence": "0.2"}]},
            ]
        }
    }
    assert timestamp_quality_degraded(degraded)

    hi_json = {
        "results": {
            "items": [
                {
                    "type": "pronunciation",
                    "start_time": "1.00",
                    "end_time": "1.50",
                    "alternatives": [{"content": "thoda", "confidence": "0.92"}],
                },
                {
                    "type": "pronunciation",
                    "start_time": "1.60",
                    "end_time": "2.10",
                    "alternatives": [{"content": "milt", "confidence": "0.41"}],
                },
            ]
        }
    }
    en_json = {
        "results": {
            "items": [
                {
                    "type": "pronunciation",
                    "start_time": "1.62",
                    "end_time": "2.08",
                    "alternatives": [{"content": "milk", "confidence": "0.95"}],
                }
            ]
        }
    }
    merged = merge_dual_transcripts(hi_json, en_json)
    words = [i["alternatives"][0]["content"] for i in merged["results"]["items"]]
    assert words == ["thoda", "milk"]


def test_confidence_gate_boundary_rules():
    moment = DetectedMoment(
        moment_id="m_1",
        recipe_id="rec_1",
        start_ms=1000,
        end_ms=3000,
        spoken_text="thoda sa ghee dalo",
        ingredient_guess="ghee",
        type="quantity",
    )
    # (10 - 3) / 10 = 0.7 > 0.6 -> NEEDS_HUMAN
    wide_vision = VisionMomentAnalysis(
        moment_id="m_1",
        spoken_phrase="thoda sa ghee dalo",
        ingredient="ghee",
        action="add",
        gesture_analysis=GestureAnalysis(
            hand_or_utensil="spoon pour",
            fill_observation="partially occluded",
            reference_comparison="no reference vessel",
        ),
        quantity=VisionQuantity(min=3, max=10, unit="tbsp", basis="relative"),
        visual_cue=VisualCue(description="Ghee pour", best_frame_index=0),
        confidence="medium",
        evidence=["Partial view"],
    )
    gate = evaluate_moment_gate(moment, wide_vision)
    assert gate.status == "NEEDS_HUMAN"
    assert "wide_quantity_range" in gate.reasons

    # (4 - 2) / 4 = 0.5 <= 0.6 -> VERIFIED
    tight_vision = wide_vision.model_copy(
        update={"quantity": VisionQuantity(min=2, max=4, unit="tbsp", basis="reference_object")}
    )
    assert evaluate_moment_gate(moment, tight_vision).status == "VERIFIED"


def test_end_to_end_pipeline_with_hitl_and_api_routes(monkeypatch):
    monkeypatch.setenv("USE_MOCK_LLM", "true")
    store = InMemoryRecipeStore()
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
    app = create_app(store=store, config=cfg)
    client = TestClient(app)

    # 1. Public Demo Mode accessible to Guest
    demo_resp = client.get("/demo/recipe")
    assert demo_resp.status_code == 200
    demo_data = demo_resp.json()
    assert demo_data["recipe"]["is_demo"] is True
    assert len(demo_data["sample_hitl_review_flow"]) >= 2

    # 2. Guest cannot upload private video
    guest_upload = client.post("/recipes/upload-url", json={"title": "Test", "filename": "a.mp4"})
    assert guest_upload.status_code == 403

    # 3. Authenticated family owner creates upload
    owner_headers = {"x-demo-user-id": "family_alice"}
    up_resp = client.post(
        "/recipes/upload-url",
        headers=owner_headers,
        json={
            "title": "Dadi Halwa Test",
            "filename": "halwa.mp4",
            "reference_object": {"name": "steel tbsp", "volume_ml": 15},
        },
    )
    assert up_resp.status_code == 200
    recipe_id = up_resp.json()["recipe_id"]

    # 4. Run pipeline steps up to Confidence Gate + WaitForTaskToken
    detect_out = detect_handler(
        {"recipe_id": recipe_id, "transcript_json": build_demo_transcribe_json()},
        store=store,
    )
    assert "extraction_summary" in detect_out
    assert len(detect_out["extraction_summary"]["vague_phrases"]) >= 1
    analyzed = [
        vision_read_handler({"recipe_id": recipe_id, "moment": m}, store=store)
        for m in detect_out["moments"]
    ]
    gate_out = gate_handler({"recipe_id": recipe_id, "analyzed_moments": analyzed}, store=store)
    assert gate_out["needs_human"] is True

    wait_for_human_handler(
        {
            "recipe_id": recipe_id,
            "task_token": "tok_dummy_123",
            "needs_human_moment_ids": gate_out["needs_human_moment_ids"],
        },
        store=store,
    )

    # 5. Non-owner cannot view private recipe or confirm HITL
    other_headers = {"x-demo-user-id": "family_bob"}
    assert client.get(f"/recipes/{recipe_id}", headers=other_headers).status_code == 403

    # 6. Owner confirms pending HITL moments (mocking sfn.send_task_success)
    called_tokens: list[str] = []

    class FakeSFN:
        def send_task_success(self, taskToken: str, output: str):
            called_tokens.append(taskToken)

    monkeypatch.setattr(
        "backend.lambdas.api_handlers.make_boto_client",
        lambda service, config=None: FakeSFN(),
    )
    for mid in gate_out["needs_human_moment_ids"]:
        conf_resp = client.post(
            f"/recipes/{recipe_id}/moments/{mid}/confirm",
            headers=owner_headers,
            json={
                "moment_id": mid,
                "confirmed_min": 25.0,
                "confirmed_max": 30.0,
                "unit": "g",
                "ask_dadi_note": "Confirmed by Dadi",
                "confirmed_by": "family_alice",
            },
        )
        assert conf_resp.status_code == 200
    assert called_tokens == ["tok_dummy_123"]

    # 7. Generate & Publish
    with mock_aws():
        s3 = boto3.client("s3", region_name="ap-south-1")
        s3.create_bucket(
            Bucket="test-bucket",
            CreateBucketConfiguration={"LocationConstraint": "ap-south-1"},
        )
        gen_out = recipe_generate_handler({"recipe_id": recipe_id}, store=store)
        pub_out = publish_handler(gen_out, store=store)
        assert pub_out["status"] == "PUBLISHED"

    # 8. Owner runs Pan-Check on published step
    img_b64 = base64.b64encode(b"\xff\xd8\xff\xe0" + b"1" * 40).decode("ascii")
    pan_resp = client.post(
        f"/recipes/{recipe_id}/steps/step_01/pan-check",
        headers=owner_headers,
        json={"image_base64": img_b64, "image_format": "jpeg"},
    )
    assert pan_resp.status_code == 200
    assert pan_resp.json()["status"] in {"ready", "keep_cooking", "needs_attention", "unclear"}

    # 9. Owner deletes their data
    del_resp = client.delete(f"/recipes/{recipe_id}", headers=owner_headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert store.get_recipe(recipe_id) is None


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None and not Path(resolve_ffmpeg_bin("ffmpeg")).exists(),
    reason="ffmpeg not available",
)
def test_ffmpeg_media_extraction_on_generated_mp4(tmp_path: Path):
    sample_mp4 = tmp_path / "sample.mp4"
    subprocess.run(
        [
            resolve_ffmpeg_bin("ffmpeg"),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=orange:s=320x240:d=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=5",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            str(sample_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    meta = probe_video_metadata(sample_mp4)
    assert meta["duration_ms"] >= 4500
    assert meta["resolution"] == "320x240"

    wav_out = tmp_path / "audio.wav"
    extract_audio_wav(sample_mp4, wav_out)
    assert wav_out.exists() and wav_out.stat().st_size > 1000

    media = extract_moment_keyframes_and_clip(
        video_path=sample_mp4,
        out_dir=tmp_path / "m_001",
        start_ms=1000,
        end_ms=3000,
        duration_ms=meta["duration_ms"],
        num_frames=4,
        include_before_after=True,
    )
    assert len(media["frame_paths"]) == 4
    assert all(p.exists() for p in media["frame_paths"])
    assert media["clip_path"].exists()


def test_local_mp4_upload_pipeline_and_demo_media_routes(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("USE_MOCK_LLM", "true")
    store = InMemoryRecipeStore()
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
    app = create_app(store=store, config=cfg)
    client = TestClient(app)

    # Demo media + Polly offline fallback
    frame_res = client.get("/demo/media/m_005/frame_00.jpg")
    assert frame_res.status_code == 200
    assert frame_res.headers["content-type"].startswith("image/jpeg")

    clip_res = client.get("/demo/media/m_005/clip.mp4")
    assert clip_res.status_code == 200
    assert clip_res.headers["content-type"].startswith("video/mp4")

    audio_res = client.post("/demo/audio", json={"lang": "hi"})
    assert audio_res.status_code == 200
    assert audio_res.json()["mode"] == "browser_tts"

    # Generate a real 6s MP4 via FFmpeg and run full local pipeline
    sample_mp4 = tmp_path / "dadi_halwa.mp4"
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
            "sine=frequency=330:duration=6",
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

    owner_headers = {"x-demo-user-id": "family_meera"}
    presign = client.post(
        "/recipes/upload-url",
        headers=owner_headers,
        json={
            "title": "Dadi Live MP4 Test",
            "filename": "dadi_halwa.mp4",
            "consent_given": True,
            "reference_object": {"name": "Steel Katori", "volume_ml": 150},
            "anchor_weights": [{"ingredient": "gajar", "total_amount": 1000, "unit": "g"}],
        },
    )
    assert presign.status_code == 200
    recipe_id = presign.json()["recipe_id"]

    put_res = client.put(
        f"/local-upload/{recipe_id}/dadi_halwa.mp4",
        headers=owner_headers,
        content=sample_mp4.read_bytes(),
    )
    assert put_res.status_code == 200

    start_res = client.post(f"/recipes/{recipe_id}/start", headers=owner_headers)
    assert start_res.status_code == 200
    assert start_res.json()["status"] == "PUBLISHED"

    final_res = client.get(f"/recipes/{recipe_id}", headers=owner_headers)
    assert final_res.status_code == 200
    final_data = final_res.json()
    assert final_data["extraction_summary"]["duration_ms"] >= 5500
    assert len(final_data["moments"]) >= 2
    assert final_data["status"] == "PUBLISHED"
    assert len(final_data["recipe"]["steps"]) >= 2

    # Signed private media URL works directly for browser <img>/<video> tags (200),
    # while unsigned media URL without owner header is still rejected by Cedar (403).
    first_url = next(iter(final_data["signed_urls"].values()))
    rel_signed = first_url.replace("/api", "")
    rel_unsigned = rel_signed.split("?")[0]
    assert client.get(rel_signed).status_code == 200
    assert client.get(rel_unsigned).status_code == 403

    # Clean up via Delete My Data
    assert client.delete(f"/recipes/{recipe_id}", headers=owner_headers).status_code == 200


def test_background_pipeline_exposes_live_stages(tmp_path: Path, monkeypatch):
    import time

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    store = InMemoryRecipeStore()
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
    client = TestClient(create_app(store=store, config=cfg))

    sample_mp4 = tmp_path / "bg_test.mp4"
    subprocess.run(
        [
            resolve_ffmpeg_bin("ffmpeg"),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=orange:s=320x240:d=5",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=330:duration=5",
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

    owner_headers = {"x-demo-user-id": "family_bg"}
    presign = client.post(
        "/recipes/upload-url",
        headers=owner_headers,
        json={"title": "BG Test", "filename": "bg_test.mp4", "consent_given": True},
    )
    recipe_id = presign.json()["recipe_id"]
    client.put(
        f"/local-upload/{recipe_id}/bg_test.mp4",
        headers=owner_headers,
        content=sample_mp4.read_bytes(),
    )
    start_res = client.post(
        f"/recipes/{recipe_id}/start?background=true", headers=owner_headers
    )
    assert start_res.status_code == 200
    assert len(start_res.json()["stages"]) == 8

    final_status = None
    for _ in range(120):
        st = client.get(f"/recipes/{recipe_id}", headers=owner_headers).json()
        final_status = st["status"]
        if final_status in {"PUBLISHED", "FAILED"}:
            break
        time.sleep(0.25)

    assert final_status == "PUBLISHED"
    client.delete(f"/recipes/{recipe_id}", headers=owner_headers)
