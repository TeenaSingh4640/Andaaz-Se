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


def test_recipe_agnostic_dal_tadka_moments_and_cv_agent(monkeypatch):
    from backend.agents.vision_agent import CulinaryInsightAgent
    from backend.lambdas.moment_detector import detect_moments_from_transcript
    from backend.shared.config import load_config

    monkeypatch.setenv("USE_MOCK_LLM", "true")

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
    assert res["extraction_summary"]["dish_name"] == "pau bajji"
    assert res["recipe"]["title"] == "pau bajji"
    # Silent video emits zero fabricated speech words yet still scans the full visual timeline
    assert res["extraction_summary"]["full_transcript"] == ""
    assert "gajar" not in res["extraction_summary"]["full_transcript"].lower()
    assert len(res["moments"]) >= 3
    client.delete(f"/recipes/{rid}", headers=hdr)


def test_zero_shot_culinary_detector_and_onnx_decoder():
    from backend.cv.object_detector import _decode_onnx_detections, detect_culinary_objects

    # Multi-scale frame with both a large kadhai outer rim and inner steel katori + teaspoon contour
    img = np.full((360, 480, 3), (45, 50, 60), dtype=np.uint8)
    cv2.circle(img, (240, 180), 145, (195, 195, 200), 4)  # large kadhai rim
    cv2.circle(img, (125, 140), 54, (225, 225, 235), 3)   # steel katori
    cv2.rectangle(img, (330, 80), (420, 98), (210, 210, 215), -1)  # elongated spoon shape

    objs = detect_culinary_objects(img, reference_hint="steel katori")
    labels = {o.label for o in objs}
    assert any(lbl in labels for lbl in {"kadhai", "tawa", "steel katori", "bowl"})
    assert any(o.reference_cm > 0 and o.diameter_or_span_px >= 20.0 for o in objs)

    # Verify ONNX YOLO post-NMS decoder maps culinary prompt IDs accurately
    fake_post_nms = np.array(
        [
            [[60.0, 40.0, 220.0, 200.0, 0.91, 2.0]],  # index 2 -> steel katori
            [[250.0, 120.0, 560.0, 430.0, 0.87, 0.0]],  # index 0 -> kadhai
        ],
        dtype=np.float32,
    ).reshape(1, 2, 6)
    decoded = _decode_onnx_detections([fake_post_nms], orig_shape=(360, 480), scale=1.0, pad_x=0, pad_y=0)
    assert len(decoded) == 2
    assert {d.label for d in decoded} == {"steel katori", "kadhai"}
    assert all(d.backend == "onnx_yoloworld" for d in decoded)


def test_temporal_pour_physics_distinguishes_thin_drizzle_and_heavy_pour():
    from backend.cv.hand_tracker import analyze_temporal_action_and_pour, detect_hands_in_frames
    from backend.cv.scale_calibrator import ScaleCalibration
    from backend.cv.segmentation import SegmentationResult
    from backend.cv.volume_mass import estimate_volume_and_mass

    def _make_pour_frames(stream_half_w: int, steps: int) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for i in range(steps):
            img = np.full((240, 320, 3), (35, 35, 45), dtype=np.uint8)
            y_pos = 35 + i * 24
            cv2.rectangle(
                img,
                (160 - stream_half_w, y_pos),
                (160 + stream_half_w, min(230, y_pos + 52)),
                (90, 220, 245),
                -1,
            )
            frames.append(img)
        return frames

    scale = ScaleCalibration(
        px_per_cm=12.0,
        basis="utensil_anchor",
        reference_label="Steel Katori",
        reference_cm=9.5,
        reference_px=114.0,
        scale_uncertainty=0.13,
    )
    seg = SegmentationResult(0, 650.0, 0.05, 120.0, (90, 40, 230, 200), b"")

    drizzle_frames = _make_pour_frames(stream_half_w=6, steps=3)
    d_hands = detect_hands_in_frames(drizzle_frames)
    d_temporal = analyze_temporal_action_and_pour(drizzle_frames, d_hands, [1.2, 1.4, 1.3], fps=2.5)
    d_vol = estimate_volume_and_mass(
        "thoda sa ghee dalo", "quantity", "ghee", scale, d_hands[0], seg, [1.2, 1.4, 1.3],
        fps=2.5, temporal_action=d_temporal,
    )

    heavy_frames = _make_pour_frames(stream_half_w=26, steps=7)
    h_hands = detect_hands_in_frames(heavy_frames)
    h_temporal = analyze_temporal_action_and_pour(heavy_frames, h_hands, [2.0] * 7, fps=2.5)
    h_vol = estimate_volume_and_mass(
        "thoda sa ghee dalo", "quantity", "ghee", scale, h_hands[0], seg, [2.0] * 7,
        fps=2.5, temporal_action=h_temporal,
    )

    assert d_temporal.active_pour_frames >= 2
    assert h_temporal.pour_duration_s > d_temporal.pour_duration_s
    assert h_vol.min_grams > d_vol.min_grams
    assert "Pour physics" in h_vol.math_summary


def test_audio_visual_sizzle_and_steam_detection(tmp_path):
    import wave

    from backend.cv.pan_analyzer import analyze_pan_frames

    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    # Synthesize crisp 3.8 kHz + 5.4 kHz tadka splutter signal modulated with crackling impulse bursts
    carrier = 0.25 * np.sin(2 * np.pi * 3800 * t) + 0.22 * np.sin(2 * np.pi * 5400 * t)
    envelopes = np.zeros_like(t)
    for burst_t in np.arange(0.15, 1.9, 0.2):
        idx = int(burst_t * sr)
        width = int(0.03 * sr)
        envelopes[idx : idx + width] = 1.0
    signal = np.clip((carrier * (0.15 + 0.85 * envelopes)) * 32767.0, -32768, 32767).astype(np.int16)

    wav_file = tmp_path / "tadka_sizzle.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(signal.tobytes())

    # Bright rising steam wisps in upper zone + brown tadka pan
    f1 = np.full((240, 320, 3), (45, 75, 120), dtype=np.uint8)
    f1[:95, 50:270] = (230, 232, 235)
    f2 = np.full((240, 320, 3), (40, 65, 110), dtype=np.uint8)
    f2[:95, 50:270] = (195, 198, 202)
    f3 = np.full((240, 320, 3), (32, 55, 95), dtype=np.uint8)
    f3[:95, 50:270] = (242, 244, 246)

    metrics = analyze_pan_frames([f1, f2, f3], audio_wav_path=wav_file, start_ms=0, end_ms=2000)
    assert metrics.audio_sizzle is not None
    assert metrics.audio_sizzle.has_audio_signal is True
    assert metrics.audio_sizzle.acoustic_state == "tadka_splutter"
    assert metrics.audio_sizzle.high_freq_sizzle_ratio >= 0.30
    assert metrics.audio_sizzle.splutter_bursts_per_sec >= 2.0
    assert metrics.steam_haze_score >= 0.30
    assert metrics.sound_cue_detected is not None


def test_hinglish_whisper_prompt_conditioning_and_devanagari_normalization():
    from backend.lambdas.local_asr import HINGLISH_CULINARY_PROMPT, normalize_hinglish_token

    assert "utensils" in HINGLISH_CULINARY_PROMPT
    assert "ingredients" in HINGLISH_CULINARY_PROMPT
    assert "simmering" in HINGLISH_CULINARY_PROMPT
    assert normalize_hinglish_token("थोड़ा") == "thoda"
    assert normalize_hinglish_token("मुट्ठी") == "mutthi"
    assert normalize_hinglish_token("नमक।") == "namak"
    assert normalize_hinglish_token("पाव") == "pav"
    assert normalize_hinglish_token("भाजी") == "bhaji"


def test_open_ended_unlisted_dish_and_category_density():
    from backend.cv.volume_mass import lookup_ingredient_density
    from backend.lambdas.moment_detector import build_extraction_summary, detect_moments_from_transcript

    # Category density inference works for unlisted ingredients
    batter = lookup_ingredient_density("dosa batter")
    assert batter["state"] == "liquid"
    pasta = lookup_ingredient_density("penne pasta")
    assert pasta["category"] == "grains_pasta_legumes"
    parmesan = lookup_ingredient_density("parmesan cheese")
    assert parmesan["category"] == "cheese_dairy_protein"

    # Unlisted Masala Dosa transcript extracts unlisted ingredients cleanly
    dosa_transcript = {
        "results": {
            "items": [
                {"type": "pronunciation", "start_time": "1.0", "end_time": "1.3", "alternatives": [{"content": "pour", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "1.3", "end_time": "1.7", "alternatives": [{"content": "one", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "1.7", "end_time": "2.0", "alternatives": [{"content": "ladle", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "2.0", "end_time": "2.5", "alternatives": [{"content": "fermented", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "2.5", "end_time": "3.0", "alternatives": [{"content": "dosa", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "3.0", "end_time": "3.5", "alternatives": [{"content": "batter", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "6.0", "end_time": "6.4", "alternatives": [{"content": "sprinkle", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "6.4", "end_time": "6.8", "alternatives": [{"content": "sambar", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "6.8", "end_time": "7.2", "alternatives": [{"content": "powder", "confidence": "0.95"}]},
            ]
        }
    }
    moments = detect_moments_from_transcript("rec_dosa", dosa_transcript)
    assert len(moments) >= 1
    assert any("dosa" in m.ingredient_guess or "sambar" in m.ingredient_guess or "fermented" in m.ingredient_guess for m in moments)
    summary = build_extraction_summary("rec_dosa", dosa_transcript, moments, filename="crispy_masala_dosa.mp4")
    assert "Crispy Masala Dosa" in summary.dish_name


def test_speech_vs_vision_mismatch_flagged(monkeypatch):
    from backend.agents.vision_agent import CulinaryInsightAgent
    from backend.shared.config import load_config
    from backend.shared.schemas import DetectedMoment

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    agent = CulinaryInsightAgent(config=load_config())
    moment = DetectedMoment(
        moment_id="m_001",
        recipe_id="rec_mm",
        start_ms=1000,
        end_ms=4000,
        spoken_text="chutki bhar haldi dalo",
        ingredient_guess="haldi (turmeric)",
        type="quantity",
    )
    fake_telemetry = {
        "best_frame_index": 0,
        "scale_calibration": {"px_per_cm": 12.0, "basis": "utensil_anchor", "reference_label": "Steel Katori"},
        "hand_tracking": {"detected": False, "pinch_aperture_px": 0.0},
        "temporal_action": {"action_type": "heavy_pour", "pour_duration_s": 3.4, "container_tilt_deg": 55.0},
        "volumetric": {"min_grams": 28.0, "max_grams": 38.0, "household_equivalent": "2-3 tbsp"},
        "pan_state": {"pan_summary": "Heavy yellow spill"},
    }
    res = agent.analyze_moment(moment, "fam_1", [_make_cooking_frame((45, 55, 70))], cv_telemetry=fake_telemetry)
    assert res.conflicts_with_speech is True
    assert res.speech_mismatch_reason is not None
    assert res.needs_human is True


def test_live_bedrock_mode_open_ended_extraction_and_guardrails(monkeypatch):
    from unittest.mock import MagicMock

    import backend.agents.vision_agent as va_mod
    from backend.lambdas.moment_detector import build_extraction_summary, merge_open_ended_moments
    from backend.shared.config import load_config
    from backend.shared.schemas import OpenEndedMomentCandidate, OpenEndedRecipeExtraction

    monkeypatch.setenv("USE_MOCK_LLM", "false")
    monkeypatch.setenv("BEDROCK_GUARDRAIL_ID", "gr-test-123")
    monkeypatch.setenv("BEDROCK_GUARDRAIL_VERSION", "1")
    cfg = load_config()
    assert cfg.use_mock_llm is False
    assert cfg.bedrock_guardrail_id == "gr-test-123"

    captured_model_kwargs: dict = {}

    class FakeBedrockModel:
        def __init__(self, **kwargs):
            captured_model_kwargs.update(kwargs)

    fake_extraction = OpenEndedRecipeExtraction(
        dish_name="Hyderabadi Chicken Biryani",
        cuisine="Mughlai / Hyderabadi",
        cooking_method="Layered dum slow-cooking with saffron milk and fried onions in heavy handi",
        ingredients=["basmati rice", "marinated chicken", "saffron milk", "mint leaves"],
        utensils=["heavy copper handi", "slotted spoon"],
        cooking_stages=["Parboil basmati rice", "Layer chicken & biryani rice", "Seal handi for dum"],
        open_ended_moments=[
            OpenEndedMomentCandidate(
                approx_timestamp_s=12.5,
                spoken_or_visual_cue="pouring saffron milk in circular swirl over rice",
                ingredient="saffron milk",
                utensil="small bowl",
                moment_type="quantity",
            )
        ],
    )
    fake_agent_instance = MagicMock()
    fake_agent_instance.return_value = MagicMock(structured_output=fake_extraction)

    monkeypatch.setattr(va_mod, "BedrockModel", FakeBedrockModel)
    monkeypatch.setattr(va_mod, "Agent", MagicMock(return_value=fake_agent_instance))

    agent = va_mod.CulinaryInsightAgent(config=cfg)
    extracted = agent.extract_open_ended_overview(
        transcript_text="ab chawal ke upar kesar wala doodh dalenge",
        representative_frames_bytes=[_make_cooking_frame((50, 70, 90))],
        filename="sunday_special.mp4",
    )
    assert extracted is not None
    assert extracted.dish_name == "Hyderabadi Chicken Biryani"
    assert captured_model_kwargs.get("guardrail_id") == "gr-test-123"
    assert captured_model_kwargs.get("guardrail_version") == "1"

    merged_moments = merge_open_ended_moments("rec_biryani", [], extracted, duration_ms=45000)
    assert len(merged_moments) == 1
    assert merged_moments[0].ingredient_guess == "saffron milk"

    summary = build_extraction_summary(
        "rec_biryani",
        {"results": {"transcripts": [{"transcript": "chawal aur kesar doodh"}], "items": []}},
        merged_moments,
        multimodal_extraction=extracted,
    )
    assert summary.dish_name == "Hyderabadi Chicken Biryani"
    assert summary.cuisine == "Mughlai / Hyderabadi"
    assert summary.extraction_mode == "bedrock_multimodal"
    assert "basmati rice" in summary.ingredients_mentioned


def test_frame1_bbox_norm_calibration_locks_px_per_cm():
    from backend.cv.hand_tracker import HandObservation
    from backend.cv.scale_calibrator import calibrate_spatial_scale

    frame = np.full((360, 480, 3), (40, 40, 40), dtype=np.uint8)
    no_hand = [HandObservation(0, False, 0.0, [], [], 0.0, 0.0, 0.5, (100, 100, 300, 300), (240, 180))]
    # User draws box spanning 25% width (120px) over 9.5cm steel katori => ~12.63 px/cm
    cal = calibrate_spatial_scale(
        [frame],
        no_hand,
        reference_object={
            "name": "Medium Steel Katori",
            "expected_cm": 9.5,
            "bbox_norm": [0.25, 0.2, 0.50, 0.5],
        },
    )
    assert cal.basis == "utensil_anchor"
    assert cal.detector_backend == "user_frame1_bbox_lock"
    assert cal.reference_px == 120.0
    assert abs(cal.px_per_cm - round(120.0 / 9.5, 3)) < 0.01
    assert cal.scale_uncertainty == 0.06


def test_recipe_library_and_sse_stream_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.lambdas.api_handlers import create_app
    from backend.shared.config import load_config
    from backend.shared.store import InMemoryRecipeStore

    store = InMemoryRecipeStore()
    store.save_recipe(
        {
            "recipe_id": "rec_lib_test",
            "title": "Masala Dosa",
            "owner_id": "fam_lib",
            "is_demo": False,
            "is_published": True,
            "status": "PUBLISHED",
            "video_key": "recipes/rec_lib_test/raw/dosa.mp4",
            "stages": [],
            "extraction_summary": {"dish_name": "Masala Dosa", "cuisine": "South Indian"},
            "published_recipe": {
                "recipe_id": "rec_lib_test",
                "title": "Masala Dosa",
                "subtitle": "Crisp fermented batter on cast-iron tawa",
                "ingredients": [],
                "steps": [],
                "moments_count": 2,
            },
        }
    )
    monkeypatch.setenv("USE_MOCK_LLM", "true")
    client = TestClient(create_app(store=store, config=load_config()))
    hdr = {"x-demo-user-id": "fam_lib"}

    lib = client.get("/recipes", headers=hdr)
    assert lib.status_code == 200
    titles = [r["title"] for r in lib.json()["recipes"]]
    assert "Masala Dosa" in titles

    status_res = client.get("/recipes/rec_lib_test", headers=hdr).json()
    assert status_res["video_key"] == "recipes/rec_lib_test/raw/dosa.mp4"
    assert status_res["video_key"] in status_res["signed_urls"]

    with client.stream("GET", "/recipes/rec_lib_test/stream?uid=fam_lib") as sse:
        assert sse.status_code == 200
        body = "".join(sse.iter_text())
        assert "data:" in body
        assert '"status": "PUBLISHED"' in body


def test_open_ended_conservative_density_and_live_default(monkeypatch):
    from backend.cv.volume_mass import lookup_ingredient_density
    from backend.shared.config import load_config

    monkeypatch.delenv("USE_MOCK_LLM", raising=False)
    cfg = load_config()
    assert cfg.use_mock_llm is False

    novel = lookup_ingredient_density("toasted nori flakes with yuzu")
    assert novel["density_source"] == "conservative_open_ended"
    assert novel["density_min"] <= 0.45
    assert novel["density_max"] >= 0.95
    assert novel["density_uncertainty_penalty"] >= 0.15


def test_kannada_and_bengali_to_hinglish_conversion():
    from backend.lambdas.moment_detector import build_extraction_summary, detect_moments_from_transcript
    from backend.shared.hinglish_converter import convert_text_to_bilingual

    # Kannada instruction -> Romanized Hinglish + English hint
    kn_text = "ಸ್ವಲ್ಪ ಉಪ್ಪು ಮತ್ತು ಎಣ್ಣೆ ಹಾಕಿರಿ"
    kn_res = convert_text_to_bilingual(kn_text)
    assert kn_res["source_language"] == "kn"
    assert kn_res["hinglish"].isascii()
    assert "thoda sa" in kn_res["hinglish"].lower()
    assert "namak" in kn_res["hinglish"].lower()
    assert "dalo" in kn_res["hinglish"].lower()

    # Bengali instruction -> Romanized Hinglish + English hint
    bn_text = "একটু হলুদ আর তেল দাও"
    bn_res = convert_text_to_bilingual(bn_text)
    assert bn_res["source_language"] == "bn"
    assert bn_res["hinglish"].isascii()
    assert "thoda sa" in bn_res["hinglish"].lower()
    assert "haldi" in bn_res["hinglish"].lower()
    assert "tel" in bn_res["hinglish"].lower()
    assert "dalo" in bn_res["hinglish"].lower()

    # Moment detector + extraction summary on Bengali Transcribe JSON
    bn_transcript = {
        "results": {
            "language_code": "bn-IN",
            "items": [
                {"type": "pronunciation", "start_time": "1.0", "end_time": "1.4", "alternatives": [{"content": "একটু", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "1.4", "end_time": "1.8", "alternatives": [{"content": "হলুদ", "confidence": "0.95"}]},
                {"type": "pronunciation", "start_time": "1.8", "end_time": "2.2", "alternatives": [{"content": "দাও", "confidence": "0.95"}]},
            ],
        }
    }
    moments = detect_moments_from_transcript("rec_bn", bn_transcript)
    assert len(moments) >= 1
    assert moments[0].hinglish_phrase is not None
    assert "haldi" in moments[0].hinglish_phrase.lower()
    assert moments[0].source_language == "bn"

    summary = build_extraction_summary("rec_bn", bn_transcript, moments, filename="aloo_posto.mp4")
    assert summary.source_language == "Bengali"
    assert summary.hinglish_transcript.isascii()
    assert "haldi" in summary.hinglish_transcript.lower()


def test_bilingual_recipe_writer_and_polly_narration(monkeypatch):
    from backend.agents.recipe_agent import RecipeWriterAgent
    from backend.lambdas.confidence_gate import evaluate_moment_gate
    from backend.lambdas.polly_service import build_narration_script
    from backend.shared.config import load_config
    from backend.shared.schemas import (
        CalibratedQuantity,
        DetectedMoment,
        GestureAnalysis,
        VerifiedMoment,
        VisionMomentAnalysis,
        VisionQuantity,
        VisualCue,
    )

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    cfg = load_config()
    moment = DetectedMoment(
        moment_id="m_bn_1",
        recipe_id="rec_bilingual",
        start_ms=1000,
        end_ms=3500,
        spoken_text="একটু হলুদ দাও",
        hinglish_phrase="thoda sa haldi dalo",
        source_language="bn",
        matched_phrase="thoda sa",
        ingredient_guess="turmeric (haldi)",
        type="quantity",
        keyframe_keys=["recipes/rec_bilingual/frames/m_bn_1_0.jpg"],
    )
    vision = VisionMomentAnalysis(
        moment_id="m_bn_1",
        spoken_phrase="একটু হলুদ দাও",
        hinglish_phrase="thoda sa haldi dalo",
        english_translation="Add a little turmeric",
        ingredient="turmeric (haldi)",
        action="add",
        gesture_analysis=GestureAnalysis(
            hand_or_utensil="spoon tip",
            fill_observation="half tsp yellow powder",
            reference_comparison="about 1/2 teaspoon",
        ),
        quantity=VisionQuantity(min=2.0, max=3.0, unit="g", basis="gesture"),
        visual_cue=VisualCue(description="turmeric blooms in warm oil", best_frame_index=0),
        confidence="high",
        evidence=["clear spoon view"],
    )
    gate = evaluate_moment_gate(moment, vision)
    verified = VerifiedMoment(
        moment=moment,
        vision=vision,
        gate=gate,
        calibrated_quantity=CalibratedQuantity(
            min=vision.quantity.min,
            max=vision.quantity.max,
            unit=vision.quantity.unit,
            source="seen",
            confidence=vision.confidence,
        ),
    )
    writer = RecipeWriterAgent(cfg)
    recipe = writer.write_recipe(
        recipe_id="rec_bilingual",
        title="Aloo Posto",
        owner_id="fam_1",
        verified_moments=[verified],
    )
    assert len(recipe.steps) == 1
    step = recipe.steps[0]
    assert step.hinglish_instruction
    assert "haldi" in step.hinglish_instruction.lower()
    assert step.instruction
    assert step.hinglish_cue == "thoda sa haldi dalo"

    hi_script = build_narration_script(recipe, lang="hi")
    assert step.hinglish_instruction in hi_script


def test_multilingual_urdu_kannada_bengali_normalizer_preserves_ranges(monkeypatch):
    from backend.lambdas.hinglish_normalizer import HinglishNormalizer, normalize_detected_moments
    from backend.shared.config import load_config
    from backend.shared.hinglish_converter import convert_text_to_bilingual
    from backend.shared.schemas import DetectedMoment

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    normalizer = HinglishNormalizer(config=load_config())

    # Verify Urdu detection + conversion
    ur = convert_text_to_bilingual("تھوڑا سا نمک اور پیاز ڈالو")
    assert ur["source_language"] == "ur"
    assert ur["hinglish"].isascii()
    assert "namak" in ur["hinglish"].lower()
    assert "pyaaz" in ur["hinglish"].lower()
    assert "dalo" in ur["hinglish"].lower()

    segs = normalizer.normalize_segments(
        [
            {"segment_id": "m_ur", "start_ms": 1000, "end_ms": 3500, "text": "تھوڑا سا گھی 30-45 g کڑاہی میں ڈالو", "language": "ur"},
            {"segment_id": "m_kn", "start_ms": 4000, "end_ms": 6500, "text": "ಸ್ವಲ್ಪ ಉಪ್ಪು ಹಾಕಿರಿ", "language": "kn"},
            {"segment_id": "m_bn", "start_ms": 7000, "end_ms": 9500, "text": "একটু হলুদ দাও", "language": "bn"},
        ]
    )
    assert len(segs) == 3
    assert segs[0].detected_language == "Urdu"
    assert segs[0].original_text == "تھوڑا سا گھی 30-45 g کڑاہی میں ڈالو"
    assert "30-45" in segs[0].hinglish_text
    assert segs[0].start_ms == 1000 and segs[0].end_ms == 3500
    assert segs[1].detected_language == "Kannada"
    assert "namak" in segs[1].hinglish_text.lower()
    assert segs[2].detected_language == "Bengali"
    assert "haldi" in segs[2].hinglish_text.lower()

    dm = DetectedMoment(
        moment_id="m_ur_1",
        recipe_id="rec_ur",
        start_ms=1000,
        end_ms=3500,
        spoken_text="تھوڑا سا نمک ڈالو",
        source_language="ur",
        ingredient_guess="salt",
        type="quantity",
    )
    enriched = normalize_detected_moments([dm], language_hint="ur", config=load_config())
    assert enriched[0].detected_language == "Urdu"
    assert enriched[0].original_text == "تھوڑا سا نمک ڈالو"
    assert enriched[0].hinglish_text and "namak" in enriched[0].hinglish_text.lower()


def test_polly_ssml_builder_and_s3_caching_handler(monkeypatch):
    import io
    from botocore.exceptions import ClientError

    from backend.lambdas import polly_service
    from backend.lambdas.polly_service import (
        build_overview_ssml_and_script,
        build_step_ssml_and_script,
        synthesize_recipe_audio,
    )
    from backend.lambdas.api_handlers import build_demo_bundle
    from backend.shared.config import load_config
    from backend.shared.schemas import PublishedRecipe

    monkeypatch.setenv("USE_MOCK_LLM", "false")
    cfg = load_config()
    recipe = PublishedRecipe.model_validate(build_demo_bundle()["recipe"])

    step_ssml, step_script = build_step_ssml_and_script(recipe.steps[0], lang="hinglish", speed=0.85)
    assert step_ssml.startswith("<speak><prosody rate=\"85%\">")
    assert "<break time=" in step_ssml
    assert "Step 1:" in step_script

    ov_ssml, ov_script = build_overview_ssml_and_script(recipe, lang="hinglish", speed=1.0)
    assert "<speak><prosody rate=\"100%\">" in ov_ssml
    assert len(recipe.ingredients) > 0
    assert recipe.ingredients[0].name.lower() in ov_script.lower()

    # Fake S3 + Polly client verifying Kajal Neural -> Aditi fallback & S3 MP3 caching
    s3_objects: dict[str, bytes] = {}
    polly_calls: list[dict[str, str]] = []

    class FakeS3:
        def head_object(self, Bucket: str, Key: str):
            if Key not in s3_objects:
                raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
            return {"ContentLength": len(s3_objects[Key])}

        def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = ""):
            assert ContentType == "audio/mpeg"
            s3_objects[Key] = Body

        def generate_presigned_url(self, ClientMethod: str, Params: dict, ExpiresIn: int = 3600):
            return f"https://s3.local/{Params['Bucket']}/{Params['Key']}?expires={ExpiresIn}"

    class FakePolly:
        def synthesize_speech(self, **kwargs):
            polly_calls.append({"VoiceId": kwargs["VoiceId"], "Engine": kwargs["Engine"]})
            # Force Kajal neural error first to test automatic Aditi fallback
            if kwargs["VoiceId"] == "Kajal":
                raise ClientError({"Error": {"Code": "ValidationException", "Message": "Neural unavailable"}}, "SynthesizeSpeech")
            return {"AudioStream": io.BytesIO(b"ID3_FAKE_MP3_BYTES")}

    monkeypatch.setattr(
        polly_service,
        "make_boto_client",
        lambda svc, _cfg: FakeS3() if svc == "s3" else FakePolly(),
    )

    first = synthesize_recipe_audio(recipe, lang="hinglish", config=cfg, scope="step", step_index=1, speed=0.85)
    assert first["mode"] == "polly_s3"
    assert first["cached"] is False
    assert "Aditi" in first["voice"]
    assert first["audio_url"].endswith(".mp3?expires=3600")
    calls_after_first = len(polly_calls)
    assert calls_after_first >= 2  # Kajal attempted, Aditi succeeded

    second = synthesize_recipe_audio(recipe, lang="hinglish", config=cfg, scope="step", step_index=1, speed=0.85)
    assert second["mode"] == "polly_s3"
    assert second["cached"] is True
    assert len(polly_calls) == calls_after_first  # Served directly from S3 cache without re-invoking Polly


def test_step_audio_and_overview_api_endpoints(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.lambdas.api_handlers import create_app
    from backend.shared.config import load_config
    from backend.shared.store import InMemoryRecipeStore

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    client = TestClient(create_app(store=InMemoryRecipeStore(), config=load_config()))

    step_res = client.get("/recipes/demo-gajar-ka-halwa/steps/1/audio?lang=hinglish&speed=0.85")
    assert step_res.status_code == 200
    step_json = step_res.json()
    assert step_json["scope"] == "step_01"
    assert "<speak><prosody rate=\"85%\">" in step_json["ssml"]

    ov_res = client.post("/demo/audio", json={"lang": "hinglish", "scope": "overview", "speed": 1.0})
    assert ov_res.status_code == 200
    assert ov_res.json()["scope"] == "overview"

    demo_bundle = client.get("/demo/recipe").json()
    first_mid = demo_bundle["moment_analyses"][0]["moment"]["moment_id"]
    rev_res = client.post("/demo/audio", json={"lang": "hinglish", "scope": "review", "moment_id": first_mid})
    assert rev_res.status_code == 200
    assert f"review_{first_mid}" in rev_res.json()["scope"]


def test_gtts_fallback_and_whisper_asr_lambda_handler(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from backend.lambdas import local_asr, polly_service
    from backend.lambdas.api_handlers import create_app
    from backend.shared.config import load_config
    from backend.shared.store import InMemoryRecipeStore

    # 1) Verify gTTS fallback caches an MP3 locally and serves HTTP 200 via audio-cache endpoint
    monkeypatch.setattr(polly_service, "LOCAL_AUDIO_CACHE_ROOT", tmp_path / "recipes")
    monkeypatch.setattr(polly_service, "_synthesize_gtts_bytes", lambda script, use_hinglish: b"ID3_GTTS_MP3")
    monkeypatch.setenv("USE_MOCK_LLM", "true")
    monkeypatch.setenv("USE_GTTS_LOCAL", "true")

    client = TestClient(create_app(store=InMemoryRecipeStore(), config=load_config()))
    res = client.get("/recipes/demo-gajar-ka-halwa/steps/1/audio?lang=hinglish")
    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "gtts_local"
    assert body["audio_url"] == "/api/recipes/demo-gajar-ka-halwa/audio-cache/step_01_hinglish_gtts.mp3"

    audio_file_res = client.get("/recipes/demo-gajar-ka-halwa/audio-cache/step_01_hinglish_gtts.mp3")
    assert audio_file_res.status_code == 200
    assert audio_file_res.content == b"ID3_GTTS_MP3"

    # 2) Verify Whisper ASR Lambda handler replaces Amazon Transcribe without boto transcribe calls
    out = local_asr.lambda_handler(
        {
            "recipe_id": "rec_w1",
            "transcript_json": {"detected_language": "bn", "results": {"transcripts": [], "items": []}},
        }
    )
    assert out["recipe_id"] == "rec_w1"
    assert out["detected_language"] == "bn"
    assert out["mode"] == "mock"


def test_silent_visual_pour_computes_nonzero_grams_and_hsv_ingredient(monkeypatch):
    from backend.agents.vision_agent import CulinaryInsightAgent
    from backend.cv.pipeline import run_cv_pipeline_on_frames
    from backend.shared.config import load_config
    from backend.shared.schemas import DetectedMoment

    monkeypatch.setenv("USE_MOCK_LLM", "true")
    # Build 4 frames showing red chopped tomato stream dropping into pan
    frames = []
    for k in range(4):
        img = np.full((240, 320, 3), (45, 55, 70), dtype=np.uint8)
        y_top = 40 + k * 22
        cv2.circle(img, (160, 150), 70, (205, 205, 205), 3)
        cv2.ellipse(img, (160, y_top + 25), (26, 36), 0, 0, 360, (25, 30, 225), -1)  # bright red tomatoes in BGR
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        frames.append(enc.tobytes())

    tel = run_cv_pipeline_on_frames(
        frames_bytes=frames,
        spoken_text="Visible ingredient addition / browning shift in pan",
        moment_type="action",
        ingredient_guess="pan contents",
    )
    assert tel.volumetric.max_grams > 0.0

    moment = DetectedMoment(
        moment_id="m_vis_pour",
        recipe_id="rec_silent",
        start_ms=1000,
        end_ms=4000,
        spoken_text="Visible ingredient addition / browning shift in pan",
        source_language="visual",
        ingredient_guess="pan contents",
        type="action",
    )
    vision = CulinaryInsightAgent(config=load_config()).analyze_moment(
        moment=moment,
        family_id="fam_1",
        frames_bytes=frames,
        cv_telemetry=tel.to_dict(),
    )
    assert vision.action == "add"
    assert vision.quantity.min > 0
    assert vision.quantity.max >= vision.quantity.min
    assert "tomato" in vision.ingredient.lower()
    assert vision.hinglish_phrase and "pan mein dalo" in vision.hinglish_phrase.lower()


def test_hinglish_voice_humanizes_tbsp_ranges_and_tone():
    from backend.lambdas.polly_service import build_step_ssml_and_script, humanize_hinglish_for_voice
    from backend.shared.schemas import RecipeStep

    assert humanize_hinglish_for_voice("0.2–1.0 tbsp") == "0.2 se 1.0 bada chamach"
    assert (
        humanize_hinglish_for_voice("1–2 tsp (~5–10 g)")
        == "1 se 2 chota chamach, lagbhag 5 se 10 gram"
    )

    step = RecipeStep(
        step_number=1,
        step_id="step_01",
        title="Add oil",
        instruction="Add 0.2–1.0 tbsp oil to the pan.",
        hinglish_instruction="Ab 0.2–1.0 tbsp tel pan mein dalo.",
        visual_cue_description="Oil shimmers lightly (~10–15 g)",
        moment_id="m_001",
        transcript_snippet="thoda sa tel",
        start_ms=0,
        end_ms=2000,
    )
    ssml, script = build_step_ssml_and_script(step, lang="hinglish", speed=1.0)
    assert "0.2 se 1.0 bada chamach" in script
    assert "chaliye" in script.lower()
    assert "Dhyan se dekhiye" in script
    assert "tbsp" not in script.lower()
    assert "0.2 se 1.0 bada chamach" in ssml


def test_load_dotenv_file_reads_values_without_overwriting(tmp_path, monkeypatch):
    import os

    from backend.shared.config import load_dotenv_file

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nTEST_DOTENV_FOO=bar\nexport TEST_DOTENV_QUOTED='baz qux'\nTEST_DOTENV_KEEP=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_DOTENV_FOO", raising=False)
    monkeypatch.delenv("TEST_DOTENV_QUOTED", raising=False)
    monkeypatch.setenv("TEST_DOTENV_KEEP", "from_env")

    assert load_dotenv_file(env_file, force=True) is True
    assert os.environ["TEST_DOTENV_FOO"] == "bar"
    assert os.environ["TEST_DOTENV_QUOTED"] == "baz qux"
    assert os.environ["TEST_DOTENV_KEEP"] == "from_env"
