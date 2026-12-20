"""FFmpeg/FFprobe media preparation and moment keyframe/clip extraction Lambdas."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from backend.shared.aws_clients import make_boto_client
from backend.shared.config import load_config
from backend.shared.store import RecipeStore, get_store

MAX_VIDEO_DURATION_MS = 180_000


def resolve_ffmpeg_bin(tool_name: str = "ffmpeg") -> str:
    """Locate ffmpeg/ffprobe on PATH or in workspace .tools/ffmpeg."""
    found = shutil.which(tool_name)
    if found:
        return found
    tools_root = Path(__file__).resolve().parents[2] / ".tools" / "ffmpeg"
    if tools_root.exists():
        exe_name = f"{tool_name}.exe" if Path("C:/").exists() else tool_name
        matches = list(tools_root.rglob(exe_name))
        if matches:
            return str(matches[0])
    return tool_name


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Run ffprobe (or OpenCV VideoCapture fallback) to extract duration_ms, fps, and resolution."""
    try:
        cmd = [
            resolve_ffmpeg_bin("ffprobe"),
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(video_path),
        ]
        out = subprocess.check_output(cmd, text=True)
        data = json.loads(out)
        video_stream = next(
            (s for s in data.get("streams", []) if s.get("codec_type") == "video"),
            {},
        )
        has_audio = any(s.get("codec_type") == "audio" for s in data.get("streams", []))
        duration_s = float(data.get("format", {}).get("duration") or video_stream.get("duration") or 0)
        fps_raw = video_stream.get("r_frame_rate", "30/1")
        num, den = (fps_raw.split("/") + ["1"])[:2]
        fps = round(float(num) / max(float(den), 1.0), 2)
        return {
            "duration_ms": int(round(duration_s * 1000)),
            "fps": fps,
            "resolution": f"{video_stream.get('width', 0)}x{video_stream.get('height', 0)}",
            "has_audio": has_audio,
        }
    except FileNotFoundError:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        cap.release()
        duration_ms = int(round((frames / max(fps, 1.0)) * 1000)) if frames > 0 else 10_000
        return {
            "duration_ms": duration_ms,
            "fps": round(fps, 2),
            "resolution": f"{w}x{h}",
            "has_audio": False,
        }


def has_audio_stream(video_path: Path) -> bool:
    """Return True if the video container includes at least one audio stream."""
    try:
        cmd = [
            resolve_ffmpeg_bin("ffprobe"),
            "-v",
            "quiet",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(video_path),
        ]
        out = subprocess.check_output(cmd, text=True)
        return bool(json.loads(out).get("streams"))
    except FileNotFoundError:
        return False


def extract_audio_wav(video_path: Path, output_audio_path: Path) -> bool:
    """Extract 16kHz mono WAV audio; return False (and write 0.5s silent WAV) when video has no audio track."""
    try:
        if not has_audio_stream(video_path):
            silent_cmd = [
                resolve_ffmpeg_bin("ffmpeg"),
                "-y",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=16000:cl=mono",
                "-t",
                "0.5",
                "-acodec",
                "pcm_s16le",
                str(output_audio_path),
            ]
            subprocess.run(silent_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            return False

        cmd = [
            resolve_ffmpeg_bin("ffmpeg"),
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            str(output_audio_path),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        return True
    except FileNotFoundError:
        import wave

        output_audio_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_audio_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 8000)
        return False


def extract_moment_keyframes_and_clip(
    video_path: Path,
    out_dir: Path,
    start_ms: int,
    end_ms: int,
    duration_ms: int,
    num_frames: int = 6,
    include_before_after: bool = False,
) -> dict[str, Any]:
    """Extract dense sequential keyframes across [start-3s, end+3s] plus a 6-second reference clip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_frames = max(4, min(8, num_frames))

    win_start_s = max(0.0, (start_ms / 1000.0) - 3.0)
    max_s = (
        max(0.1, (duration_ms / 1000.0) - 0.15)
        if duration_ms > 0
        else (end_ms / 1000.0) + 3.0
    )
    win_end_s = min(max_s, (end_ms / 1000.0) + 3.0)
    if win_end_s <= win_start_s:
        win_end_s = min(max_s, win_start_s + 0.5)

    frame_paths: list[Path] = []
    step = (win_end_s - win_start_s) / max(num_frames - 1, 1)
    clip_path: Path | None = None
    try:
        for idx in range(num_frames):
            ts = win_start_s + idx * step
            fp = out_dir / f"frame_{idx:02d}.jpg"
            subprocess.run(
                [
                    resolve_ffmpeg_bin("ffmpeg"),
                    "-y",
                    "-ss",
                    f"{ts:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "3",
                    str(fp),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            frame_paths.append(fp)

        clip_len = min(6.0, max(1.0, win_end_s - win_start_s))
        clip_path = out_dir / "clip.mp4"
        subprocess.run(
            [
                resolve_ffmpeg_bin("ffmpeg"),
                "-y",
                "-ss",
                f"{win_start_s:.3f}",
                "-t",
                f"{clip_len:.3f}",
                "-i",
                str(video_path),
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except FileNotFoundError:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        frame_paths = []
        for idx in range(num_frames):
            ts_ms = (win_start_s + idx * step) * 1000.0
            cap.set(cv2.CAP_PROP_POS_MSEC, ts_ms)
            ok, frame = cap.read()
            if ok and frame is not None:
                fp = out_dir / f"frame_{idx:02d}.jpg"
                cv2.imwrite(str(fp), frame)
                frame_paths.append(fp)
        cap.release()
        clip_path = None

    result: dict[str, Any] = {
        "frame_paths": frame_paths,
        "clip_path": clip_path,
        "before_path": frame_paths[0] if include_before_after and frame_paths else None,
        "after_path": frame_paths[-1] if include_before_after and frame_paths else None,
    }
    return result


def prepare_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions PREPARE handler: downloads video from S3, probes metadata, uploads audio."""
    cfg = load_config()
    recipe_id = event["recipe_id"]
    video_key = event["video_key"]
    s3 = make_boto_client("s3", cfg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        video_path = tmp_dir / "input.mp4"
        audio_path = tmp_dir / "audio.wav"
        s3.download_file(cfg.s3_bucket, video_key, str(video_path))
        meta = probe_video_metadata(video_path)
        extract_audio_wav(video_path, audio_path)
        audio_key = f"recipes/{recipe_id}/audio.wav"
        s3.upload_file(str(audio_path), cfg.s3_bucket, audio_key)

    get_store(store).update_recipe(
        recipe_id,
        {"status": "TRANSCRIBING", "video_metadata": meta, "audio_key": audio_key},
    )
    return {
        "recipe_id": recipe_id,
        "video_key": video_key,
        "audio_key": audio_key,
        "video_metadata": meta,
    }


def extract_frames_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions EXTRACT_FRAMES handler: extracts 4-6 keyframes + 6s clip per moment."""
    cfg = load_config()
    recipe_id = event["recipe_id"]
    video_key = event["video_key"]
    duration_ms = int(event.get("video_metadata", {}).get("duration_ms", 0))
    moments = event.get("moments", [])
    s3 = make_boto_client("s3", cfg)
    active_store = get_store(store)

    enriched_moments: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        video_path = tmp_dir / "input.mp4"
        s3.download_file(cfg.s3_bucket, video_key, str(video_path))

        for m in moments:
            mid = m["moment_id"]
            moment_dir = tmp_dir / mid
            media = extract_moment_keyframes_and_clip(
                video_path=video_path,
                out_dir=moment_dir,
                start_ms=int(m["start_ms"]),
                end_ms=int(m["end_ms"]),
                duration_ms=duration_ms,
                num_frames=5,
                include_before_after=(m.get("type") == "visual_cue"),
            )
            keyframe_keys: list[str] = []
            for fp in media["frame_paths"]:
                key = f"recipes/{recipe_id}/moments/{mid}/{fp.name}"
                s3.upload_file(str(fp), cfg.s3_bucket, key)
                keyframe_keys.append(key)

            clip_key = None
            if media.get("clip_path") and Path(media["clip_path"]).exists():
                clip_key = f"recipes/{recipe_id}/moments/{mid}/clip.mp4"
                s3.upload_file(str(media["clip_path"]), cfg.s3_bucket, clip_key)

            updated = dict(m)
            updated["keyframe_keys"] = keyframe_keys
            updated["clip_key"] = clip_key
            if media["before_path"]:
                updated["before_frame_key"] = keyframe_keys[0]
                updated["after_frame_key"] = keyframe_keys[-1]

            active_store.save_moment(updated)
            enriched_moments.append(updated)

    return {
        "recipe_id": recipe_id,
        "moments": enriched_moments,
    }
