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

MAX_VIDEO_DURATION_MS = 3_600_000  # 60 minutes (supports long 20+ min cooking videos)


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


def probe_video_metadata(video_path: Path | str) -> dict[str, Any]:
    """Run ffprobe on a local path or S3 presigned URL to extract duration_ms, fps, and resolution."""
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
    out = subprocess.check_output(cmd, encoding="utf-8", errors="replace")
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


def has_audio_stream(video_path: Path | str) -> bool:
    """Return True if the video container includes at least one audio stream."""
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
    out = subprocess.check_output(cmd, encoding="utf-8", errors="replace")
    return bool(json.loads(out).get("streams"))


def extract_audio_wav(video_path: Path | str, output_audio_path: Path) -> bool:
    """Extract 16kHz mono WAV audio; return False (and write 0.5s silent WAV) when video has no audio track."""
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


def extract_moment_keyframes_and_clip(
    video_path: Path | str,
    out_dir: Path,
    start_ms: int,
    end_ms: int,
    duration_ms: int,
    num_frames: int = 10,
    include_before_after: bool = False,
    pad_seconds: float = 1.5,
) -> dict[str, Any]:
    """Extract dense sequential keyframes across [start-pad, end+pad] plus a reference clip."""
    out_dir.mkdir(parents=True, exist_ok=True)
    num_frames = max(4, min(12, num_frames))

    win_start_s = max(0.0, (start_ms / 1000.0) - pad_seconds)
    max_s = (
        max(0.1, (duration_ms / 1000.0) - 0.15)
        if duration_ms > 0
        else (end_ms / 1000.0) + pad_seconds
    )
    win_end_s = min(max_s, (end_ms / 1000.0) + pad_seconds)
    if win_end_s <= win_start_s:
        win_end_s = min(max_s, win_start_s + 0.5)

    frame_paths: list[Path] = []
    step = (win_end_s - win_start_s) / max(num_frames - 1, 1)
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

    result: dict[str, Any] = {
        "frame_paths": frame_paths,
        "clip_path": clip_path,
        "before_path": frame_paths[0] if include_before_after and frame_paths else None,
        "after_path": frame_paths[-1] if include_before_after and frame_paths else None,
    }
    return result


def _resolve_s3_video_input(s3: Any, bucket: str, video_key: str, fallback_path: Path) -> str | Path:
    """Prefer S3 presigned URL for HTTP range-seeking; fall back to local download if needed."""
    try:
        url = s3.generate_presigned_url(
            "get_object",
            Params={"Bucket": bucket, "Key": video_key},
            ExpiresIn=900,
        )
        if isinstance(url, str) and url.startswith("http"):
            return url
    except Exception:
        pass
    s3.download_file(bucket, video_key, str(fallback_path))
    return fallback_path


def prepare_handler(
    event: dict[str, Any],
    context: Any = None,
    store: RecipeStore | None = None,
) -> dict[str, Any]:
    """Step Functions PREPARE handler: probes video via S3 range-seek, extracts & uploads 16kHz WAV."""
    cfg = load_config()
    recipe_id = event["recipe_id"]
    video_key = event["video_key"]
    s3 = make_boto_client("s3", cfg)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fallback_video = tmp_dir / "input.mp4"
        audio_path = tmp_dir / "audio.wav"
        video_src = _resolve_s3_video_input(s3, cfg.s3_bucket, video_key, fallback_video)
        try:
            meta = probe_video_metadata(video_src)
            extract_audio_wav(video_src, audio_path)
        except Exception:
            if not fallback_video.exists():
                s3.download_file(cfg.s3_bucket, video_key, str(fallback_video))
            meta = probe_video_metadata(fallback_video)
            extract_audio_wav(fallback_video, audio_path)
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
    """Step Functions EXTRACT_FRAMES handler (supports single-moment Distributed Map or batch mode)."""
    cfg = load_config()
    recipe_id = event["recipe_id"]
    active_store = get_store(store)
    recipe_doc = active_store.get_recipe(recipe_id) or {}
    video_key = event.get("video_key") or recipe_doc.get("video_key", "")
    duration_ms = int(
        (event.get("video_metadata") or recipe_doc.get("video_metadata") or {}).get("duration_ms", 0)
    )
    single_moment = event.get("moment")
    moments = [single_moment] if single_moment else event.get("moments", [])
    s3 = make_boto_client("s3", cfg)

    enriched_moments: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        fallback_video = tmp_dir / "input.mp4"
        video_src = _resolve_s3_video_input(s3, cfg.s3_bucket, video_key, fallback_video)

        for m in moments:
            mid = m["moment_id"]
            moment_dir = tmp_dir / mid
            try:
                media = extract_moment_keyframes_and_clip(
                    video_path=video_src,
                    out_dir=moment_dir,
                    start_ms=int(m["start_ms"]),
                    end_ms=int(m["end_ms"]),
                    duration_ms=duration_ms,
                    num_frames=10,
                    include_before_after=(m.get("type") == "visual_cue"),
                )
            except Exception:
                if not fallback_video.exists():
                    s3.download_file(cfg.s3_bucket, video_key, str(fallback_video))
                media = extract_moment_keyframes_and_clip(
                    video_path=fallback_video,
                    out_dir=moment_dir,
                    start_ms=int(m["start_ms"]),
                    end_ms=int(m["end_ms"]),
                    duration_ms=duration_ms,
                    num_frames=10,
                    include_before_after=(m.get("type") == "visual_cue"),
                )
            keyframe_keys: list[str] = []
            for fp in media["frame_paths"]:
                key = f"recipes/{recipe_id}/moments/{mid}/{fp.name}"
                s3.upload_file(str(fp), cfg.s3_bucket, key)
                keyframe_keys.append(key)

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

    if single_moment:
        return {
            "recipe_id": recipe_id,
            "moment": enriched_moments[0],
        }
    return {
        "recipe_id": recipe_id,
        "moments": enriched_moments,
    }
