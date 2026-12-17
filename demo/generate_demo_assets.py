"""Generate real playable 6s MP4 clips, sequential JPEGs, and CV-annotated proof JPEGs for Demo Mode."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import numpy as np

from backend.cv.pipeline import run_cv_pipeline_on_frames
from backend.lambdas.media_processor import resolve_ffmpeg_bin

DEMO_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

# Distinct cooking-stage visual palettes + ingredient clusters representing each stage
DEMO_MOMENT_SPECS = {
    "m_001": ("0xD49B27", "0xF3D06B", "ghee", "ab thoda sa ghee dalo", "quantity"),
    "m_002": ("0xC83E2B", "0xE85D3F", "gajar (carrots)", "aur kaddukas gajar dalo", "action"),
    "m_003": ("0x8E2419", "0xB33925", "gajar and ghee", "jab tak rang badal jaye aur khushboo aaye", "visual_cue"),
    "m_004": ("0xE9D5B5", "0xD37B5C", "milk (doodh)", "ab doodh dalo dheemi aanch par pakao", "action"),
    "m_005": ("0xF5EFE6", "0xA83B28", "sugar (cheeni)", "ek mutthi cheeni daal do", "quantity"),
    "m_006": ("0x7C1D13", "0xDAA520", "ghee & elaichi", "chutki bhar elaichi dalo jab tak ghee alag ho jaye", "visual_cue"),
}


def ensure_demo_assets(force_regen: bool = False) -> Path:
    """Create demo MP4 clips, 4 chronological JPEG frames, and CV-annotated proof per moment."""
    ffmpeg = resolve_ffmpeg_bin("ffmpeg")
    DEMO_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    for mid, (bg_hex, accent_hex, ingredient, spoken, mtype) in DEMO_MOMENT_SPECS.items():
        mdir = DEMO_ASSETS_DIR / mid
        mdir.mkdir(parents=True, exist_ok=True)
        clip_path = mdir / "clip.mp4"
        frame_paths = [mdir / f"frame_{i:02d}.jpg" for i in range(4)]
        proof_path = mdir / "annotated_proof.jpg"

        if not force_regen and clip_path.exists() and proof_path.exists() and all(fp.exists() for fp in frame_paths):
            continue

        subprocess.run(
            [
                ffmpeg,
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"color=c={bg_hex}:s=480x270:d=6:r=24",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=220:duration=6",
                "-vf",
                f"drawbox=x=110:y=35:w=260:h=200:color={accent_hex}@0.88:t=fill,"
                f"drawbox=x=175:y=75:w=130:h=110:color=0xFFF8EE@0.85:t=fill",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-movflags",
                "+faststart",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        frames_bytes: list[bytes] = []
        for idx, fp in enumerate(frame_paths):
            ts = 0.5 + idx * 1.4
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(clip_path),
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
            # Overlay crisp circular reference rim on JPEG so HoughCircles + CV segmentation lock cleanly
            img = cv2.imread(str(fp))
            if img is not None:
                cv2.circle(img, (240, 135), 88, (220, 220, 220), 3)
                cv2.ellipse(img, (240, 135), (34 + idx * 2, 24 + idx), 0, 0, 360, (248, 244, 240), -1)
                cv2.imwrite(str(fp), img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            frames_bytes.append(fp.read_bytes())

        tel = run_cv_pipeline_on_frames(
            frames_bytes=frames_bytes,
            spoken_text=spoken,
            moment_type=mtype,
            ingredient_guess=ingredient,
            reference_object={"name": "Medium Steel Katori", "volume_ml": 150},
        )
        proof_path.write_bytes(tel.segmentation.annotated_jpeg_bytes)

    return DEMO_ASSETS_DIR


if __name__ == "__main__":
    out = ensure_demo_assets(force_regen=True)
    print(f"Generated demo CV + media assets under {out}")
