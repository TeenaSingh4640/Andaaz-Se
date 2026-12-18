"""Stage 5: Audio-Visual Pan-State, Smoke/Steam & Spectral Sizzle/Splutter Analysis."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class AudioSizzleMetrics:
    has_audio_signal: bool
    acoustic_state: str  # "tadka_splutter" | "active_simmer_fry" | "gentle_heat" | "silent_or_no_audio"
    rms_db: float
    spectral_centroid_hz: float
    high_freq_sizzle_ratio: float
    splutter_bursts_per_sec: float
    audio_cue_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_audio_signal": self.has_audio_signal,
            "acoustic_state": self.acoustic_state,
            "rms_db": self.rms_db,
            "spectral_centroid_hz": self.spectral_centroid_hz,
            "high_freq_sizzle_ratio": self.high_freq_sizzle_ratio,
            "splutter_bursts_per_sec": self.splutter_bursts_per_sec,
            "audio_cue_summary": self.audio_cue_summary,
        }


@dataclass
class PanStateMetrics:
    best_frame_index: int
    sharpness_laplacian_var: float
    edge_density: float
    gloss_highlight_ratio: float
    mean_lab_l: float
    mean_lab_a: float
    mean_lab_b: float
    browning_delta_e: float
    pan_summary: str
    steam_haze_score: float = 0.0
    thermal_shimmer_score: float = 0.0
    sound_cue_detected: str | None = None
    audio_sizzle: AudioSizzleMetrics | None = None


def _center_pan_roi(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    y1, y2 = int(h * 0.18), int(h * 0.85)
    x1, x2 = int(w * 0.18), int(w * 0.82)
    return frame_bgr[y1:y2, x1:x2]


def _upper_steam_roi(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    y1, y2 = 0, max(16, int(h * 0.42))
    x1, x2 = int(w * 0.15), int(w * 0.85)
    return frame_bgr[y1:y2, x1:x2]


def analyze_audio_sizzle_window(
    audio_wav_path: Path | str | None,
    start_ms: int = 0,
    end_ms: int = 0,
) -> AudioSizzleMetrics:
    """Compute FFT spectral sizzle ratio (2.2-7.8 kHz), centroid, and splutter bursts on 16kHz WAV."""
    if not audio_wav_path:
        return AudioSizzleMetrics(False, "silent_or_no_audio", -90.0, 0.0, 0.0, 0.0, None)
    wav_path = Path(audio_wav_path)
    if not wav_path.exists():
        return AudioSizzleMetrics(False, "silent_or_no_audio", -90.0, 0.0, 0.0, 0.0, None)

    try:
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            n_ch = wf.getnchannels()
            n_frames = wf.getnframes()
            if n_frames <= 0 or sr <= 0:
                return AudioSizzleMetrics(False, "silent_or_no_audio", -90.0, 0.0, 0.0, 0.0, None)

            win_start_ms = max(0, start_ms - 1500)
            win_end_ms = end_ms + 1500 if end_ms > start_ms else int((n_frames / sr) * 1000)
            s_idx = min(n_frames - 1, int((win_start_ms / 1000.0) * sr))
            e_idx = max(s_idx + min(n_frames - s_idx, sr // 2), min(n_frames, int((win_end_ms / 1000.0) * sr)))
            wf.setpos(s_idx)
            raw = wf.readframes(max(1, e_idx - s_idx))
    except Exception:
        return AudioSizzleMetrics(False, "silent_or_no_audio", -90.0, 0.0, 0.0, 0.0, None)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_ch > 1 and len(samples) >= n_ch:
        samples = samples.reshape(-1, n_ch).mean(axis=1)
    if len(samples) < 512:
        return AudioSizzleMetrics(False, "silent_or_no_audio", -90.0, 0.0, 0.0, 0.0, None)

    rms = float(np.sqrt(np.mean(samples ** 2)))
    if rms < 0.002:
        return AudioSizzleMetrics(False, "silent_or_no_audio", -60.0, 0.0, 0.0, 0.0, None)

    rms_db = round(float(20.0 * np.log10(max(rms, 1e-6))), 1)
    n_fft = 512
    hop = 256
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    hf_mask = (freqs >= 2200.0) & (freqs <= min(7800.0, sr * 0.49))

    hf_ratios: list[float] = []
    centroids: list[float] = []
    flux_series: list[float] = []
    prev_mag: np.ndarray | None = None

    for start in range(0, len(samples) - n_fft + 1, hop):
        frame = samples[start : start + n_fft] * window
        mag = np.abs(np.fft.rfft(frame))
        power = mag ** 2
        total_p = float(np.sum(power)) + 1e-9
        hf_ratios.append(float(np.sum(power[hf_mask])) / total_p)
        centroids.append(float(np.sum(freqs * mag) / (float(np.sum(mag)) + 1e-9)))
        if prev_mag is not None:
            diff = np.maximum(mag - prev_mag, 0.0)
            flux_series.append(float(np.mean(diff)))
        prev_mag = mag

    hf_ratio = round(float(np.mean(hf_ratios)) if hf_ratios else 0.0, 3)
    centroid_hz = round(float(np.mean(centroids)) if centroids else 0.0, 1)

    dur_s = max(len(samples) / float(sr), 0.25)
    bursts = 0
    if flux_series:
        flux_arr = np.array(flux_series, dtype=np.float32)
        thresh = max(float(np.median(flux_arr)) * 2.6, 0.05)
        cooldown_frames = max(1, int(0.08 * sr / hop))
        last_burst = -cooldown_frames
        for idx, val in enumerate(flux_arr):
            if val > thresh and (idx - last_burst) >= cooldown_frames:
                bursts += 1
                last_burst = idx
    bursts_per_sec = round(bursts / dur_s, 2)

    if hf_ratio >= 0.30 and bursts_per_sec >= 2.0:
        state = "tadka_splutter"
        summary = f"Crackle/splutter detected ({bursts_per_sec}/s bursts, HF {int(hf_ratio * 100)}%)"
    elif hf_ratio >= 0.24 and rms_db > -36.0:
        state = "active_simmer_fry"
        summary = f"Continuous oil/liquid simmer detected ({centroid_hz:.0f} Hz centroid, {rms_db} dB)"
    else:
        state = "gentle_heat"
        summary = None

    return AudioSizzleMetrics(
        has_audio_signal=True,
        acoustic_state=state,
        rms_db=rms_db,
        spectral_centroid_hz=centroid_hz,
        high_freq_sizzle_ratio=hf_ratio,
        splutter_bursts_per_sec=bursts_per_sec,
        audio_cue_summary=summary,
    )


def analyze_pan_frames(
    frames_bgr: list[np.ndarray],
    audio_wav_path: Path | str | None = None,
    start_ms: int = 0,
    end_ms: int = 0,
) -> PanStateMetrics:
    """Compute LAB browning, gloss ratio, steam/smoke haze, thermal shimmer, and audio sizzle state."""
    audio_metrics = analyze_audio_sizzle_window(audio_wav_path, start_ms=start_ms, end_ms=end_ms)

    if not frames_bgr:
        return PanStateMetrics(
            best_frame_index=0,
            sharpness_laplacian_var=0.0,
            edge_density=0.0,
            gloss_highlight_ratio=0.0,
            mean_lab_l=0.0,
            mean_lab_a=0.0,
            mean_lab_b=0.0,
            browning_delta_e=0.0,
            pan_summary="No frames provided for pan analysis.",
            audio_sizzle=audio_metrics,
            sound_cue_detected=audio_metrics.audio_cue_summary,
        )

    sharpness_scores: list[float] = []
    lab_means: list[tuple[float, float, float]] = []
    gloss_ratios: list[float] = []
    edge_densities: list[float] = []
    steam_wisps: list[float] = []
    prev_upper_gray: np.ndarray | None = None
    prev_center_gray: np.ndarray | None = None
    shimmer_diffs: list[float] = []

    for frame in frames_bgr:
        roi = _center_pan_roi(frame)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        sharpness_scores.append(sharp)

        edges = cv2.Canny(gray, 70, 160)
        edge_densities.append(float(np.count_nonzero(edges)) / max(float(edges.size), 1.0))

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        gloss_mask = (hsv[..., 2] >= 215) & (hsv[..., 1] <= 65)
        gloss_ratios.append(float(np.count_nonzero(gloss_mask)) / max(float(gray.size), 1.0))

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        lab_means.append(
            (
                float(np.mean(lab[..., 0])),
                float(np.mean(lab[..., 1])),
                float(np.mean(lab[..., 2])),
            )
        )

        # Visual steam / smoke wisps: bright low-saturation region rising in upper zone + frame diff
        upper = _upper_steam_roi(frame)
        upper_hsv = cv2.cvtColor(upper, cv2.COLOR_BGR2HSV)
        wisp_mask = (upper_hsv[..., 1] <= 48) & (upper_hsv[..., 2] >= 165)
        wisp_frac = float(np.count_nonzero(wisp_mask)) / max(float(wisp_mask.size), 1.0)
        upper_gray = cv2.cvtColor(upper, cv2.COLOR_BGR2GRAY)
        if prev_upper_gray is not None and upper_gray.shape == prev_upper_gray.shape:
            rise_diff = float(np.mean(np.abs(upper_gray.astype(np.float32) - prev_upper_gray.astype(np.float32))))
            steam_wisps.append(min(1.0, wisp_frac * 0.65 + (rise_diff / 40.0) * 0.55))
        else:
            steam_wisps.append(wisp_frac * 0.5)
        prev_upper_gray = upper_gray

        if prev_center_gray is not None and gray.shape == prev_center_gray.shape:
            shimmer_diffs.append(
                float(np.mean(np.abs(gray.astype(np.float32) - prev_center_gray.astype(np.float32)))) / 255.0
            )
        prev_center_gray = gray

    best_idx = int(np.argmax(sharpness_scores))
    first_l, first_a, first_b = lab_means[0]
    last_l, last_a, last_b = lab_means[-1]
    delta_e = round(
        float(np.sqrt((last_l - first_l) ** 2 + (last_a - first_a) ** 2 + (last_b - first_b) ** 2)),
        2,
    )

    best_sharp = round(sharpness_scores[best_idx], 2)
    best_edge = round(edge_densities[best_idx], 4)
    best_gloss = round(gloss_ratios[best_idx], 4)
    steam_haze = round(float(np.max(steam_wisps)) if steam_wisps else 0.0, 3)
    shimmer = round(float(np.mean(shimmer_diffs)) if shimmer_diffs else 0.0, 4)
    l_val, a_val, b_val = [round(v, 1) for v in lab_means[best_idx]]

    cues: list[str] = []
    if audio_metrics.audio_cue_summary:
        cues.append(audio_metrics.audio_cue_summary)
    if delta_e >= 6.0:
        cues.append(f"Noticeable LAB color transition (ΔE={delta_e})")
    if best_gloss >= 0.04:
        cues.append(f"Visible surface sheen/oil gloss ({best_gloss * 100:.1f}%)")
    if steam_haze >= 0.35:
        cues.append(f"Visible rising steam/smoke haze (index={steam_haze})")
    if best_edge >= 0.05:
        cues.append(f"Rich granular texture density ({best_edge * 100:.1f}%)")
    if not cues:
        cues.append(f"Uniform pan surface (LAB L={l_val}, gloss={best_gloss * 100:.1f}%)")

    sound_cue = audio_metrics.audio_cue_summary
    if sound_cue is None and steam_haze >= 0.45 and shimmer >= 0.03:
        sound_cue = f"Visual steam & bubble simmer detected (haze={steam_haze}, shimmer={shimmer})"

    return PanStateMetrics(
        best_frame_index=best_idx,
        sharpness_laplacian_var=best_sharp,
        edge_density=best_edge,
        gloss_highlight_ratio=best_gloss,
        mean_lab_l=l_val,
        mean_lab_a=a_val,
        mean_lab_b=b_val,
        browning_delta_e=delta_e,
        pan_summary="; ".join(cues),
        steam_haze_score=steam_haze,
        thermal_shimmer_score=shimmer,
        sound_cue_detected=sound_cue,
        audio_sizzle=audio_metrics,
    )
