"""Stage 2a: Zero-Shot Culinary Object Detection (ONNX YOLO-World / YOLOv8-seg + OpenCV Geometric Utensil Detector)."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:  # pragma: no cover
    ort = None  # type: ignore[assignment]

CULINARY_PROMPTS: tuple[str, ...] = (
    "kadhai",
    "tawa",
    "steel katori",
    "tadka pan",
    "teaspoon",
    "tablespoon",
    "bowl",
    "cup",
)

# Real-world reference dimensions (diameter or bowl/rim span in centimeters)
UTENSIL_DIMENSIONS_CM: dict[str, float] = {
    "kadhai": 24.0,
    "wok": 24.0,
    "tawa": 26.0,
    "griddle": 26.0,
    "steel katori": 9.5,
    "katori": 9.5,
    "tadka pan": 11.5,
    "teaspoon": 3.6,
    "tsp": 3.6,
    "tablespoon": 4.5,
    "tbsp": 4.5,
    "chamach": 4.2,
    "spoon": 4.2,
    "bowl": 14.0,
    "cup": 8.0,
    "glass": 7.5,
}

DEFAULT_ONNX_MODEL_PATH = Path(__file__).resolve().parent / "models" / "culinary_detector.onnx"
_ONNX_LOCK = threading.Lock()
_ONNX_SESSION: Any | None = None
_ONNX_INIT_ATTEMPTED = False


@dataclass
class DetectedCulinaryObject:
    label: str
    confidence: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    diameter_or_span_px: float
    reference_cm: float
    backend: str  # "onnx_yoloworld" | "opencv_geometric"
    mask_contour: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": self.confidence,
            "bbox": list(self.bbox),
            "diameter_or_span_px": self.diameter_or_span_px,
            "reference_cm": self.reference_cm,
            "backend": self.backend,
        }


def resolve_utensil_cm(label: str) -> float:
    lower = label.lower()
    for key, cm in UTENSIL_DIMENSIONS_CM.items():
        if key in lower:
            return cm
    return 9.5


def _get_onnx_session(model_path: Path | None = None) -> Any | None:
    global _ONNX_SESSION, _ONNX_INIT_ATTEMPTED
    target = model_path or Path(os.getenv("CULINARY_ONNX_MODEL_PATH", str(DEFAULT_ONNX_MODEL_PATH)))
    if not target.exists() or ort is None:
        return None
    if _ONNX_SESSION is None and not _ONNX_INIT_ATTEMPTED:
        with _ONNX_LOCK:
            if _ONNX_SESSION is None and not _ONNX_INIT_ATTEMPTED:
                _ONNX_INIT_ATTEMPTED = True
                try:
                    _ONNX_SESSION = ort.InferenceSession(
                        str(target),
                        providers=["CPUExecutionProvider"],
                    )
                except Exception:
                    _ONNX_SESSION = None
    return _ONNX_SESSION


def _letterbox(img: np.ndarray, new_shape: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    scale = min(new_shape / max(h, 1), new_shape / max(w, 1))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape, new_shape, 3), 114, dtype=np.uint8)
    top = (new_shape - nh) // 2
    left = (new_shape - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, scale, left, top


def _decode_onnx_detections(
    outputs: list[np.ndarray],
    orig_shape: tuple[int, int],
    scale: float,
    pad_x: int,
    pad_y: int,
    prompts: tuple[str, ...] = CULINARY_PROMPTS,
    conf_thresh: float = 0.25,
) -> list[DetectedCulinaryObject]:
    """Decode YOLO-World / YOLOv8 / YOLOv8-seg ONNX tensors into DetectedCulinaryObject list."""
    if not outputs:
        return []
    h, w = orig_shape
    raw = outputs[0]
    arr = np.squeeze(raw)
    if arr.ndim != 2:
        return []

    boxes_xywh: list[list[float]] = []
    scores: list[float] = []
    class_ids: list[int] = []

    # Post-NMS format: [N, 6] => [x1, y1, x2, y2, score, cls]
    if arr.shape[1] == 6 and arr.shape[0] <= 300:
        for row in arr:
            sc = float(row[4])
            if sc < conf_thresh:
                continue
            x1 = float((row[0] - pad_x) / max(scale, 1e-6))
            y1 = float((row[1] - pad_y) / max(scale, 1e-6))
            x2 = float((row[2] - pad_x) / max(scale, 1e-6))
            y2 = float((row[3] - pad_y) / max(scale, 1e-6))
            boxes_xywh.append([x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)])
            scores.append(sc)
            class_ids.append(int(row[5]))
    else:
        # Raw YOLOv8 / YOLO-World [4+C(+mask), N] or [N, 4+C]
        if arr.shape[0] < arr.shape[1]:
            arr = arr.T
        num_cols = arr.shape[1]
        num_cls = min(len(prompts), max(1, num_cols - 4))
        for row in arr:
            cls_scores = row[4 : 4 + num_cls]
            cid = int(np.argmax(cls_scores))
            sc = float(cls_scores[cid])
            if sc < conf_thresh:
                continue
            cx, cy, bw, bh = [float(v) for v in row[:4]]
            x1 = (cx - bw / 2.0 - pad_x) / max(scale, 1e-6)
            y1 = (cy - bh / 2.0 - pad_y) / max(scale, 1e-6)
            boxes_xywh.append([x1, y1, bw / max(scale, 1e-6), bh / max(scale, 1e-6)])
            scores.append(sc)
            class_ids.append(cid)

    if not boxes_xywh:
        return []

    keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, 0.45)
    indices = np.array(keep).flatten().tolist() if len(keep) > 0 else []

    results: list[DetectedCulinaryObject] = []
    for idx in indices:
        bx, by, bw, bh = boxes_xywh[idx]
        x1 = max(0, int(round(bx)))
        y1 = max(0, int(round(by)))
        x2 = min(w, int(round(bx + bw)))
        y2 = min(h, int(round(by + bh)))
        if x2 - x1 < 8 or y2 - y1 < 8:
            continue
        cid = class_ids[idx]
        label = prompts[cid] if 0 <= cid < len(prompts) else "bowl"
        span_px = round(float(max(x2 - x1, y2 - y1)), 2)
        results.append(
            DetectedCulinaryObject(
                label=label,
                confidence=round(scores[idx], 3),
                bbox=(x1, y1, x2, y2),
                diameter_or_span_px=span_px,
                reference_cm=resolve_utensil_cm(label),
                backend="onnx_yoloworld",
            )
        )
    return results


def detect_culinary_objects_onnx(
    frame_bgr: np.ndarray,
    model_path: Path | None = None,
    conf_thresh: float = 0.25,
) -> list[DetectedCulinaryObject]:
    """Run ONNX Runtime detection when culinary YOLO-World / YOLOv8-seg weights are available."""
    session = _get_onnx_session(model_path)
    if session is None:
        return []
    inp_meta = session.get_inputs()[0]
    target_sz = int(inp_meta.shape[-1]) if len(inp_meta.shape) == 4 and isinstance(inp_meta.shape[-1], int) else 640
    padded, scale, pad_x, pad_y = _letterbox(frame_bgr, target_sz)
    rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = np.transpose(rgb, (2, 0, 1))[None, ...]
    outputs = session.run(None, {inp_meta.name: tensor})
    return _decode_onnx_detections(
        outputs=outputs,
        orig_shape=frame_bgr.shape[:2],
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_thresh=conf_thresh,
    )


def _bbox_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0:
        return 0.0
    area_a = float(max(1, (a[2] - a[0]) * (a[3] - a[1])))
    area_b = float(max(1, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / (area_a + area_b - inter)


def detect_culinary_objects_cv(
    frame_bgr: np.ndarray,
    reference_hint: str = "",
) -> list[DetectedCulinaryObject]:
    """OpenCV multi-scale circular/elliptical vessel + spoon geometric detector."""
    h, w = frame_bgr.shape[:2]
    min_dim = min(h, w)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)

    candidates: list[DetectedCulinaryObject] = []
    hint = reference_hint.lower()

    # 1. Multi-scale circular rim detector (covers small katori/tadka pan -> large kadhai/tawa)
    scales = [
        (max(14, int(min_dim * 0.07)), max(28, int(min_dim * 0.24)), 34),
        (max(24, int(min_dim * 0.22)), max(48, int(min_dim * 0.46)), 38),
    ]
    for min_r, max_r, param2 in scales:
        if max_r <= min_r:
            continue
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(24, min_dim // 4),
            param1=100,
            param2=param2,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is None:
            continue
        for c in circles[0][:4]:
            cx, cy, r = int(round(c[0])), int(round(c[1])), float(c[2])
            x1, y1 = max(0, int(round(cx - r))), max(0, int(round(cy - r)))
            x2, y2 = min(w, int(round(cx + r))), min(h, int(round(cy + r)))
            if x2 - x1 < 20 or y2 - y1 < 20:
                continue
            diam_px = round(r * 2.0, 2)
            rel = diam_px / max(float(min_dim), 1.0)

            patch_hsv = hsv[y1:y2, x1:x2]
            mean_s = float(np.mean(patch_hsv[..., 1])) if patch_hsv.size else 50.0
            mean_v = float(np.mean(patch_hsv[..., 2])) if patch_hsv.size else 120.0

            if rel >= 0.45:
                if "tawa" in hint or (mean_v < 95 and mean_s < 65):
                    label = "tawa"
                else:
                    label = "kadhai"
                conf = 0.82
            elif rel >= 0.22:
                if "tadka" in hint or mean_v < 110:
                    label = "tadka pan"
                elif mean_s < 80 or "katori" in hint:
                    label = "steel katori"
                else:
                    label = "bowl"
                conf = 0.78
            else:
                if "cup" in hint:
                    label = "cup"
                else:
                    label = "steel katori"
                conf = 0.72

            if hint and any(tok in label for tok in hint.split()):
                conf = min(0.92, conf + 0.08)

            candidates.append(
                DetectedCulinaryObject(
                    label=label,
                    confidence=round(conf, 3),
                    bbox=(x1, y1, x2, y2),
                    diameter_or_span_px=diam_px,
                    reference_cm=resolve_utensil_cm(label),
                    backend="opencv_geometric",
                )
            )

    # 2. Angled elliptical pan/vessel & elongated spoon contour detector
    edges = cv2.Canny(blurred, 55, 145)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_area = float(max(1, h * w))

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        area = float(cv2.contourArea(cnt))
        if area < max(220.0, frame_area * 0.004) or area > frame_area * 0.75:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 16 or bh < 16:
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(hull_area, 1.0)
        aspect = max(bw, bh) / max(float(min(bw, bh)), 1.0)

        # Elongated spoon contour
        if 2.6 <= aspect <= 6.8 and solidity >= 0.62 and area <= frame_area * 0.14:
            bowl_span_px = round(float(min(bw, bh)) * 1.15, 2)
            label = "tablespoon" if bowl_span_px >= min_dim * 0.08 else "teaspoon"
            candidates.append(
                DetectedCulinaryObject(
                    label=label,
                    confidence=0.68,
                    bbox=(bx, by, bx + bw, by + bh),
                    diameter_or_span_px=bowl_span_px,
                    reference_cm=resolve_utensil_cm(label),
                    backend="opencv_geometric",
                    mask_contour=cnt,
                )
            )
            continue

        # Angled elliptical kadhai / bowl rim
        if len(cnt) >= 5 and solidity >= 0.72 and 1.0 <= aspect <= 2.3 and area >= frame_area * 0.03:
            major_px = round(float(max(bw, bh)), 2)
            rel = major_px / max(float(min_dim), 1.0)
            label = "kadhai" if rel >= 0.45 else "bowl"
            candidates.append(
                DetectedCulinaryObject(
                    label=label,
                    confidence=0.7,
                    bbox=(bx, by, bx + bw, by + bh),
                    diameter_or_span_px=major_px,
                    reference_cm=resolve_utensil_cm(label),
                    backend="opencv_geometric",
                    mask_contour=cnt,
                )
            )

    # Non-max deduplication keeping higher confidence detections
    candidates.sort(key=lambda o: o.confidence, reverse=True)
    kept: list[DetectedCulinaryObject] = []
    for cand in candidates:
        if any(_bbox_iou(cand.bbox, existing.bbox) > 0.45 for existing in kept):
            continue
        kept.append(cand)
        if len(kept) >= 5:
            break
    return kept


def detect_culinary_objects(
    frame_bgr: np.ndarray,
    reference_hint: str = "",
    onnx_model_path: Path | None = None,
) -> list[DetectedCulinaryObject]:
    """Run ONNX YOLO-World / YOLOv8-seg when available, merged with OpenCV geometric utensil detection."""
    onnx_hits = detect_culinary_objects_onnx(frame_bgr, model_path=onnx_model_path)
    cv_hits = detect_culinary_objects_cv(frame_bgr, reference_hint=reference_hint)

    if not onnx_hits:
        return cv_hits

    merged = list(onnx_hits)
    for hit in cv_hits:
        if not any(_bbox_iou(hit.bbox, o.bbox) > 0.45 for o in merged):
            merged.append(hit)
    return merged[:6]
