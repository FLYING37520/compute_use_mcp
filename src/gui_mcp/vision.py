from __future__ import annotations

import ctypes
import math
import os
import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mss
import numpy as np
import onnxruntime as ort
from rapidocr import RapidOCR

from .models import BBox, Bounds, Element, Point


def enable_per_monitor_dpi_awareness() -> str:
    if os.name != "nt":
        return "unsupported"
    try:
        result = ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return "per-monitor-v2" if result else "already-set"
    except (AttributeError, OSError):
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
            return "per-monitor"
        except (AttributeError, OSError):
            return "system"


def normalize_text(value: str, case_sensitive: bool = False) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized if case_sensitive else normalized.casefold()


def bbox_iou(a: BBox, b: BBox) -> float:
    left = max(a.left, b.left)
    top = max(a.top, b.top)
    right = min(a.right, b.right)
    bottom = min(a.bottom, b.bottom)
    intersection = max(0, right - left) * max(0, bottom - top)
    if intersection == 0:
        return 0.0
    union = a.width * a.height + b.width * b.height - intersection
    return intersection / union if union else 0.0


def center_distance(a: BBox, b: BBox) -> float:
    return math.hypot(a.center.x - b.center.x, a.center.y - b.center.y)


def match_text(value: str, query: str, mode: str, case_sensitive: bool) -> bool:
    candidate = normalize_text(value, case_sensitive)
    needle = normalize_text(query, case_sensitive)
    if mode == "exact":
        return candidate == needle
    if mode == "contains":
        return needle in candidate
    if mode == "regex":
        flags = 0 if case_sensitive else re.IGNORECASE
        return re.search(query, value, flags) is not None
    raise ValueError("match must be one of exact, contains, or regex")


@dataclass(slots=True)
class CapturedFrame:
    image: np.ndarray
    bounds: Bounds
    monitor: str


class ScreenCapture:
    def list_monitors(self) -> list[dict[str, int | str]]:
        with mss.mss() as grabber:
            result: list[dict[str, int | str]] = []
            for index, raw in enumerate(grabber.monitors):
                result.append(
                    {
                        "id": "all" if index == 0 else str(index),
                        "left": int(raw["left"]),
                        "top": int(raw["top"]),
                        "width": int(raw["width"]),
                        "height": int(raw["height"]),
                    }
                )
            return result

    def resolve_monitor(self, monitor: str | int) -> tuple[int, str, dict[str, int]]:
        with mss.mss() as grabber:
            monitors = grabber.monitors
            if isinstance(monitor, int):
                index = monitor
            else:
                value = str(monitor).strip().lower()
                if value == "all":
                    index = 0
                elif value == "primary":
                    index = 1
                elif value.isdigit():
                    index = int(value)
                else:
                    raise ValueError("monitor must be primary, all, or a numeric monitor index")
            if index < 0 or index >= len(monitors):
                raise ValueError(f"monitor index {index} is unavailable")
            raw = monitors[index]
            spec = {key: int(raw[key]) for key in ("left", "top", "width", "height")}
            label = "all" if index == 0 else str(index)
            return index, label, spec

    def capture(self, monitor: str | int = "primary") -> CapturedFrame:
        index, label, spec = self.resolve_monitor(monitor)
        del index
        with mss.mss() as grabber:
            shot = grabber.grab(spec)
        bgra = np.asarray(shot)
        image = np.ascontiguousarray(bgra[:, :, :3])
        return CapturedFrame(image=image, bounds=Bounds(**spec), monitor=label)


def encode_jpeg(image: np.ndarray, quality: int = 40) -> bytes:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("failed to encode screenshot as JPEG")
    return encoded.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("failed to decode cached screenshot")
    return image


def _letterbox(image: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    height, width = image.shape[:2]
    ratio = min(size / width, size / height)
    resized_w = max(1, round(width * ratio))
    resized_h = max(1, round(height * ratio))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (size - resized_w) // 2
    pad_y = (size - resized_h) // 2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_h, pad_x : pad_x + resized_w] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
    return tensor[None, ...], ratio, pad_x, pad_y


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        remaining = order[1:]
        xx1 = np.maximum(x1[current], x1[remaining])
        yy1 = np.maximum(y1[current], y1[remaining])
        xx2 = np.minimum(x2[current], x2[remaining])
        yy2 = np.minimum(y2[current], y2[remaining])
        intersection = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        union = areas[current] + areas[remaining] - intersection
        iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        order = remaining[iou <= iou_threshold]
    return keep


class GpaDetector:
    def __init__(
        self,
        model_dir: Path,
        confidence_threshold: float = 0.05,
        iou_threshold: float = 0.7,
    ) -> None:
        self.model_dir = model_dir
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self._sessions: dict[int, ort.InferenceSession] = {}
        self._lock = threading.Lock()

    @property
    def providers(self) -> list[str]:
        if self._sessions:
            first_session = next(iter(self._sessions.values()))
            return list(first_session.get_providers())
        return []

    def _model_path(self, size: int) -> Path:
        names = {640: "gpa_model.onnx", 960: "gpa_model_960.onnx", 1280: "gpa_model_1280.onnx"}
        if size not in names:
            raise ValueError("detector_size must be one of 640, 960, or 1280")
        path = self.model_dir / names[size]
        if not path.is_file():
            raise FileNotFoundError(f"GPA model not found: {path}")
        return path

    def ensure_loaded(self, size: int) -> None:
        if size in self._sessions:
            return
        with self._lock:
            if size in self._sessions:
                return
            options = ort.SessionOptions()
            options.log_severity_level = 3
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            available = set(ort.get_available_providers())
            selected = [provider for provider in providers if provider in available]
            self._sessions[size] = ort.InferenceSession(
                str(self._model_path(size)), sess_options=options, providers=selected
            )

    def detect(self, image: np.ndarray, bounds: Bounds, size: int) -> list[Element]:
        self.ensure_loaded(size)
        tensor, ratio, pad_x, pad_y = _letterbox(image, size)
        session = self._sessions[size]
        raw = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        prediction = np.asarray(raw)[0]
        if prediction.shape[0] < prediction.shape[1]:
            prediction = prediction.T
        if prediction.shape[1] < 5:
            raise RuntimeError(f"unexpected GPA output shape: {raw.shape}")
        scores = prediction[:, 4]
        selected = scores >= self.confidence_threshold
        prediction = prediction[selected]
        scores = scores[selected]
        if len(prediction) == 0:
            return []
        xywh = prediction[:, :4]
        boxes = np.empty_like(xywh)
        boxes[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        boxes[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        boxes[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        boxes[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
        keep = _nms(boxes, scores, self.iou_threshold)
        elements: list[Element] = []
        image_h, image_w = image.shape[:2]
        for index in keep:
            box = boxes[index].copy()
            box[[0, 2]] = (box[[0, 2]] - pad_x) / ratio
            box[[1, 3]] = (box[[1, 3]] - pad_y) / ratio
            x1 = int(np.clip(round(float(box[0])), 0, image_w - 1))
            y1 = int(np.clip(round(float(box[1])), 0, image_h - 1))
            x2 = int(np.clip(round(float(box[2])), x1 + 1, image_w))
            y2 = int(np.clip(round(float(box[3])), y1 + 1, image_h))
            bbox = BBox(x=bounds.left + x1, y=bounds.top + y1, width=x2 - x1, height=y2 - y1)
            elements.append(
                Element(kind="icon", bbox=bbox, center=bbox.center, confidence=float(scores[index]))
            )
        return elements


class OcrEngine:
    def __init__(self) -> None:
        self._engine: RapidOCR | None = None
        self._lock = threading.Lock()

    def ensure_loaded(self) -> None:
        if self._engine is not None:
            return
        with self._lock:
            if self._engine is None:
                self._engine = RapidOCR()

    def detect(self, image: np.ndarray, bounds: Bounds) -> list[Element]:
        self.ensure_loaded()
        assert self._engine is not None
        result = self._engine(image)
        if result.boxes is None or result.txts is None or result.scores is None:
            return []
        elements: list[Element] = []
        for raw_polygon, text, score in zip(result.boxes, result.txts, result.scores):
            polygon = [
                Point(x=bounds.left + int(round(float(point[0]))), y=bounds.top + int(round(float(point[1]))))
                for point in raw_polygon
            ]
            xs = [point.x for point in polygon]
            ys = [point.y for point in polygon]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            if x2 <= x1 or y2 <= y1:
                continue
            bbox = BBox(x=x1, y=y1, width=x2 - x1, height=y2 - y1)
            elements.append(
                Element(
                    kind="text",
                    bbox=bbox,
                    center=bbox.center,
                    confidence=float(score),
                    text=str(text),
                    polygon=polygon,
                )
            )
        return elements


def assign_element_ids(elements: Iterable[Element]) -> list[Element]:
    ordered = sorted(elements, key=lambda item: (item.bbox.y, item.bbox.x, item.kind))
    counters = {"text": 0, "icon": 0}
    result: list[Element] = []
    for element in ordered:
        counters[element.kind] += 1
        prefix = "t" if element.kind == "text" else "i"
        result.append(element.model_copy(update={"element_id": f"{prefix}{counters[element.kind]}"}))
    return result


def crop_for_bbox(image: np.ndarray, bbox: BBox, bounds: Bounds) -> np.ndarray | None:
    x1 = max(0, bbox.left - bounds.left)
    y1 = max(0, bbox.top - bounds.top)
    x2 = min(image.shape[1], bbox.right - bounds.left)
    y2 = min(image.shape[0], bbox.bottom - bounds.top)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2]


def patch_similarity(old_patch: np.ndarray | None, new_patch: np.ndarray | None) -> float:
    if old_patch is None or new_patch is None or old_patch.size == 0 or new_patch.size == 0:
        return 0.0
    height, width = old_patch.shape[:2]
    if height < 2 or width < 2:
        return 0.0
    resized = cv2.resize(new_patch, (width, height), interpolation=cv2.INTER_AREA)
    old_gray = cv2.cvtColor(old_patch, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    if float(old_gray.std()) < 1e-6 or float(new_gray.std()) < 1e-6:
        difference = np.mean(np.abs(old_gray.astype(np.float32) - new_gray.astype(np.float32)))
        return max(0.0, 1.0 - float(difference) / 255.0)
    value = cv2.matchTemplate(old_gray, new_gray, cv2.TM_CCOEFF_NORMED)[0, 0]
    return float(np.clip(value, -1.0, 1.0))
