from __future__ import annotations

import numpy as np
import pytest

from gui_mcp.config import Settings
from gui_mcp.models import BBox, Bounds, Element
from gui_mcp.vision import (
    GpaDetector,
    assign_element_ids,
    bbox_iou,
    encode_jpeg,
    match_text,
    normalize_text,
    patch_similarity,
)


def test_settings_resolve_all_model_sizes() -> None:
    settings = Settings.from_environment()
    settings.validate()
    assert settings.model_path(640).name == "gpa_model.onnx"
    assert settings.model_path(960).name == "gpa_model_960.onnx"
    assert settings.model_path(1280).name == "gpa_model_1280.onnx"


def test_text_normalization_and_matching() -> None:
    assert normalize_text("  Ａ  B\n") == "a b"
    assert match_text("设置中心", "设置", "contains", False)
    assert match_text("Save", "save", "exact", False)
    assert match_text("File 42", r"\d+", "regex", False)
    with pytest.raises(ValueError):
        match_text("a", "a", "invalid", False)


def test_geometry_and_stable_element_ids() -> None:
    first = BBox(x=0, y=0, width=20, height=20)
    second = BBox(x=10, y=10, width=20, height=20)
    assert bbox_iou(first, second) == pytest.approx(100 / 700)
    elements = [
        Element(kind="icon", bbox=second, center=second.center, confidence=0.8),
        Element(kind="text", bbox=first, center=first.center, confidence=0.9, text="A"),
    ]
    assigned = assign_element_ids(elements)
    assert [element.element_id for element in assigned] == ["t1", "i1"]


def test_jpeg_and_patch_similarity() -> None:
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[10:50, 20:70] = (10, 180, 240)
    jpeg = encode_jpeg(image, 40)
    assert jpeg.startswith(b"\xff\xd8")
    patch = image[10:50, 20:70]
    assert patch_similarity(patch, patch.copy()) > 0.99


@pytest.mark.parametrize("size", [640, 960, 1280])
def test_real_gpa_models_keep_coordinates_in_original_frame(size: int) -> None:
    settings = Settings.from_environment()
    detector = GpaDetector(settings.model_dir)
    image = np.full((540, 960, 3), 245, dtype=np.uint8)
    image[80:150, 100:340] = (35, 35, 35)
    image[250:350, 500:650] = (40, 120, 230)
    bounds = Bounds(left=-100, top=30, width=960, height=540)
    elements = detector.detect(image, bounds, size)
    for element in elements:
        assert bounds.left <= element.bbox.left < element.bbox.right <= bounds.right
        assert bounds.top <= element.bbox.top < element.bbox.bottom <= bounds.bottom
