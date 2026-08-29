from __future__ import annotations

from collections import deque

import numpy as np
import pytest

from gui_mcp.config import Settings
from gui_mcp.models import (
    BBox,
    CoordinateTarget,
    Element,
    ElementTarget,
    ErrorCode,
    GuiMCPError,
    OverlayStatus,
    Point,
)
from gui_mcp.service import GuiService
from gui_mcp.vision import CapturedFrame
from gui_mcp.models import Bounds


def text_element(text: str, x: int, y: int, width: int = 80) -> Element:
    bbox = BBox(x=x, y=y, width=width, height=24)
    return Element(kind="text", bbox=bbox, center=bbox.center, confidence=0.95, text=text)


class FakeCapture:
    def __init__(self) -> None:
        self.bounds = Bounds(left=0, top=0, width=320, height=240)
        self.image = np.zeros((240, 320, 3), dtype=np.uint8)

    def list_monitors(self):
        return [{"id": "all", "left": 0, "top": 0, "width": 320, "height": 240}, {"id": "1", "left": 0, "top": 0, "width": 320, "height": 240}]

    def capture(self, monitor="primary"):
        return CapturedFrame(image=self.image.copy(), bounds=self.bounds, monitor="1")


class FakeDetector:
    providers = ["CPUExecutionProvider"]

    def __init__(self, batches=None) -> None:
        self.batches = deque(batches or [[]])

    def ensure_loaded(self, size):
        return None

    def detect(self, image, bounds, size):
        return list(self.batches.popleft()) if len(self.batches) > 1 else list(self.batches[0])


class FakeOcr:
    def __init__(self, batches=None) -> None:
        self.batches = deque(batches or [[]])

    def ensure_loaded(self):
        return None

    def detect(self, image, bounds):
        return list(self.batches.popleft()) if len(self.batches) > 1 else list(self.batches[0])


class FakeOverlay:
    def __init__(self) -> None:
        self.available = True
        self.enabled = False
        self.opacity = 0.25
        self.show_ids = True
        self.previews = []
        self.detections = []
        self.restore_count = 0

    @property
    def status(self):
        return OverlayStatus(available=self.available, enabled=self.enabled, opacity=self.opacity, show_ids=self.show_ids)

    def start(self):
        return None

    def close(self):
        return None

    def hide_for_capture(self):
        return True

    def restore(self):
        self.restore_count += 1
        return True

    def configure(self, enabled, opacity, show_ids):
        self.enabled, self.opacity, self.show_ids = enabled, opacity, show_ids
        return True

    def update_detection(self, bounds, elements):
        self.detections.append((bounds, elements))
        return True

    def preview(self, action, points, bounds, text=""):
        self.previews.append((action, points, bounds, text))
        return True


class FakeInput:
    def __init__(self) -> None:
        self.calls = []

    def cursor_position(self):
        return Point(x=50, y=50)

    def click(self, point, button, count, interval):
        self.calls.append(("click", point, button, count, interval))

    def move(self, point, duration):
        self.calls.append(("move", point, duration))

    def drag(self, start, end, button, duration):
        self.calls.append(("drag", start, end, button, duration))

    def type_text(self, text, interval):
        self.calls.append(("type", text, interval))

    def press_keys(self, keys, mode, interval):
        self.calls.append(("keys", keys, mode, interval))


async def make_service(*, ocr_batches=None, detector_batches=None):
    service = GuiService(
        Settings.from_environment(),
        capture=FakeCapture(),
        detector=FakeDetector(detector_batches),
        ocr=FakeOcr(ocr_batches),
        overlay=FakeOverlay(),
        input_driver=FakeInput(),
    )
    await service.start()
    return service


@pytest.mark.asyncio
async def test_observe_unifies_elements_and_find_text_uses_snapshot() -> None:
    service = await make_service(
        ocr_batches=[[text_element("设置中心", 10, 20)]],
        detector_batches=[[Element(kind="icon", bbox=BBox(x=200, y=100, width=30, height=30), center=Point(x=215, y=115), confidence=0.8)]],
    )
    try:
        observation, jpeg = await service.observe()
        assert jpeg.startswith(b"\xff\xd8")
        assert {element.element_id for element in observation.elements} == {"t1", "i1"}
        result = await service.find_text("设置", observation_id=observation.observation_id)
        assert result["count"] == 1
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_coordinate_click_is_bounds_checked_without_revalidation() -> None:
    service = await make_service()
    try:
        result = await service.mouse_click(CoordinateTarget(x=40, y=60), preview=False)
        assert result.success
        assert result.revalidation == []
        assert service.input.calls[0][0] == "click"
        with pytest.raises(GuiMCPError) as error:
            await service.mouse_click(CoordinateTarget(x=999, y=60), preview=False)
        assert error.value.code == ErrorCode.OUT_OF_BOUNDS
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_draw_overlay_declares_intent_without_real_input() -> None:
    service = await make_service()
    try:
        result = await service.draw_overlay(
            "double_click",
            target=CoordinateTarget(x=70, y=80),
            text="即将双击这里",
            duration=0,
        )
        assert result.success
        assert result.kind == "double_click"
        assert result.resolved_points == [Point(x=70, y=80)]
        assert service.overlay.previews[-1][0] == "double_click"
        assert service.overlay.previews[-1][3] == "即将双击这里"
        assert service.input.calls == []

        guide = await service.draw_overlay("text", text="请先打开设置", duration=0)
        assert guide.resolved_points == [Point(x=160, y=120)]
        assert service.input.calls == []
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_draw_overlay_validates_shape_and_action_preview_style() -> None:
    service = await make_service()
    try:
        with pytest.raises(ValueError, match="start and end"):
            await service.draw_overlay("drag", duration=0)
        with pytest.raises(ValueError, match="text is required"):
            await service.draw_overlay("text", duration=0)

        await service.mouse_click(
            CoordinateTarget(x=50, y=60), count=2, preview=True, preview_delay=0
        )
        assert service.overlay.previews[-1][0] == "double_click"
        assert service.input.calls[-1][0] == "click"
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_text_element_is_reidentified_before_click() -> None:
    service = await make_service(
        ocr_batches=[
            [text_element("保存", 20, 30)],
            [text_element("保存", 24, 31)],
        ]
    )
    try:
        observation, _ = await service.observe()
        result = await service.mouse_click(
            ElementTarget(observation_id=observation.observation_id, element_id="t1"),
            preview=False,
        )
        assert result.revalidation[0]["kind"] == "text"
        assert result.resolved_points[0] == Point(x=64, y=43)
    finally:
        await service.close()


@pytest.mark.asyncio
async def test_ambiguous_reidentification_is_rejected() -> None:
    service = await make_service(
        ocr_batches=[
            [text_element("确定", 100, 50, 40)],
            [text_element("确定", 96, 50, 40), text_element("确定", 104, 50, 40)],
        ]
    )
    try:
        observation, _ = await service.observe()
        with pytest.raises(GuiMCPError) as error:
            await service.mouse_click(
                ElementTarget(observation_id=observation.observation_id, element_id="t1"),
                preview=False,
            )
        assert error.value.code == ErrorCode.AMBIGUOUS_TARGET
        assert service.input.calls == []
    finally:
        await service.close()
