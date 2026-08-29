from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class ErrorCode(StrEnum):
    OBSERVATION_NOT_FOUND = "OBSERVATION_NOT_FOUND"
    STALE_TARGET = "STALE_TARGET"
    AMBIGUOUS_TARGET = "AMBIGUOUS_TARGET"
    OUT_OF_BOUNDS = "OUT_OF_BOUNDS"
    VISION_FAILED = "VISION_FAILED"
    OVERLAY_UNAVAILABLE = "OVERLAY_UNAVAILABLE"
    INPUT_FAILED = "INPUT_FAILED"


class GuiMCPError(RuntimeError):
    def __init__(self, code: ErrorCode, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code.value}: {message}")


class Point(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int
    y: int


class Bounds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    left: int
    top: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    def contains(self, point: Point) -> bool:
        return self.left <= point.x < self.right and self.top <= point.y < self.bottom


class BBox(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int
    y: int
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @property
    def left(self) -> int:
        return self.x

    @property
    def top(self) -> int:
        return self.y

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> Point:
        return Point(x=self.x + self.width // 2, y=self.y + self.height // 2)


class Element(BaseModel):
    model_config = ConfigDict(extra="forbid")
    element_id: str = ""
    kind: Literal["text", "icon"]
    bbox: BBox
    center: Point
    confidence: float = Field(ge=0.0, le=1.0)
    text: str | None = None
    polygon: list[Point] | None = None


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_id: str
    captured_at: str
    monitor: str
    bounds: Bounds
    detector_size: int | None
    elements: list[Element]


class CoordinateTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    x: int
    y: int


class ElementTarget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    observation_id: str = Field(min_length=1)
    element_id: str = Field(min_length=1)
    offset_x: int = 0
    offset_y: int = 0


Target = Annotated[CoordinateTarget | ElementTarget, Field(union_mode="left_to_right")]


class ActionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    success: bool
    action: str
    resolved_points: list[Point]
    previewed: bool
    revalidation: list[dict[str, object]]
    started_at: str
    completed_at: str


class OverlayStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    available: bool
    enabled: bool
    opacity: float
    show_ids: bool


class OverlayDrawResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    success: bool
    kind: Literal["click", "double_click", "hover", "drag", "keyboard", "text"]
    resolved_points: list[Point]
    text: str
    duration: float
    revalidation: list[dict[str, object]]
    shown_at: str
    hidden_at: str


class GuiStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")
    platform: str
    dpi_awareness: str
    monitors: list[dict[str, int | str]]
    detector_size: int
    onnx_providers: list[str]
    overlay: OverlayStatus
    defaults: dict[str, object]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_delay(value: float, name: str, maximum: float = 10.0) -> float:
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum} seconds")
    return value


def validate_click_count(value: int) -> int:
    if not 1 <= value <= 3:
        raise ValueError("count must be between 1 and 3")
    return value
