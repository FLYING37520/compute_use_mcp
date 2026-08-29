from __future__ import annotations

import asyncio
import platform
import re
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable
from uuid import uuid4

import numpy as np

from .config import Settings
from .input_win32 import Win32Input
from .models import (
    ActionResult,
    Bounds,
    CoordinateTarget,
    Element,
    ElementTarget,
    ErrorCode,
    GuiMCPError,
    GuiStatus,
    Observation,
    OverlayDrawResult,
    OverlayStatus,
    Point,
    Target,
    utc_now,
    validate_click_count,
    validate_delay,
)
from .overlay import OverlayController
from .vision import (
    GpaDetector,
    OcrEngine,
    ScreenCapture,
    assign_element_ids,
    bbox_iou,
    center_distance,
    crop_for_bbox,
    decode_jpeg,
    enable_per_monitor_dpi_awareness,
    encode_jpeg,
    match_text,
    normalize_text,
    patch_similarity,
)


@dataclass(slots=True)
class Snapshot:
    observation: Observation
    jpeg: bytes


class GuiService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        capture: ScreenCapture | None = None,
        detector: GpaDetector | None = None,
        ocr: OcrEngine | None = None,
        overlay: OverlayController | None = None,
        input_driver: Win32Input | None = None,
    ) -> None:
        self.settings = settings or Settings.from_environment()
        self.settings.validate()
        self.capture = capture or ScreenCapture()
        self.detector = detector or GpaDetector(
            self.settings.model_dir,
            self.settings.confidence_threshold,
            self.settings.iou_threshold,
        )
        self.ocr = ocr or OcrEngine()
        self.overlay = overlay or OverlayController(self.settings.overlay_opacity)
        self.input = input_driver or Win32Input()
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="gui-mcp-vision")
        self._snapshots: OrderedDict[str, Snapshot] = OrderedDict()
        self._screen_lock = asyncio.Lock()
        self._action_lock = asyncio.Lock()
        self._dpi_awareness = "uninitialized"
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._dpi_awareness = enable_per_monitor_dpi_awareness()
        loop = asyncio.get_running_loop()
        await asyncio.gather(
            loop.run_in_executor(
                self._executor, self.detector.ensure_loaded, self.settings.default_detector_size
            ),
            loop.run_in_executor(self._executor, self.ocr.ensure_loaded),
        )
        await loop.run_in_executor(self._executor, self.overlay.start)
        self._started = True

    async def close(self) -> None:
        if not self._started:
            return
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self.overlay.close)
        self._executor.shutdown(wait=True, cancel_futures=True)
        self._started = False

    def _remember(self, snapshot: Snapshot) -> None:
        identifier = snapshot.observation.observation_id
        self._snapshots[identifier] = snapshot
        self._snapshots.move_to_end(identifier)
        while len(self._snapshots) > self.settings.snapshot_limit:
            self._snapshots.popitem(last=False)

    def get_snapshot(self, observation_id: str) -> Snapshot:
        snapshot = self._snapshots.get(observation_id)
        if snapshot is None:
            raise GuiMCPError(
                ErrorCode.OBSERVATION_NOT_FOUND,
                f"observation {observation_id!r} is not present in the {self.settings.snapshot_limit}-entry cache",
            )
        self._snapshots.move_to_end(observation_id)
        return snapshot

    async def _capture_frame(self, monitor: str | int) -> object:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, self.overlay.hide_for_capture)
        try:
            return await loop.run_in_executor(self._executor, self.capture.capture, monitor)
        except Exception as exc:
            raise GuiMCPError(ErrorCode.VISION_FAILED, f"screen capture failed: {exc}") from exc
        finally:
            await loop.run_in_executor(self._executor, self.overlay.restore)

    async def _analyze(
        self,
        image: np.ndarray,
        bounds: Bounds,
        detector_size: int,
        *,
        include_icons: bool = True,
        include_text: bool = True,
    ) -> list[Element]:
        loop = asyncio.get_running_loop()
        jobs = []
        if include_icons:
            jobs.append(loop.run_in_executor(self._executor, self.detector.detect, image, bounds, detector_size))
        if include_text:
            jobs.append(loop.run_in_executor(self._executor, self.ocr.detect, image, bounds))
        try:
            batches = await asyncio.gather(*jobs)
        except Exception as exc:
            raise GuiMCPError(ErrorCode.VISION_FAILED, f"screen recognition failed: {exc}") from exc
        return assign_element_ids(element for batch in batches for element in batch)

    async def observe(
        self,
        monitor: str | int = "primary",
        detector_size: int | None = None,
        *,
        include_icons: bool = True,
        include_text: bool = True,
    ) -> tuple[Observation, bytes]:
        size = detector_size or self.settings.default_detector_size
        self.settings.model_path(size)
        async with self._screen_lock:
            frame = await self._capture_frame(monitor)
            elements = await self._analyze(
                frame.image,
                frame.bounds,
                size,
                include_icons=include_icons,
                include_text=include_text,
            )
            jpeg = encode_jpeg(frame.image, self.settings.jpeg_quality)
            observation = Observation(
                observation_id=uuid4().hex,
                captured_at=utc_now(),
                monitor=frame.monitor,
                bounds=frame.bounds,
                detector_size=size if include_icons else None,
                elements=elements,
            )
            self._remember(Snapshot(observation=observation, jpeg=jpeg))
            if self.overlay.status.enabled:
                await asyncio.get_running_loop().run_in_executor(
                    self._executor, self.overlay.update_detection, observation.bounds, observation.elements
                )
            return observation, jpeg

    async def find_text(
        self,
        query: str,
        match: str = "contains",
        case_sensitive: bool = False,
        observation_id: str | None = None,
        monitor: str | int = "primary",
    ) -> dict[str, object]:
        if not query:
            raise ValueError("query must not be empty")
        if match not in {"exact", "contains", "regex"}:
            raise ValueError("match must be one of exact, contains, or regex")
        if match == "regex":
            re.compile(query, 0 if case_sensitive else re.IGNORECASE)
        if observation_id:
            observation = self.get_snapshot(observation_id).observation
        else:
            observation, _ = await self.observe(monitor, include_icons=False, include_text=True)
        matches = [
            element
            for element in observation.elements
            if element.kind == "text"
            and element.text is not None
            and match_text(element.text, query, match, case_sensitive)
        ]
        return {
            "observation_id": observation.observation_id,
            "captured_at": observation.captured_at,
            "query": query,
            "match": match,
            "case_sensitive": case_sensitive,
            "count": len(matches),
            "elements": [element.model_dump() for element in matches],
        }

    async def set_detection_overlay(
        self, enabled: bool, opacity: float = 0.25, show_ids: bool = True
    ) -> OverlayStatus:
        if not 0.05 <= opacity <= 1.0:
            raise ValueError("opacity must be between 0.05 and 1.0")
        ok = await asyncio.get_running_loop().run_in_executor(
            self._executor, self.overlay.configure, enabled, opacity, show_ids
        )
        if not ok:
            raise GuiMCPError(ErrorCode.OVERLAY_UNAVAILABLE, "overlay process is unavailable")
        if enabled and self._snapshots:
            latest = next(reversed(self._snapshots.values())).observation
            await asyncio.get_running_loop().run_in_executor(
                self._executor, self.overlay.update_detection, latest.bounds, latest.elements
            )
        return self.overlay.status

    def status(self) -> GuiStatus:
        return GuiStatus(
            platform=f"{platform.system()} {platform.release()}",
            dpi_awareness=self._dpi_awareness,
            monitors=self.capture.list_monitors(),
            detector_size=self.settings.default_detector_size,
            onnx_providers=self.detector.providers,
            overlay=self.overlay.status,
            defaults={
                "confidence": self.settings.confidence_threshold,
                "iou": self.settings.iou_threshold,
                "jpeg_quality": self.settings.jpeg_quality,
                "preview_delay": self.settings.preview_delay,
                "snapshot_limit": self.settings.snapshot_limit,
            },
        )

    def _virtual_bounds(self) -> Bounds:
        monitor = self.capture.list_monitors()[0]
        return Bounds(
            left=int(monitor["left"]),
            top=int(monitor["top"]),
            width=int(monitor["width"]),
            height=int(monitor["height"]),
        )

    def _validate_point(self, point: Point) -> Point:
        bounds = self._virtual_bounds()
        if not bounds.contains(point):
            raise GuiMCPError(
                ErrorCode.OUT_OF_BOUNDS,
                f"point ({point.x}, {point.y}) is outside virtual desktop {bounds.model_dump()}",
            )
        return point

    def _find_element(self, observation: Observation, element_id: str) -> Element:
        for element in observation.elements:
            if element.element_id == element_id:
                return element
        raise GuiMCPError(ErrorCode.STALE_TARGET, f"element {element_id!r} does not exist in the observation")

    def _choose_text_candidate(self, original: Element, candidates: list[Element]) -> tuple[Element, dict[str, object]]:
        assert original.text is not None
        equal_text = [
            candidate
            for candidate in candidates
            if candidate.text is not None
            and normalize_text(candidate.text) == normalize_text(original.text)
        ]
        max_distance = max(40.0, max(original.bbox.width, original.bbox.height) * 1.5)
        scored: list[tuple[float, Element, float, float]] = []
        for candidate in equal_text:
            overlap = bbox_iou(original.bbox, candidate.bbox)
            distance = center_distance(original.bbox, candidate.bbox)
            if overlap < 0.2 and distance > max_distance:
                continue
            proximity = max(0.0, 1.0 - distance / max_distance)
            scored.append((overlap * 0.7 + proximity * 0.3, candidate, overlap, distance))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            raise GuiMCPError(ErrorCode.STALE_TARGET, "text target is no longer at the observed location")
        if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.12:
            raise GuiMCPError(ErrorCode.AMBIGUOUS_TARGET, "multiple current text elements match the target")
        score, candidate, overlap, distance = scored[0]
        return candidate, {"kind": "text", "score": round(score, 4), "iou": round(overlap, 4), "distance": round(distance, 2)}

    def _choose_icon_candidate(
        self,
        original: Element,
        candidates: list[Element],
        old_image: np.ndarray,
        new_image: np.ndarray,
        bounds: Bounds,
    ) -> tuple[Element, dict[str, object]]:
        old_patch = crop_for_bbox(old_image, original.bbox, bounds)
        max_distance = max(40.0, max(original.bbox.width, original.bbox.height) * 1.5)
        scored: list[tuple[float, Element, float, float, float]] = []
        for candidate in candidates:
            overlap = bbox_iou(original.bbox, candidate.bbox)
            distance = center_distance(original.bbox, candidate.bbox)
            if overlap < 0.15 and distance > max_distance:
                continue
            similarity = patch_similarity(old_patch, crop_for_bbox(new_image, candidate.bbox, bounds))
            if similarity < 0.65:
                continue
            proximity = max(0.0, 1.0 - distance / max_distance)
            score = overlap * 0.45 + similarity * 0.35 + proximity * 0.2
            scored.append((score, candidate, overlap, distance, similarity))
        scored.sort(key=lambda item: item[0], reverse=True)
        if not scored:
            raise GuiMCPError(ErrorCode.STALE_TARGET, "icon target changed or is no longer at the observed location")
        if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.08:
            raise GuiMCPError(ErrorCode.AMBIGUOUS_TARGET, "multiple current icons match the target")
        score, candidate, overlap, distance, similarity = scored[0]
        return candidate, {
            "kind": "icon",
            "score": round(score, 4),
            "iou": round(overlap, 4),
            "distance": round(distance, 2),
            "patch_similarity": round(similarity, 4),
        }

    async def _resolve_target(self, target: Target) -> tuple[Point, dict[str, object] | None]:
        if isinstance(target, CoordinateTarget):
            return self._validate_point(Point(x=target.x, y=target.y)), None
        if not isinstance(target, ElementTarget):
            raise TypeError("target must be a coordinate or element target")
        snapshot = self.get_snapshot(target.observation_id)
        original = self._find_element(snapshot.observation, target.element_id)
        async with self._screen_lock:
            frame = await self._capture_frame(snapshot.observation.monitor)
            if frame.bounds != snapshot.observation.bounds:
                raise GuiMCPError(
                    ErrorCode.STALE_TARGET,
                    "monitor geometry changed after the observation; observe the screen again",
                )
            candidates = await self._analyze(
                frame.image,
                frame.bounds,
                snapshot.observation.detector_size or self.settings.default_detector_size,
                include_icons=original.kind == "icon",
                include_text=original.kind == "text",
            )
        same_kind = [candidate for candidate in candidates if candidate.kind == original.kind]
        if original.kind == "text":
            chosen, detail = self._choose_text_candidate(original, same_kind)
        else:
            old_image = decode_jpeg(snapshot.jpeg)
            chosen, detail = self._choose_icon_candidate(
                original, same_kind, old_image, frame.image, snapshot.observation.bounds
            )
        point = Point(
            x=chosen.center.x + target.offset_x,
            y=chosen.center.y + target.offset_y,
        )
        detail.update(
            {
                "observation_id": target.observation_id,
                "element_id": target.element_id,
                "resolved_element": chosen.model_dump(),
            }
        )
        return self._validate_point(point), detail

    async def _run_action(
        self,
        action: str,
        points: list[Point],
        revalidation: list[dict[str, object]],
        operation: Callable[[], None],
        *,
        preview: bool,
        preview_delay: float,
        preview_text: str = "",
        overlay_kind: str | None = None,
    ) -> ActionResult:
        started_at = utc_now()
        bounds = self._virtual_bounds()
        if preview:
            ok = await asyncio.get_running_loop().run_in_executor(
                self._executor,
                self.overlay.preview,
                overlay_kind or action,
                points,
                bounds,
                preview_text,
            )
            if not ok:
                raise GuiMCPError(ErrorCode.OVERLAY_UNAVAILABLE, "cannot display the required operation preview")
            await asyncio.sleep(validate_delay(preview_delay, "preview_delay"))
        try:
            await asyncio.get_running_loop().run_in_executor(self._executor, operation)
        except Exception as exc:
            raise GuiMCPError(ErrorCode.INPUT_FAILED, f"{action} failed: {exc}") from exc
        finally:
            if preview:
                await asyncio.get_running_loop().run_in_executor(self._executor, self.overlay.restore)
        return ActionResult(
            success=True,
            action=action,
            resolved_points=points,
            previewed=preview,
            revalidation=revalidation,
            started_at=started_at,
            completed_at=utc_now(),
        )

    async def draw_overlay(
        self,
        kind: str,
        target: Target | None = None,
        start: Target | None = None,
        end: Target | None = None,
        text: str = "",
        duration: float = 0.5,
    ) -> OverlayDrawResult:
        allowed = {"click", "double_click", "hover", "drag", "keyboard", "text"}
        if kind not in allowed:
            raise ValueError(f"kind must be one of {', '.join(sorted(allowed))}")
        validate_delay(duration, "duration")
        if len(text) > 500:
            raise ValueError("overlay text must not exceed 500 characters")
        if kind in {"click", "double_click", "hover"} and target is None:
            raise ValueError(f"target is required for {kind} overlay")
        if kind == "drag" and (start is None or end is None):
            raise ValueError("start and end are required for drag overlay")
        if kind == "text" and not text.strip():
            raise ValueError("text is required for text overlay")

        async with self._action_lock:
            resolved_points: list[Point] = []
            details: list[dict[str, object]] = []
            if kind == "drag":
                assert start is not None and end is not None
                start_point, start_detail = await self._resolve_target(start)
                end_point, end_detail = await self._resolve_target(end)
                resolved_points.extend((start_point, end_point))
                details.extend(detail for detail in (start_detail, end_detail) if detail)
            elif target is not None:
                point, detail = await self._resolve_target(target)
                resolved_points.append(point)
                if detail:
                    details.append(detail)
            elif kind == "keyboard":
                resolved_points.append(self._validate_point(self.input.cursor_position()))
            elif kind == "text":
                bounds = self._virtual_bounds()
                resolved_points.append(
                    Point(x=bounds.left + bounds.width // 2, y=bounds.top + bounds.height // 2)
                )

            bounds = self._virtual_bounds()
            shown_at = utc_now()
            ok = await asyncio.get_running_loop().run_in_executor(
                self._executor,
                self.overlay.preview,
                kind,
                resolved_points,
                bounds,
                text,
            )
            if not ok:
                raise GuiMCPError(ErrorCode.OVERLAY_UNAVAILABLE, "cannot display the requested overlay")
            try:
                await asyncio.sleep(duration)
            finally:
                await asyncio.get_running_loop().run_in_executor(self._executor, self.overlay.restore)
            return OverlayDrawResult(
                success=True,
                kind=kind,
                resolved_points=resolved_points,
                text=text,
                duration=duration,
                revalidation=details,
                shown_at=shown_at,
                hidden_at=utc_now(),
            )

    async def mouse_click(
        self,
        target: Target,
        button: str = "left",
        count: int = 1,
        interval: float = 0.15,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        validate_click_count(count)
        validate_delay(interval, "interval", 2.0)
        async with self._action_lock:
            point, detail = await self._resolve_target(target)
            return await self._run_action(
                "mouse_click",
                [point],
                [detail] if detail else [],
                lambda: self.input.click(point, button, count, interval),
                preview=preview,
                preview_delay=preview_delay,
                preview_text=f"{button} click ×{count}",
                overlay_kind="double_click" if count == 2 else "click",
            )

    async def mouse_move(
        self,
        target: Target,
        duration: float = 0.2,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        validate_delay(duration, "duration")
        async with self._action_lock:
            point, detail = await self._resolve_target(target)
            return await self._run_action(
                "mouse_move",
                [point],
                [detail] if detail else [],
                lambda: self.input.move(point, duration),
                preview=preview,
                preview_delay=preview_delay,
                preview_text="move / hover",
                overlay_kind="hover",
            )

    async def mouse_drag(
        self,
        start: Target,
        end: Target,
        button: str = "left",
        duration: float = 0.5,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        validate_delay(duration, "duration")
        async with self._action_lock:
            start_point, start_detail = await self._resolve_target(start)
            end_point, end_detail = await self._resolve_target(end)
            details = [detail for detail in (start_detail, end_detail) if detail]
            return await self._run_action(
                "mouse_drag",
                [start_point, end_point],
                details,
                lambda: self.input.drag(start_point, end_point, button, duration),
                preview=preview,
                preview_delay=preview_delay,
                preview_text=f"{button} drag",
                overlay_kind="drag",
            )

    async def type_text(
        self,
        text: str,
        interval: float = 0.02,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        if not text:
            raise ValueError("text must not be empty")
        validate_delay(interval, "interval", 1.0)
        if len(text) > 10_000:
            raise ValueError("text must not exceed 10,000 characters")
        async with self._action_lock:
            point = self._validate_point(self.input.cursor_position())
            visible_text = text if len(text) <= 80 else text[:77] + "..."
            return await self._run_action(
                "type_text",
                [point],
                [],
                lambda: self.input.type_text(text, interval),
                preview=preview,
                preview_delay=preview_delay,
                preview_text=f"type: {visible_text}",
                overlay_kind="keyboard",
            )

    async def press_keys(
        self,
        keys: list[str],
        mode: str = "chord",
        interval: float = 0.05,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        validate_delay(interval, "interval", 2.0)
        if mode not in {"chord", "sequence"}:
            raise ValueError("mode must be chord or sequence")
        async with self._action_lock:
            point = self._validate_point(self.input.cursor_position())
            separator = "+" if mode == "chord" else " → "
            return await self._run_action(
                "press_keys",
                [point],
                [],
                lambda: self.input.press_keys(keys, mode, interval),
                preview=preview,
                preview_delay=preview_delay,
                preview_text=f"keys: {separator.join(keys)}",
                overlay_kind="keyboard",
            )
