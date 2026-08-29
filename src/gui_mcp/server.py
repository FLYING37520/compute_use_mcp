from __future__ import annotations

import base64
import json
from contextlib import asynccontextmanager
from typing import Any, Literal

from mcp import types
from mcp.server import MCPServer

from .models import (
    ActionResult,
    GuiStatus,
    OverlayDrawResult,
    OverlayStatus,
    Target,
)
from .service import GuiService


def create_server(service: GuiService | None = None) -> MCPServer:
    gui = service or GuiService()

    @asynccontextmanager
    async def lifespan(server: MCPServer):
        del server
        await gui.start()
        try:
            yield {"gui_service": gui}
        finally:
            await gui.close()

    server = MCPServer(
        name="gui-mcp",
        title="GUI MCP",
        description="Observe and operate the local Windows desktop GUI",
        instructions=(
            "Call observe_screen before element-targeted actions. Real input tools preview by default. "
            "Element references are always revalidated against a fresh capture before input is injected."
        ),
        version="0.2.0",
        lifespan=lifespan,
        log_level="INFO",
    )

    read_only = types.ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
    action_annotations = types.ToolAnnotations(
        readOnlyHint=False,
        destructiveHint=True,
        idempotentHint=False,
        openWorldHint=True,
    )

    @server.tool(
        name="get_gui_status",
        description="Return monitors, DPI mode, actual ONNX providers, model defaults, and overlay state.",
        annotations=read_only,
        structured_output=True,
    )
    async def get_gui_status() -> GuiStatus:
        return gui.status()

    @server.tool(
        name="observe_screen",
        description=(
            "Capture a monitor and return one unannotated JPEG plus a unified, snapshot-scoped list of "
            "OCR text and GPA icon elements in absolute virtual-desktop coordinates."
        ),
        annotations=read_only,
        structured_output=False,
    )
    async def observe_screen(
        monitor: str = "primary", detector_size: int = 960, include_image: bool = True
    ) -> types.CallToolResult:
        observation, jpeg = await gui.observe(monitor, detector_size)
        structured = observation.model_dump(mode="json")
        content: list[types.TextContent | types.ImageContent] = [
            types.TextContent(type="text", text=json.dumps(structured, ensure_ascii=False))
        ]
        if include_image:
            content.append(
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(jpeg).decode("ascii"),
                    mimeType="image/jpeg",
                )
            )
        return types.CallToolResult(content=content, structuredContent=structured)

    @server.tool(
        name="find_text",
        description=(
            "Find OCR text by exact, contains, or regex matching. Without observation_id this performs "
            "a fresh OCR-only observation; with one it queries the cached snapshot."
        ),
        annotations=read_only,
        structured_output=True,
    )
    async def find_text(
        query: str,
        match: str = "contains",
        case_sensitive: bool = False,
        observation_id: str | None = None,
        monitor: str = "primary",
    ) -> dict[str, Any]:
        return await gui.find_text(query, match, case_sensitive, observation_id, monitor)

    @server.tool(
        name="set_detection_overlay",
        description=(
            "Enable or disable the low-opacity, click-through detection overlay. It refreshes on observations."
        ),
        annotations=types.ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True
        ),
        structured_output=True,
    )
    async def set_detection_overlay(
        enabled: bool, opacity: float = 0.25, show_ids: bool = True
    ) -> OverlayStatus:
        return await gui.set_detection_overlay(enabled, opacity, show_ids)

    @server.tool(
        name="draw_overlay",
        description=(
            "Show a temporary click, double-click, hover, drag, keyboard, or free-text instruction "
            "overlay without performing any real mouse, keyboard, or application action. Defaults to 0.5 seconds."
        ),
        annotations=types.ToolAnnotations(
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=True,
        ),
        structured_output=True,
    )
    async def draw_overlay(
        kind: Literal["click", "double_click", "hover", "drag", "keyboard", "text"],
        target: Target | None = None,
        start: Target | None = None,
        end: Target | None = None,
        text: str = "",
        duration: float = 0.5,
    ) -> OverlayDrawResult:
        return await gui.draw_overlay(kind, target, start, end, text, duration)

    @server.tool(
        name="mouse_click",
        description=(
            "Perform a real left/right/middle click. count=2 is a double-click. Element targets are "
            "re-recognized; coordinate targets are bounds-checked only."
        ),
        annotations=action_annotations,
        structured_output=True,
    )
    async def mouse_click(
        target: Target,
        button: str = "left",
        count: int = 1,
        interval: float = 0.15,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        return await gui.mouse_click(target, button, count, interval, preview, preview_delay)

    @server.tool(
        name="mouse_move",
        description="Move or hover the real mouse pointer after an optional operation preview.",
        annotations=action_annotations,
        structured_output=True,
    )
    async def mouse_move(
        target: Target,
        duration: float = 0.2,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        return await gui.mouse_move(target, duration, preview, preview_delay)

    @server.tool(
        name="mouse_drag",
        description="Perform a real mouse drag between coordinate or revalidated element targets.",
        annotations=action_annotations,
        structured_output=True,
    )
    async def mouse_drag(
        start: Target,
        end: Target,
        button: str = "left",
        duration: float = 0.5,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        return await gui.mouse_drag(start, end, button, duration, preview, preview_delay)

    @server.tool(
        name="type_text",
        description="Type real Unicode text with Win32 SendInput without modifying the clipboard.",
        annotations=action_annotations,
        structured_output=True,
    )
    async def type_text(
        text: str,
        interval: float = 0.02,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        return await gui.type_text(text, interval, preview, preview_delay)

    @server.tool(
        name="press_keys",
        description="Press a real keyboard chord or a sequence of named keys using Win32 SendInput.",
        annotations=action_annotations,
        structured_output=True,
    )
    async def press_keys(
        keys: list[str],
        mode: str = "chord",
        interval: float = 0.05,
        preview: bool = True,
        preview_delay: float = 0.5,
    ) -> ActionResult:
        return await gui.press_keys(keys, mode, interval, preview, preview_delay)

    return server
