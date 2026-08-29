from __future__ import annotations

import os
import sys

import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client


@pytest.mark.asyncio
@pytest.mark.skipif(sys.platform != "win32", reason="GUI_MCP is Windows-first")
async def test_real_stdio_server_lists_tools_and_observes_screen() -> None:
    environment = dict(os.environ)
    source_dir = str((__import__("pathlib").Path(__file__).resolve().parents[1] / "src"))
    environment["PYTHONPATH"] = source_dir
    parameters = StdioServerParameters(
        command=sys.executable,
        args=["-m", "gui_mcp"],
        env=environment,
    )
    async with stdio_client(parameters) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream, read_timeout_seconds=30) as session:
            initialized = await session.initialize()
            assert initialized.server_info.name == "gui-mcp"
            tools = await session.list_tools()
            assert {tool.name for tool in tools.tools} >= {"observe_screen", "mouse_click", "type_text"}
            status = await session.call_tool("get_gui_status", {})
            assert status.is_error is False
            assert status.structured_content["onnx_providers"] == ["CPUExecutionProvider"]
            observed = await session.call_tool(
                "observe_screen",
                {"monitor": "primary", "detector_size": 960, "include_image": True},
            )
            assert observed.is_error is False
            assert observed.structured_content["observation_id"]
            images = [block for block in observed.content if block.type == "image"]
            assert len(images) == 1
            assert images[0].mime_type == "image/jpeg"

