from __future__ import annotations

from gui_mcp.server import create_server


def test_server_exposes_expected_tools_and_safe_annotations() -> None:
    server = create_server()
    tools = {tool.name: tool for tool in server._tool_manager.list_tools()}
    assert set(tools) == {
        "get_gui_status",
        "observe_screen",
        "find_text",
        "set_detection_overlay",
        "draw_overlay",
        "mouse_click",
        "mouse_move",
        "mouse_drag",
        "type_text",
        "press_keys",
    }
    assert tools["observe_screen"].annotations.read_only_hint is True
    assert tools["draw_overlay"].annotations.read_only_hint is True
    assert tools["draw_overlay"].annotations.destructive_hint is False
    assert tools["mouse_click"].annotations.destructive_hint is True
    target_schema = tools["mouse_click"].parameters["properties"]["target"]
    assert len(target_schema["anyOf"]) == 2
