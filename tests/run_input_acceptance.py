from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from gui_mcp.models import CoordinateTarget
from gui_mcp.service import GuiService


async def run(ready_file: Path) -> None:
    coordinates = json.loads(ready_file.read_text(encoding="utf-8"))
    service = GuiService()
    await service.start()
    try:
        button = CoordinateTarget(**coordinates["button"])
        input_target = CoordinateTarget(**coordinates["input"])
        drag_start = CoordinateTarget(**coordinates["drag"])
        drag_end = CoordinateTarget(x=coordinates["drag"]["x"] + 90, y=coordinates["drag"]["y"])
        results = []
        results.append(await service.mouse_move(button, duration=0.15, preview=True, preview_delay=0.5))
        results.append(await service.mouse_click(button, count=2, preview=True, preview_delay=0.5))
        results.append(await service.mouse_click(input_target, preview=True, preview_delay=0.5))
        results.append(await service.type_text("中文ABC", preview=True, preview_delay=0.5))
        results.append(await service.press_keys(["ctrl", "a"], mode="chord", preview=True, preview_delay=0.5))
        results.append(await service.type_text("替换", preview=True, preview_delay=0.5))
        results.append(await service.mouse_drag(drag_start, drag_end, duration=0.4, preview=True, preview_delay=0.5))
        print(json.dumps([result.model_dump(mode="json") for result in results], ensure_ascii=False))
    finally:
        await service.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("ready_file", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.ready_file))


if __name__ == "__main__":
    main()
