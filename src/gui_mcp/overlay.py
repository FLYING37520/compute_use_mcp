from __future__ import annotations

import multiprocessing
import math
import os
import sys
import threading
from multiprocessing.connection import Connection
from typing import Any

from .models import Bounds, Element, OverlayStatus, Point


def _overlay_main(connection: Connection) -> None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
    os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
    os.environ.setdefault("QT_SCALE_FACTOR", "1")
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        except (AttributeError, OSError):
            pass
    from PySide6.QtCore import QPointF, QRect, Qt, QTimer
    from PySide6.QtGui import QColor, QFont, QPainter, QPen
    from PySide6.QtWidgets import QApplication, QWidget

    class OverlayWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
            transparent_flag = getattr(Qt, "WindowTransparentForInput", None)
            if transparent_flag is not None:
                flags |= transparent_flag
            no_focus_flag = getattr(Qt, "WindowDoesNotAcceptFocus", None)
            if no_focus_flag is not None:
                flags |= no_focus_flag
            self.setWindowFlags(flags)
            self.setAttribute(Qt.WA_TranslucentBackground, True)
            self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self.setAttribute(Qt.WA_ShowWithoutActivating, True)
            self.bounds = {"left": 0, "top": 0, "width": 1, "height": 1}
            self.elements: list[dict[str, Any]] = []
            self.show_ids = True
            self.mode = "detection"
            self.preview_data: dict[str, Any] = {}
            self.opacity = 0.25

        def set_bounds(self, bounds: dict[str, int]) -> None:
            self.bounds = bounds
            self.setGeometry(bounds["left"], bounds["top"], bounds["width"], bounds["height"])

        def global_point(self, point: dict[str, int]) -> QPointF:
            return QPointF(point["x"] - self.bounds["left"], point["y"] - self.bounds["top"])

        def paintEvent(self, event: Any) -> None:
            del event
            painter = QPainter(self)
            painter.setRenderHint(QPainter.Antialiasing, True)
            if self.mode == "detection":
                self._paint_detection(painter)
            else:
                self._paint_preview(painter)

        def _paint_detection(self, painter: QPainter) -> None:
            font = QFont("Segoe UI", 9)
            font.setBold(True)
            painter.setFont(font)
            for element in self.elements:
                box = element["bbox"]
                rect = QRect(
                    box["x"] - self.bounds["left"],
                    box["y"] - self.bounds["top"],
                    box["width"],
                    box["height"],
                )
                color = QColor(60, 220, 120, 235) if element["kind"] == "text" else QColor(40, 190, 255, 235)
                painter.setPen(QPen(color, 2))
                painter.setBrush(Qt.NoBrush)
                painter.drawRect(rect)
                if self.show_ids:
                    label = element["element_id"]
                    metrics = painter.fontMetrics()
                    label_width = metrics.horizontalAdvance(label) + 8
                    label_rect = QRect(rect.x(), max(0, rect.y() - 20), label_width, 19)
                    painter.fillRect(label_rect, QColor(0, 0, 0, 210))
                    painter.setPen(QPen(color, 1))
                    painter.drawText(label_rect, Qt.AlignCenter, label)

        def _paint_preview(self, painter: QPainter) -> None:
            points = self.preview_data.get("points", [])
            action = self.preview_data.get("action", "action")
            text = self.preview_data.get("text", "")
            accent = QColor(255, 70, 70, 255)
            painter.setPen(QPen(accent, 5))
            painter.setBrush(QColor(255, 70, 70, 70))
            local_points = [self.global_point(point) for point in points]

            if action == "drag" and len(local_points) >= 2:
                start, end = local_points[0], local_points[1]
                painter.drawEllipse(start, 12, 12)
                painter.drawLine(start, end)
                angle = math.atan2(end.y() - start.y(), end.x() - start.x())
                arrow_size = 18
                left = QPointF(
                    end.x() - arrow_size * math.cos(angle - math.pi / 6),
                    end.y() - arrow_size * math.sin(angle - math.pi / 6),
                )
                right = QPointF(
                    end.x() - arrow_size * math.cos(angle + math.pi / 6),
                    end.y() - arrow_size * math.sin(angle + math.pi / 6),
                )
                painter.drawLine(end, left)
                painter.drawLine(end, right)
                painter.drawEllipse(end, 15, 15)
            elif action in {"click", "double_click"}:
                for point in local_points:
                    painter.drawEllipse(point, 15, 15)
                    painter.drawLine(point.x() - 22, point.y(), point.x() + 22, point.y())
                    painter.drawLine(point.x(), point.y() - 22, point.x(), point.y() + 22)
                    if action == "double_click":
                        painter.drawEllipse(point, 25, 25)
            elif action == "hover":
                hover_pen = QPen(QColor(255, 190, 30, 255), 5)
                hover_pen.setStyle(Qt.DashLine)
                painter.setPen(hover_pen)
                for point in local_points:
                    painter.drawEllipse(point, 24, 24)
            elif action == "keyboard":
                painter.setPen(QPen(QColor(110, 170, 255, 255), 4))
                for point in local_points:
                    painter.drawRoundedRect(
                        QRect(int(point.x() - 24), int(point.y() - 16), 48, 32), 6, 6
                    )
            else:
                for point in local_points:
                    painter.drawEllipse(point, 10, 10)

            default_labels = {
                "click": "CLICK",
                "double_click": "DOUBLE CLICK",
                "hover": "HOVER",
                "drag": "DRAG",
                "keyboard": "KEYBOARD",
                "text": "INSTRUCTION",
            }
            label = text or default_labels.get(action, action)
            anchor_x = int(local_points[0].x()) if local_points else 30
            anchor_y = int(local_points[0].y()) if local_points else 30
            font = QFont("Segoe UI", 13)
            font.setBold(True)
            painter.setFont(font)
            metrics = painter.fontMetrics()
            width = min(max(metrics.horizontalAdvance(label) + 24, 180), max(180, self.width() - 20))
            rect = QRect(max(10, min(anchor_x + 24, self.width() - width - 10)), max(10, anchor_y - 25), width, 42)
            painter.fillRect(rect, QColor(15, 15, 15, 230))
            painter.setPen(QPen(QColor(255, 255, 255, 255), 1))
            painter.drawText(rect, Qt.AlignCenter, label)

    app = QApplication.instance() or QApplication([])
    window = OverlayWindow()
    state: dict[str, Any] = {
        "enabled": False,
        "opacity": 0.25,
        "show_ids": True,
        "bounds": {"left": 0, "top": 0, "width": 1, "height": 1},
        "elements": [],
    }

    def show_detection() -> None:
        window.mode = "detection"
        window.elements = state["elements"]
        window.show_ids = state["show_ids"]
        window.set_bounds(state["bounds"])
        window.setWindowOpacity(state["opacity"])
        if state["enabled"]:
            window.show()
            window.raise_()
            window.update()
        else:
            window.hide()

    def process_commands() -> None:
        while connection.poll():
            try:
                command = connection.recv()
            except EOFError:
                app.quit()
                return
            kind = command.get("command")
            try:
                if kind == "configure":
                    state["enabled"] = bool(command["enabled"])
                    state["opacity"] = float(command["opacity"])
                    state["show_ids"] = bool(command["show_ids"])
                    show_detection()
                elif kind == "detection":
                    state["bounds"] = command["bounds"]
                    state["elements"] = command["elements"]
                    show_detection()
                elif kind == "hide":
                    window.hide()
                elif kind == "restore":
                    show_detection()
                elif kind == "preview":
                    window.mode = "preview"
                    window.preview_data = command["data"]
                    window.set_bounds(command["bounds"])
                    window.setWindowOpacity(1.0)
                    window.show()
                    window.raise_()
                    window.update()
                elif kind == "shutdown":
                    connection.send({"ok": True})
                    app.quit()
                    return
                connection.send({"ok": True})
            except Exception as exc:
                connection.send({"ok": False, "error": str(exc)})

    timer = QTimer()
    timer.timeout.connect(process_commands)
    timer.start(15)
    connection.send({"ready": True})
    app.exec()


class OverlayController:
    def __init__(self, opacity: float = 0.25) -> None:
        self._opacity = opacity
        self._enabled = False
        self._show_ids = True
        self._available = False
        self._process: multiprocessing.Process | None = None
        self._connection: Connection | None = None
        self._lock = threading.Lock()
        self._last_bounds: dict[str, int] | None = None
        self._last_elements: list[dict[str, Any]] = []

    @property
    def status(self) -> OverlayStatus:
        return OverlayStatus(
            available=self._available,
            enabled=self._enabled,
            opacity=self._opacity,
            show_ids=self._show_ids,
        )

    def start(self, timeout: float = 5.0) -> None:
        if self._process is not None and self._process.is_alive():
            return
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(target=_overlay_main, args=(child,), name="gui-mcp-overlay", daemon=True)
        process.start()
        self._process = process
        self._connection = parent
        if parent.poll(timeout):
            response = parent.recv()
            self._available = bool(response.get("ready"))
        else:
            self._available = False

    def _send(self, command: dict[str, Any], timeout: float = 2.0) -> bool:
        with self._lock:
            if not self._available or self._connection is None or self._process is None:
                return False
            if not self._process.is_alive():
                self._available = False
                return False
            try:
                self._connection.send(command)
                if not self._connection.poll(timeout):
                    return False
                return bool(self._connection.recv().get("ok"))
            except (BrokenPipeError, EOFError, OSError):
                self._available = False
                return False

    def configure(self, enabled: bool, opacity: float, show_ids: bool) -> bool:
        self._enabled = enabled
        self._opacity = opacity
        self._show_ids = show_ids
        return self._send(
            {"command": "configure", "enabled": enabled, "opacity": opacity, "show_ids": show_ids}
        )

    def update_detection(self, bounds: Bounds, elements: list[Element]) -> bool:
        self._last_bounds = bounds.model_dump()
        self._last_elements = [element.model_dump() for element in elements]
        return self._send(
            {
                "command": "detection",
                "bounds": self._last_bounds,
                "elements": self._last_elements,
            }
        )

    def hide_for_capture(self) -> bool:
        return self._send({"command": "hide"})

    def restore(self) -> bool:
        return self._send({"command": "restore"})

    def preview(self, action: str, points: list[Point], bounds: Bounds, text: str = "") -> bool:
        return self._send(
            {
                "command": "preview",
                "bounds": bounds.model_dump(),
                "data": {
                    "action": action,
                    "points": [point.model_dump() for point in points],
                    "text": text,
                },
            }
        )

    def close(self) -> None:
        process = self._process
        if process is None:
            return
        if process.is_alive():
            self._send({"command": "shutdown"}, timeout=1.0)
            process.join(timeout=2.0)
        if process.is_alive():
            process.terminate()
            process.join(timeout=1.0)
        self._available = False
        if self._connection is not None:
            self._connection.close()
        self._connection = None
        self._process = None
