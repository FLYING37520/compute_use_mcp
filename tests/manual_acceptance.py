from __future__ import annotations

import argparse
import ctypes
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "0")
os.environ.setdefault("QT_SCALE_FACTOR", "1")
try:
    ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
except (AttributeError, OSError):
    pass

from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class DragLabel(QLabel):
    def __init__(self, logger) -> None:
        super().__init__("Drag me")
        self.logger = logger
        self.origin: QPoint | None = None
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#2878d0;color:white;border-radius:8px;font-size:16px")
        self.setFixedSize(120, 60)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.origin = event.position().toPoint()
        self.logger("drag_press")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.origin is not None and event.buttons() & Qt.LeftButton:
            self.move(self.mapToParent(event.position().toPoint() - self.origin))

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        del event
        self.origin = None
        self.logger("drag_release")


class HoverButton(QPushButton):
    def __init__(self, label: str, logger) -> None:
        super().__init__(label)
        self.logger = logger

    def enterEvent(self, event) -> None:
        self.logger("button_hover")
        super().enterEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.logger("button_double_clicked")
        super().mouseDoubleClickEvent(event)


class AcceptanceWindow(QMainWindow):
    def __init__(self, event_file: Path | None) -> None:
        super().__init__()
        self.event_file = event_file
        self.events: list[dict[str, str]] = []
        self.setWindowTitle("GUI MCP Acceptance Window")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.setGeometry(120, 120, 720, 520)
        root = QWidget()
        layout = QVBoxLayout(root)
        self.instructions = QLabel("Safe GUI_MCP target — test real input only inside this window")
        self.instructions.setStyleSheet("font-size:18px;font-weight:600")
        layout.addWidget(self.instructions)
        self.button = HoverButton("Click / Double-click target", self.record)
        self.button.setMinimumHeight(58)
        self.button.clicked.connect(lambda: self.record("button_clicked"))
        layout.addWidget(self.button)
        self.input = QLineEdit()
        self.input.setPlaceholderText("Unicode typing target")
        self.input.textChanged.connect(lambda value: self.record("text", value))
        layout.addWidget(self.input)
        self.drag = DragLabel(self.record)
        layout.addWidget(self.drag)
        self.log = QTextEdit()
        self.log.setReadOnly(True)
        layout.addWidget(self.log)
        self.setCentralWidget(root)

    def record(self, event: str, value: str = "") -> None:
        item = {"at": datetime.now().isoformat(), "event": event, "value": value}
        self.events.append(item)
        self.log.append(json.dumps(item, ensure_ascii=False))
        if self.event_file:
            self.event_file.write_text(json.dumps(self.events, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready-file", type=Path)
    parser.add_argument("--event-file", type=Path)
    args = parser.parse_args()
    app = QApplication([])
    window = AcceptanceWindow(args.event_file)
    window.show()
    window.raise_()
    window.activateWindow()

    def publish_ready() -> None:
        if not args.ready_file:
            return
        geometry = window.geometry()

        def center(widget) -> dict[str, int]:
            rectangle = RECT()
            if not ctypes.windll.user32.GetWindowRect(int(widget.winId()), ctypes.byref(rectangle)):
                raise ctypes.WinError(ctypes.get_last_error())
            return {
                "x": (rectangle.left + rectangle.right) // 2,
                "y": (rectangle.top + rectangle.bottom) // 2,
            }

        payload = {
            "left": geometry.left(),
            "top": geometry.top(),
            "width": geometry.width(),
            "height": geometry.height(),
            "button": center(window.button),
            "input": center(window.input),
            "drag": center(window.drag),
        }
        args.ready_file.write_text(json.dumps(payload), encoding="utf-8")

    QTimer.singleShot(300, publish_ready)
    app.exec()


if __name__ == "__main__":
    main()
