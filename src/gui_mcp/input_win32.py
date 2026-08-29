from __future__ import annotations

import ctypes
import os
import time
from ctypes import wintypes

from .models import Point


if os.name == "nt":
    ULONG_PTR = wintypes.WPARAM

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class INPUTUNION(ctypes.Union):
        _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT)]

    class INPUT(ctypes.Structure):
        _anonymous_ = ("union",)
        _fields_ = [("type", wintypes.DWORD), ("union", INPUTUNION)]


INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_MIDDLEDOWN = 0x0020
MOUSEEVENTF_MIDDLEUP = 0x0040
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_UNICODE = 0x0004


VK_NAMES = {
    "backspace": 0x08,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "shift": 0x10,
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "pause": 0x13,
    "capslock": 0x14,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "pageup": 0x21,
    "pagedown": 0x22,
    "end": 0x23,
    "home": 0x24,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
    "insert": 0x2D,
    "delete": 0x2E,
    "win": 0x5B,
    "windows": 0x5B,
}
VK_NAMES.update({f"f{index}": 0x6F + index for index in range(1, 25)})


class Win32Input:
    def __init__(self) -> None:
        if os.name != "nt":
            raise RuntimeError("Win32 input injection is only available on Windows")
        self.user32 = ctypes.windll.user32

    def _send(self, inputs: list[INPUT]) -> None:
        if not inputs:
            return
        array_type = INPUT * len(inputs)
        sent = self.user32.SendInput(len(inputs), array_type(*inputs), ctypes.sizeof(INPUT))
        if sent != len(inputs):
            raise ctypes.WinError(ctypes.get_last_error())

    def cursor_position(self) -> Point:
        cursor = wintypes.POINT()
        if not self.user32.GetCursorPos(ctypes.byref(cursor)):
            raise ctypes.WinError(ctypes.get_last_error())
        return Point(x=cursor.x, y=cursor.y)

    def _mouse_input(self, flags: int, dx: int = 0, dy: int = 0) -> INPUT:
        return INPUT(type=INPUT_MOUSE, mi=MOUSEINPUT(dx, dy, 0, flags, 0, 0))

    def _absolute(self, point: Point) -> tuple[int, int]:
        left = self.user32.GetSystemMetrics(76)
        top = self.user32.GetSystemMetrics(77)
        width = self.user32.GetSystemMetrics(78)
        height = self.user32.GetSystemMetrics(79)
        x = round((point.x - left) * 65535 / max(1, width - 1))
        y = round((point.y - top) * 65535 / max(1, height - 1))
        return max(0, min(65535, x)), max(0, min(65535, y))

    def move(self, point: Point, duration: float = 0.0) -> None:
        if duration <= 0:
            x, y = self._absolute(point)
            self._send([self._mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, x, y)])
            return
        cursor = wintypes.POINT()
        self.user32.GetCursorPos(ctypes.byref(cursor))
        start = Point(x=cursor.x, y=cursor.y)
        steps = max(2, int(duration * 60))
        sleep_time = duration / steps
        for index in range(1, steps + 1):
            fraction = index / steps
            current = Point(
                x=round(start.x + (point.x - start.x) * fraction),
                y=round(start.y + (point.y - start.y) * fraction),
            )
            x, y = self._absolute(current)
            self._send([self._mouse_input(MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK, x, y)])
            time.sleep(sleep_time)

    def click(self, point: Point, button: str = "left", count: int = 1, interval: float = 0.15) -> None:
        flags = {
            "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }
        if button not in flags:
            raise ValueError("button must be left, right, or middle")
        self.move(point)
        down, up = flags[button]
        for index in range(count):
            self._send([self._mouse_input(down), self._mouse_input(up)])
            if index + 1 < count:
                time.sleep(interval)

    def drag(self, start: Point, end: Point, button: str = "left", duration: float = 0.5) -> None:
        flags = {
            "left": (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            "right": (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            "middle": (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }
        if button not in flags:
            raise ValueError("button must be left, right, or middle")
        down, up = flags[button]
        self.move(start)
        self._send([self._mouse_input(down)])
        try:
            self.move(end, duration)
        finally:
            self._send([self._mouse_input(up)])

    def _keyboard_input(self, vk: int = 0, scan: int = 0, flags: int = 0) -> INPUT:
        return INPUT(type=INPUT_KEYBOARD, ki=KEYBDINPUT(vk, scan, flags, 0, 0))

    def type_text(self, text: str, interval: float = 0.02) -> None:
        for character in text:
            units = character.encode("utf-16-le", errors="surrogatepass")
            for offset in range(0, len(units), 2):
                scan = int.from_bytes(units[offset : offset + 2], "little")
                self._send(
                    [
                        self._keyboard_input(scan=scan, flags=KEYEVENTF_UNICODE),
                        self._keyboard_input(scan=scan, flags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                    ]
                )
            if interval:
                time.sleep(interval)

    def _key_spec(self, key: str) -> tuple[int, list[int]]:
        normalized = key.strip().lower().replace("_", "").replace("-", "").replace(" ", "")
        if normalized in VK_NAMES:
            return VK_NAMES[normalized], []
        if len(key) == 1:
            value = self.user32.VkKeyScanW(ord(key))
            if value == -1:
                raise ValueError(f"unsupported key: {key}")
            modifier_state = (value >> 8) & 0xFF
            modifiers = []
            if modifier_state & 1:
                modifiers.append(VK_NAMES["shift"])
            if modifier_state & 2:
                modifiers.append(VK_NAMES["ctrl"])
            if modifier_state & 4:
                modifiers.append(VK_NAMES["alt"])
            return value & 0xFF, modifiers
        raise ValueError(f"unsupported key: {key}")

    def press_keys(self, keys: list[str], mode: str = "chord", interval: float = 0.05) -> None:
        if not keys:
            raise ValueError("keys must not be empty")
        specs = [self._key_spec(key) for key in keys]
        if mode == "chord":
            virtual_keys: list[int] = []
            for key, modifiers in specs:
                for modifier in modifiers:
                    if modifier not in virtual_keys:
                        virtual_keys.append(modifier)
                if key not in virtual_keys:
                    virtual_keys.append(key)
            self._send([self._keyboard_input(vk=key) for key in virtual_keys])
            self._send(
                [self._keyboard_input(vk=key, flags=KEYEVENTF_KEYUP) for key in reversed(virtual_keys)]
            )
        elif mode == "sequence":
            for index, (key, modifiers) in enumerate(specs):
                self._send([self._keyboard_input(vk=modifier) for modifier in modifiers])
                self._send([self._keyboard_input(vk=key), self._keyboard_input(vk=key, flags=KEYEVENTF_KEYUP)])
                self._send(
                    [self._keyboard_input(vk=modifier, flags=KEYEVENTF_KEYUP) for modifier in reversed(modifiers)]
                )
                if index + 1 < len(specs):
                    time.sleep(interval)
        else:
            raise ValueError("mode must be chord or sequence")
