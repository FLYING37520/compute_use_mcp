from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class Settings:
    model_dir: Path = _project_root() / "GPA_GUI_model"
    default_detector_size: int = 960
    confidence_threshold: float = 0.05
    iou_threshold: float = 0.7
    jpeg_quality: int = 40
    snapshot_limit: int = 8
    overlay_opacity: float = 0.25
    preview_delay: float = 0.5

    @classmethod
    def from_environment(cls) -> "Settings":
        defaults = cls()
        return cls(
            model_dir=Path(os.environ.get("GUI_MCP_MODEL_DIR", str(defaults.model_dir))).resolve(),
            default_detector_size=int(os.environ.get("GUI_MCP_DETECTOR_SIZE", "960")),
            confidence_threshold=float(os.environ.get("GUI_MCP_CONFIDENCE", "0.05")),
            iou_threshold=float(os.environ.get("GUI_MCP_IOU", "0.7")),
            jpeg_quality=int(os.environ.get("GUI_MCP_JPEG_QUALITY", "40")),
            snapshot_limit=int(os.environ.get("GUI_MCP_SNAPSHOT_LIMIT", "8")),
            overlay_opacity=float(os.environ.get("GUI_MCP_OVERLAY_OPACITY", "0.25")),
            preview_delay=float(os.environ.get("GUI_MCP_PREVIEW_DELAY", "0.5")),
        )

    def model_path(self, detector_size: int) -> Path:
        names = {
            640: "gpa_model.onnx",
            960: "gpa_model_960.onnx",
            1280: "gpa_model_1280.onnx",
        }
        if detector_size not in names:
            raise ValueError("detector_size must be one of 640, 960, or 1280")
        path = self.model_dir / names[detector_size]
        if not path.is_file():
            raise FileNotFoundError(f"GPA model not found: {path}")
        return path

    def validate(self) -> None:
        self.model_path(self.default_detector_size)
        if not 1 <= self.jpeg_quality <= 95:
            raise ValueError("jpeg_quality must be between 1 and 95")
        if not 0.05 <= self.overlay_opacity <= 1.0:
            raise ValueError("overlay_opacity must be between 0.05 and 1.0")
        if self.snapshot_limit < 1:
            raise ValueError("snapshot_limit must be positive")
