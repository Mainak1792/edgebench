"""Model format detection and metadata extraction."""

from __future__ import annotations

from pathlib import Path


FORMAT_MAP = {
    ".onnx": "onnx",
    ".tflite": "tflite",
    ".gguf": "gguf",
    ".ggml": "gguf",
    ".engine": "tensorrt",
    ".trt": "tensorrt",
}


def detect_model_format(model_path: Path) -> str | None:
    """Detect model format from file extension."""
    suffix = model_path.suffix.lower()
    return FORMAT_MAP.get(suffix)


def get_model_size(model_path: Path) -> float:
    """Get model file size in MB."""
    return model_path.stat().st_size / (1024 * 1024)
