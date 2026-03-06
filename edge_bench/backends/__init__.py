"""Backend registry — routes model formats to inference engines."""

from __future__ import annotations
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from edge_bench.backends.base import BaseBackend


def get_backend(model_format: str, device: str = "auto") -> "BaseBackend":
    """Get the appropriate backend for a model format.

    Args:
        model_format: One of 'onnx', 'tflite', 'gguf', 'tensorrt'
        device: Target device ('auto', 'cpu', 'cuda')

    Returns:
        Backend instance ready for inference
    """
    if model_format == "onnx":
        from edge_bench.backends.onnx_backend import ONNXBackend
        return ONNXBackend()
    elif model_format == "tflite":
        from edge_bench.backends.tflite_backend import TFLiteBackend
        return TFLiteBackend()
    elif model_format == "gguf":
        from edge_bench.backends.gguf_backend import GGUFBackend
        return GGUFBackend()
    else:
        raise ValueError(
            f"Unsupported model format: '{model_format}'. "
            f"Supported formats: onnx, tflite, gguf"
        )
