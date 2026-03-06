"""ONNX Runtime inference backend."""

from pathlib import Path
from typing import Any

import numpy as np

from edge_bench.backends.base import BaseBackend


class ONNXBackend(BaseBackend):
    """Benchmark backend using ONNX Runtime."""

    def load(self, model_path: Path, device: str = "auto") -> Any:
        """Load an ONNX model with the best available execution provider."""
        try:
            import onnxruntime as ort
        except ImportError:
            raise ImportError(
                "ONNX Runtime not found. Install it:\n"
                "  pip install edge-bench[onnx]      # CPU only\n"
                "  pip install edge-bench[cuda]       # NVIDIA GPU"
            )

        # Select execution providers
        available = ort.get_available_providers()
        if device == "cuda" or (device == "auto" and "CUDAExecutionProvider" in available):
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "tensorrt" or (device == "auto" and "TensorrtExecutionProvider" in available):
            providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        # Filter to only available providers
        providers = [p for p in providers if p in available]

        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        session = ort.InferenceSession(str(model_path), sess_options, providers=providers)

        return session

    def run(self, session: Any, input_data: np.ndarray) -> Any:
        """Run inference with the ONNX session."""
        input_name = session.get_inputs()[0].name
        return session.run(None, {input_name: input_data})

    def get_default_input_shape(self, session: Any) -> tuple:
        """Extract input shape from the ONNX model metadata."""
        inp = session.get_inputs()[0]
        shape = []
        for dim in inp.shape:
            if isinstance(dim, int):
                shape.append(dim)
            else:
                # Dynamic dimension — default to 1 for batch, 224 for spatial
                shape.append(1 if len(shape) == 0 else 224)
        return tuple(shape) if shape else (1, 3, 224, 224)
