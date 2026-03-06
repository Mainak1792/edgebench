"""TensorFlow Lite inference backend."""

from pathlib import Path
from typing import Any

import numpy as np

from edge_bench.backends.base import BaseBackend


class TFLiteBackend(BaseBackend):
    """Benchmark backend using TFLite Runtime."""

    def load(self, model_path: Path, device: str = "auto") -> Any:
        """Load a TFLite model."""
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            try:
                from tensorflow.lite.python.interpreter import Interpreter
            except ImportError:
                raise ImportError(
                    "TFLite Runtime not found. Install it:\n"
                    "  pip install edge-bench[tflite]\n"
                    "  # Or: pip install tflite-runtime"
                )

        interpreter = Interpreter(model_path=str(model_path))
        interpreter.allocate_tensors()
        return interpreter

    def run(self, session: Any, input_data: np.ndarray) -> Any:
        """Run inference with the TFLite interpreter."""
        input_details = session.get_input_details()
        output_details = session.get_output_details()

        # Handle quantized models
        input_dtype = input_details[0]["dtype"]
        if input_dtype != np.float32:
            quant_params = input_details[0].get("quantization_parameters", {})
            scale = quant_params.get("scales", [1.0])
            zero_point = quant_params.get("zero_points", [0])
            if len(scale) > 0 and scale[0] != 0:
                input_data = (input_data / scale[0] + zero_point[0]).astype(input_dtype)

        session.set_tensor(input_details[0]["index"], input_data)
        session.invoke()

        outputs = []
        for detail in output_details:
            outputs.append(session.get_tensor(detail["index"]))
        return outputs

    def get_default_input_shape(self, session: Any) -> tuple:
        """Extract input shape from TFLite model."""
        input_details = session.get_input_details()
        return tuple(input_details[0]["shape"])
