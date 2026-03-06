"""llama.cpp (GGUF) inference backend for LLM benchmarking."""

from pathlib import Path
from typing import Any

import numpy as np

from edge_bench.backends.base import BaseBackend


class GGUFBackend(BaseBackend):
    """Benchmark backend using llama-cpp-python for GGUF models."""

    def load(self, model_path: Path, device: str = "auto") -> Any:
        """Load a GGUF model via llama-cpp-python."""
        try:
            from llama_cpp import Llama
        except ImportError:
            raise ImportError(
                "llama-cpp-python not found. Install it:\n"
                "  pip install edge-bench[llm]\n"
                "  # Or: pip install llama-cpp-python\n"
                "  # For CUDA: CMAKE_ARGS='-DGGML_CUDA=on' pip install llama-cpp-python"
            )

        n_gpu_layers = -1 if device in ("auto", "cuda") else 0

        model = Llama(
            model_path=str(model_path),
            n_ctx=2048,
            n_threads=4,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        return model

    def run(self, session: Any, input_data: np.ndarray) -> Any:
        """Not used for LLMs — use run_llm instead."""
        raise NotImplementedError("Use run_llm() for GGUF models")

    def run_llm(self, session: Any, prompt: str, max_tokens: int = 128) -> dict:
        """Run LLM text generation and return token count + output."""
        output = session(
            prompt,
            max_tokens=max_tokens,
            echo=False,
            temperature=0.0,  # Deterministic for benchmarking
        )

        text = output["choices"][0]["text"] if output["choices"] else ""
        tokens_generated = output["usage"]["completion_tokens"]

        return {
            "text": text,
            "tokens_generated": tokens_generated,
            "prompt_tokens": output["usage"]["prompt_tokens"],
        }

    def get_default_input_shape(self, session: Any) -> tuple:
        """Not applicable for LLMs."""
        return (1,)
