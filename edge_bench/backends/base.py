"""Abstract base class for inference backends."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional

import numpy as np


class BaseBackend(ABC):
    """Interface that all inference backends must implement."""

    @abstractmethod
    def load(self, model_path: Path, device: str = "auto") -> Any:
        """Load a model and return a session/handle."""
        ...

    @abstractmethod
    def run(self, session: Any, input_data: np.ndarray) -> Any:
        """Run inference on a numpy input. Returns raw output."""
        ...

    @abstractmethod
    def get_default_input_shape(self, session: Any) -> tuple:
        """Return the default input shape for the model."""
        ...

    def run_llm(self, session: Any, prompt: str, max_tokens: int = 128) -> dict:
        """Run LLM inference. Override in LLM-capable backends."""
        raise NotImplementedError(f"{self.__class__.__name__} does not support LLM inference")
