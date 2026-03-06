"""Tests for edge-bench core functionality."""

import json
import platform
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from edge_bench.utils.hardware import detect_hardware, get_thermal_reading
from edge_bench.utils.model_info import detect_model_format, get_model_size
from edge_bench.reporters.markdown_report import format_markdown_table
from edge_bench.reporters.json_report import save_json_report
from edge_bench.core import BenchmarkConfig


class TestModelInfo:
    """Test model format detection."""

    def test_detect_onnx(self, tmp_path):
        f = tmp_path / "model.onnx"
        f.write_bytes(b"\x00" * 1024)
        assert detect_model_format(f) == "onnx"

    def test_detect_tflite(self, tmp_path):
        f = tmp_path / "model.tflite"
        f.write_bytes(b"\x00" * 1024)
        assert detect_model_format(f) == "tflite"

    def test_detect_gguf(self, tmp_path):
        f = tmp_path / "model.gguf"
        f.write_bytes(b"\x00" * 1024)
        assert detect_model_format(f) == "gguf"

    def test_detect_unknown(self, tmp_path):
        f = tmp_path / "model.xyz"
        f.write_bytes(b"\x00" * 1024)
        assert detect_model_format(f) is None

    def test_model_size(self, tmp_path):
        f = tmp_path / "model.onnx"
        f.write_bytes(b"\x00" * (1024 * 1024 * 5))  # 5 MB
        size = get_model_size(f)
        assert abs(size - 5.0) < 0.01


class TestHardwareDetection:
    """Test hardware detection utilities."""

    def test_detect_returns_dict(self):
        hw = detect_hardware()
        assert isinstance(hw, dict)
        assert "platform_type" in hw
        assert "cpu_cores" in hw
        assert "ram_total_mb" in hw
        assert hw["cpu_cores"] > 0
        assert hw["ram_total_mb"] > 0

    def test_detect_has_python_version(self):
        hw = detect_hardware()
        assert hw["python_version"] == platform.python_version()

    def test_detect_runtimes_is_list(self):
        hw = detect_hardware()
        assert isinstance(hw["runtimes"], list)

    def test_thermal_reading_returns_float_or_none(self):
        temp = get_thermal_reading()
        assert temp is None or isinstance(temp, float)


class TestJsonReport:
    """Test JSON report generation."""

    def test_save_json_report(self, tmp_path):
        config = BenchmarkConfig(
            model_path=Path("test_model.onnx"),
            model_format="onnx",
            model_size_mb=6.3,
            hardware_info={"platform_name": "Test", "platform_slug": "test"},
        )
        results = {
            "latency_p50_ms": 12.3,
            "latency_p95_ms": 14.1,
            "latency_p99_ms": 15.8,
            "latency_mean_ms": 12.5,
            "latency_std_ms": 1.2,
            "latency_min_ms": 11.0,
            "latency_max_ms": 16.0,
            "throughput": 78.4,
            "throughput_unit": "FPS",
            "memory_peak_mb": 287,
            "memory_avg_mb": 243,
            "cpu_percent_avg": 34.2,
            "gpu_percent_avg": 0,
            "temp_start_c": 42.0,
            "temp_peak_c": 61.0,
            "power_est_w": 4.8,
            "iterations": 50,
            "all_latencies_ms": [12.0] * 50,
        }

        out = str(tmp_path / "report.json")
        save_json_report(config, results, out)

        with open(out) as f:
            data = json.load(f)

        assert data["model"]["name"] == "test_model.onnx"
        assert data["results"]["latency_p50_ms"] == 12.3
        assert "all_latencies_ms" not in data["results"]  # Should be stripped


class TestMarkdownReport:
    """Test Markdown report generation."""

    def test_format_markdown(self):
        config = BenchmarkConfig(
            model_path=Path("yolov8n.onnx"),
            model_format="onnx",
            model_size_mb=6.3,
            hardware_info={"platform_name": "Jetson Orin Nano"},
        )
        results = {
            "latency_p50_ms": 12.3,
            "latency_p95_ms": 14.1,
            "latency_p99_ms": 15.8,
            "throughput": 78.4,
            "throughput_unit": "FPS",
            "memory_peak_mb": 287,
            "cpu_percent_avg": 34.2,
            "temp_start_c": 42.0,
            "temp_peak_c": 61.0,
            "power_est_w": 4.8,
        }

        md = format_markdown_table(config, results)
        assert "yolov8n.onnx" in md
        assert "Jetson Orin Nano" in md
        assert "78.4 FPS" in md
        assert "edge-bench" in md


class TestBenchmarkConfig:
    """Test config dataclass."""

    def test_defaults(self):
        config = BenchmarkConfig(
            model_path=Path("m.onnx"),
            model_format="onnx",
            model_size_mb=1.0,
        )
        assert config.warmup_iterations == 5
        assert config.benchmark_iterations == 50
        assert config.mode == "vision"
        assert config.device == "auto"
