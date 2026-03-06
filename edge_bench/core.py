"""Core benchmark engine — orchestrates model loading, inference, and metric collection."""

import time
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import psutil

from edge_bench.utils.hardware import get_thermal_reading, get_gpu_utilization
from edge_bench.backends import get_backend


@dataclass
class BenchmarkConfig:
    """Configuration for a benchmark run."""

    model_path: Path
    model_format: str
    model_size_mb: float
    warmup_iterations: int = 5
    benchmark_iterations: int = 50
    input_shape: Optional[tuple] = None
    mode: str = "vision"  # "vision" or "llm"
    prompt: str = "The quick brown fox jumps over"
    max_tokens: int = 128
    device: str = "auto"
    hardware_info: dict = field(default_factory=dict)


def run_benchmark(config: BenchmarkConfig) -> dict:
    """Run a full benchmark and return results dict.

    Returns:
        dict with keys: latency_p50_ms, latency_p95_ms, latency_p99_ms,
        latency_mean_ms, latency_std_ms, throughput, memory_peak_mb,
        memory_avg_mb, cpu_percent_avg, gpu_percent_avg, temp_start_c,
        temp_peak_c, power_est_w
    """
    backend = get_backend(config.model_format, config.device)

    # Load model
    session = backend.load(config.model_path, config.device)

    # Prepare input
    if config.mode == "llm":
        test_input = config.prompt
    else:
        input_shape = config.input_shape or backend.get_default_input_shape(session)
        test_input = np.random.rand(*input_shape).astype(np.float32)

    # Warmup
    for _ in range(config.warmup_iterations):
        if config.mode == "llm":
            backend.run_llm(session, test_input, max_tokens=8)
        else:
            backend.run(session, test_input)

    # Benchmark
    latencies = []
    memory_readings = []
    cpu_readings = []
    gpu_readings = []
    temp_readings = []

    process = psutil.Process()
    temp_start = get_thermal_reading()

    for i in range(config.benchmark_iterations):
        # Memory before
        mem_before = process.memory_info().rss / (1024 * 1024)  # MB

        # Timed inference
        t0 = time.perf_counter()
        if config.mode == "llm":
            result = backend.run_llm(session, test_input, max_tokens=config.max_tokens)
        else:
            result = backend.run(session, test_input)
        t1 = time.perf_counter()

        latency_ms = (t1 - t0) * 1000
        latencies.append(latency_ms)

        # System metrics
        mem_after = process.memory_info().rss / (1024 * 1024)
        memory_readings.append(max(mem_before, mem_after))
        cpu_readings.append(psutil.cpu_percent(interval=None))
        gpu_readings.append(get_gpu_utilization())
        temp_readings.append(get_thermal_reading())

    temp_peak = max(temp_readings) if temp_readings else None

    # Compute LLM-specific metrics
    if config.mode == "llm":
        tokens_per_run = config.max_tokens
        total_time_s = sum(latencies) / 1000
        throughput = (tokens_per_run * config.benchmark_iterations) / total_time_s
        throughput_unit = "tok/s"
    else:
        throughput = 1000 / statistics.mean(latencies) if latencies else 0
        throughput_unit = "FPS"

    # Estimate power (heuristic based on platform)
    power_est = _estimate_power(config.hardware_info, cpu_readings, gpu_readings)

    latencies_sorted = sorted(latencies)
    n = len(latencies_sorted)

    return {
        "latency_p50_ms": latencies_sorted[int(n * 0.50)] if n else 0,
        "latency_p95_ms": latencies_sorted[int(n * 0.95)] if n else 0,
        "latency_p99_ms": latencies_sorted[int(n * 0.99)] if n else 0,
        "latency_mean_ms": statistics.mean(latencies) if latencies else 0,
        "latency_std_ms": statistics.stdev(latencies) if len(latencies) > 1 else 0,
        "latency_min_ms": min(latencies) if latencies else 0,
        "latency_max_ms": max(latencies) if latencies else 0,
        "throughput": throughput,
        "throughput_unit": throughput_unit,
        "memory_peak_mb": max(memory_readings) if memory_readings else 0,
        "memory_avg_mb": statistics.mean(memory_readings) if memory_readings else 0,
        "cpu_percent_avg": statistics.mean(cpu_readings) if cpu_readings else 0,
        "gpu_percent_avg": statistics.mean(gpu_readings) if gpu_readings else 0,
        "temp_start_c": temp_start,
        "temp_peak_c": temp_peak,
        "power_est_w": power_est,
        "iterations": config.benchmark_iterations,
        "all_latencies_ms": latencies,
    }


def _estimate_power(hw_info: dict, cpu_readings: list, gpu_readings: list) -> Optional[float]:
    """Rough power estimation based on platform and utilization.

    These are approximate TDP-based estimates. For real measurements,
    use hardware power monitors (INA219, USB power meter, etc.).
    """
    platform = hw_info.get("platform_type", "unknown")
    avg_cpu = statistics.mean(cpu_readings) if cpu_readings else 50
    avg_gpu = statistics.mean(gpu_readings) if gpu_readings else 0

    # Base TDP estimates per platform (watts)
    tdp_map = {
        "jetson_orin_nano": 15.0,
        "jetson_orin_nx": 25.0,
        "jetson_agx_orin": 60.0,
        "raspberry_pi_5": 12.0,
        "raspberry_pi_4": 7.5,
        "raspberry_pi_3": 5.0,
    }

    base_tdp = tdp_map.get(platform)
    if base_tdp is None:
        return None

    # Scale by utilization (rough linear approximation)
    utilization = max(avg_cpu, avg_gpu) / 100.0
    idle_fraction = 0.3  # ~30% of TDP at idle
    estimated = base_tdp * (idle_fraction + (1 - idle_fraction) * utilization)
    return round(estimated, 1)
