"""JSON report exporter — structured output for CI/CD and data sharing."""

import json
from datetime import datetime, timezone
from pathlib import Path

from edge_bench import __version__


def save_json_report(config, results: dict, output_path: str):
    """Save benchmark results as a structured JSON file."""
    # Remove raw latencies from the summary (keep file clean)
    clean_results = {k: v for k, v in results.items() if k != "all_latencies_ms"}

    report = {
        "edge_bench_version": __version__,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model": {
            "name": config.model_path.name,
            "path": str(config.model_path),
            "format": config.model_format,
            "size_mb": round(config.model_size_mb, 2),
        },
        "config": {
            "mode": config.mode,
            "warmup_iterations": config.warmup_iterations,
            "benchmark_iterations": config.benchmark_iterations,
            "input_shape": config.input_shape,
            "device": config.device,
        },
        "hardware": config.hardware_info,
        "results": clean_results,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
