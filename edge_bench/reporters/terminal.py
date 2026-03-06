"""Rich terminal reporter — the pretty box output everyone will screenshot."""

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from edge_bench import __version__


def print_results(console: Console, config, results: dict):
    """Print benchmark results as a beautiful terminal panel."""
    table = Table(show_header=False, box=None, padding=(0, 2), expand=True)
    table.add_column("Key", style="bold", min_width=16)
    table.add_column("Value", min_width=40)

    # Header info
    table.add_row("Model", f"{config.model_path.name} ({config.model_size_mb:.1f} MB)")
    table.add_row("Device", config.hardware_info.get("platform_name", "Unknown"))

    runtime_str = ", ".join(config.hardware_info.get("runtimes", [])) or "default"
    table.add_row("Runtime", runtime_str)
    table.add_row("", "")  # spacer

    # Latency
    p50 = results["latency_p50_ms"]
    p95 = results["latency_p95_ms"]
    p99 = results["latency_p99_ms"]
    table.add_row(
        "Latency (ms)",
        f"p50: {p50:.1f}  │  p95: {p95:.1f}  │  p99: {p99:.1f}",
    )

    # Throughput
    tp = results["throughput"]
    unit = results.get("throughput_unit", "FPS")
    table.add_row("Throughput", f"{tp:.1f} {unit}")

    # Memory
    mem_peak = results["memory_peak_mb"]
    mem_avg = results["memory_avg_mb"]
    table.add_row("Memory", f"Peak: {mem_peak:.0f} MB  │  Avg: {mem_avg:.0f} MB")

    # CPU
    cpu_avg = results["cpu_percent_avg"]
    table.add_row("CPU Load", f"{cpu_avg:.1f}%")

    # GPU
    gpu_avg = results.get("gpu_percent_avg", 0)
    if gpu_avg > 0:
        table.add_row("GPU Load", f"{gpu_avg:.1f}%")

    # Temperature
    temp_start = results.get("temp_start_c")
    temp_peak = results.get("temp_peak_c")
    if temp_start is not None and temp_peak is not None:
        delta = temp_peak - temp_start
        color = "green" if delta < 10 else "yellow" if delta < 20 else "red"
        table.add_row(
            "Temperature",
            f"Start: {temp_start:.0f}°C  │  Peak: {temp_peak:.0f}°C  ([{color}]+{delta:.0f}°C[/{color}])",
        )

    # Power
    power = results.get("power_est_w")
    if power is not None:
        table.add_row("Power (est.)", f"~{power:.1f} W")

    panel = Panel(
        table,
        title=f"[bold]edge-bench v{__version__}[/bold]",
        border_style="blue",
        padding=(1, 2),
    )

    console.print()
    console.print(panel)
    console.print()

    # Print latency distribution summary
    std = results["latency_std_ms"]
    mean = results["latency_mean_ms"]
    cv = (std / mean * 100) if mean > 0 else 0
    stability = "stable" if cv < 10 else "moderate variance" if cv < 25 else "high variance"
    stability_color = "green" if cv < 10 else "yellow" if cv < 25 else "red"

    console.print(
        f"  [dim]Mean: {mean:.1f}ms ± {std:.1f}ms "
        f"([{stability_color}]{stability}[/{stability_color}], "
        f"n={results['iterations']})[/dim]"
    )
