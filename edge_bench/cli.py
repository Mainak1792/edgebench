"""CLI entry point for edge-bench."""

import json
import os
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from edge_bench import __version__
from edge_bench.core import BenchmarkConfig, run_benchmark
from edge_bench.utils.hardware import detect_hardware, format_hardware_info
from edge_bench.utils.model_info import detect_model_format, get_model_size
from edge_bench.reporters.terminal import print_results
from edge_bench.reporters.json_report import save_json_report
from edge_bench.reporters.html_report import save_html_report
from edge_bench.reporters.markdown_report import format_markdown_table

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="edge-bench")
def cli():
    """edge-bench — One-command benchmarking for ML models on edge hardware."""
    pass


@cli.command()
@click.argument("model_path", type=click.Path(exists=True))
@click.option("--warmup", default=5, help="Number of warmup iterations")
@click.option("--iterations", default=50, help="Number of benchmark iterations")
@click.option("--input-shape", default=None, help="Input shape override (e.g., 1,3,640,640)")
@click.option("--mode", type=click.Choice(["auto", "vision", "llm"]), default="auto",
              help="Benchmark mode")
@click.option("--prompt", default="The quick brown fox jumps over", help="Prompt for LLM mode")
@click.option("--max-tokens", default=128, help="Max tokens to generate in LLM mode")
@click.option(
    "--report",
    type=click.Choice(["terminal", "json", "html", "markdown"]),
    default="terminal",
    help="Report format",
)
@click.option("--output", "-o", default=None, help="Output file path for report")
@click.option("--device", default="auto", help="Force device (cpu, cuda, tensorrt)")
def run(model_path, warmup, iterations, input_shape, mode, prompt, max_tokens,
        report, output, device):
    """Benchmark a model on the current hardware."""
    model_path = Path(model_path)

    # Detect environment
    hw_info = detect_hardware()
    model_format = detect_model_format(model_path)
    model_size = get_model_size(model_path)

    if model_format is None:
        console.print(f"[red]Error:[/red] Unsupported model format: {model_path.suffix}")
        sys.exit(1)

    # Auto-detect mode from format
    if mode == "auto":
        mode = "llm" if model_format == "gguf" else "vision"

    # Parse input shape
    parsed_shape = None
    if input_shape:
        try:
            parsed_shape = tuple(int(x) for x in input_shape.split(","))
        except ValueError:
            console.print("[red]Error:[/red] Invalid input shape. Use format: 1,3,640,640")
            sys.exit(1)

    config = BenchmarkConfig(
        model_path=model_path,
        model_format=model_format,
        model_size_mb=model_size,
        warmup_iterations=warmup,
        benchmark_iterations=iterations,
        input_shape=parsed_shape,
        mode=mode,
        prompt=prompt,
        max_tokens=max_tokens,
        device=device,
        hardware_info=hw_info,
    )

    # Run the benchmark
    console.print()
    with console.status("[bold blue]Running benchmark...", spinner="dots"):
        results = run_benchmark(config)

    # Output results
    if report == "terminal":
        print_results(console, config, results)
    elif report == "json":
        out_path = output or _default_output_path(model_path, hw_info, "json")
        save_json_report(config, results, out_path)
        console.print(f"\n[green]Report saved →[/green] {out_path}")
    elif report == "html":
        out_path = output or _default_output_path(model_path, hw_info, "html")
        save_html_report(config, results, out_path)
        console.print(f"\n[green]Report saved →[/green] {out_path}")
    elif report == "markdown":
        md = format_markdown_table(config, results)
        if output:
            Path(output).write_text(md)
            console.print(f"\n[green]Report saved →[/green] {output}")
        else:
            console.print(md)

    # Always save JSON alongside
    if report != "json":
        json_path = _default_output_path(model_path, hw_info, "json")
        save_json_report(config, results, json_path)
        console.print(f"[dim]JSON saved → {json_path}[/dim]")


@cli.command()
def info():
    """Show detected hardware and available runtimes."""
    hw = detect_hardware()
    console.print()
    console.print(format_hardware_info(hw))


@cli.command()
@click.argument("model_paths", nargs=-1, type=click.Path(exists=True))
@click.option("--warmup", default=5, help="Warmup iterations per model")
@click.option("--iterations", default=50, help="Benchmark iterations per model")
def compare(model_paths, warmup, iterations):
    """Compare multiple models side-by-side."""
    if len(model_paths) < 2:
        console.print("[red]Error:[/red] Need at least 2 models to compare")
        sys.exit(1)

    hw_info = detect_hardware()
    all_results = []

    for mp in model_paths:
        mp = Path(mp)
        model_format = detect_model_format(mp)
        model_size = get_model_size(mp)
        mode = "llm" if model_format == "gguf" else "vision"

        config = BenchmarkConfig(
            model_path=mp,
            model_format=model_format,
            model_size_mb=model_size,
            warmup_iterations=warmup,
            benchmark_iterations=iterations,
            mode=mode,
            device="auto",
            hardware_info=hw_info,
        )

        console.print(f"[blue]Benchmarking:[/blue] {mp.name}...")
        results = run_benchmark(config)
        all_results.append((config, results))

    # Print comparison table
    _print_comparison(console, all_results)


@cli.command()
@click.argument("report_path", type=click.Path(exists=True))
@click.option("--max-latency-p95", type=float, default=None, help="Max p95 latency (ms)")
@click.option("--max-memory", type=float, default=None, help="Max peak memory (MB)")
@click.option("--min-throughput", type=float, default=None, help="Min throughput (FPS or tok/s)")
def check(report_path, max_latency_p95, max_memory, min_throughput):
    """Check benchmark results against thresholds (for CI/CD)."""
    with open(report_path) as f:
        data = json.load(f)

    results = data.get("results", {})
    passed = True

    if max_latency_p95 is not None:
        actual = results.get("latency_p95_ms", 0)
        if actual > max_latency_p95:
            console.print(
                f"[red]FAIL:[/red] p95 latency {actual:.1f}ms > {max_latency_p95:.1f}ms"
            )
            passed = False
        else:
            console.print(
                f"[green]PASS:[/green] p95 latency {actual:.1f}ms <= {max_latency_p95:.1f}ms"
            )

    if max_memory is not None:
        actual = results.get("memory_peak_mb", 0)
        if actual > max_memory:
            console.print(
                f"[red]FAIL:[/red] Peak memory {actual:.0f}MB > {max_memory:.0f}MB"
            )
            passed = False
        else:
            console.print(
                f"[green]PASS:[/green] Peak memory {actual:.0f}MB <= {max_memory:.0f}MB"
            )

    if min_throughput is not None:
        actual = results.get("throughput", 0)
        if actual < min_throughput:
            console.print(
                f"[red]FAIL:[/red] Throughput {actual:.1f} < {min_throughput:.1f}"
            )
            passed = False
        else:
            console.print(
                f"[green]PASS:[/green] Throughput {actual:.1f} >= {min_throughput:.1f}"
            )

    if not passed:
        sys.exit(1)
    else:
        console.print("\n[bold green]All checks passed![/bold green]")


def _default_output_path(model_path: Path, hw_info: dict, ext: str) -> str:
    """Generate default output path: benchmarks/<model>_<device>_<date>.<ext>"""
    from datetime import datetime

    os.makedirs("benchmarks", exist_ok=True)
    model_name = model_path.stem
    device_name = hw_info.get("platform_slug", "unknown")
    date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"benchmarks/{model_name}_{device_name}_{date_str}.{ext}"


def _print_comparison(console: Console, all_results: list):
    """Print a side-by-side comparison table."""
    table = Table(title="Model Comparison", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="bold")

    for config, _ in all_results:
        table.add_column(config.model_path.name, justify="right")

    # Latency p50
    table.add_row(
        "Latency p50 (ms)",
        *[f"{r.get('latency_p50_ms', 0):.1f}" for _, r in all_results],
    )
    table.add_row(
        "Latency p95 (ms)",
        *[f"{r.get('latency_p95_ms', 0):.1f}" for _, r in all_results],
    )
    table.add_row(
        "Throughput",
        *[f"{r.get('throughput', 0):.1f}" for _, r in all_results],
    )
    table.add_row(
        "Peak Memory (MB)",
        *[f"{r.get('memory_peak_mb', 0):.0f}" for _, r in all_results],
    )
    table.add_row(
        "Model Size (MB)",
        *[f"{c.model_size_mb:.1f}" for c, _ in all_results],
    )

    console.print()
    console.print(table)


if __name__ == "__main__":
    cli()
