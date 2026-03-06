"""Hardware detection utilities — auto-detect platform, CPU, GPU, RAM, thermals."""

from __future__ import annotations

import platform
import subprocess
from pathlib import Path

import psutil
from rich.panel import Panel
from rich.table import Table


def detect_hardware() -> dict:
    """Detect and return hardware information.

    Returns:
        dict with keys: platform_type, platform_name, platform_slug,
        cpu_name, cpu_cores, cpu_arch, gpu_name, gpu_memory_mb,
        ram_total_mb, os_name, python_version, cuda_version, runtimes
    """
    info = {
        "platform_type": "unknown",
        "platform_name": "Unknown Device",
        "platform_slug": "unknown",
        "cpu_name": platform.processor() or "Unknown",
        "cpu_cores": psutil.cpu_count(logical=True),
        "cpu_arch": platform.machine(),
        "gpu_name": None,
        "gpu_memory_mb": None,
        "ram_total_mb": round(psutil.virtual_memory().total / (1024 * 1024)),
        "os_name": f"{platform.system()} {platform.release()}",
        "python_version": platform.python_version(),
        "cuda_version": None,
        "runtimes": [],
    }

    # Detect Jetson
    jetson = _detect_jetson()
    if jetson:
        info.update(jetson)
    # Detect Raspberry Pi
    elif _is_raspberry_pi():
        rpi = _detect_raspberry_pi()
        info.update(rpi)
    # Detect Apple Silicon
    elif platform.machine() == "arm64" and platform.system() == "Darwin":
        info["platform_type"] = "apple_silicon"
        info["platform_name"] = f"Apple {_get_apple_chip()}"
        info["platform_slug"] = "apple-silicon"
    # x86 fallback
    elif platform.machine() in ("x86_64", "AMD64"):
        info["platform_type"] = "x86_64"
        info["platform_name"] = _get_x86_cpu_name()
        info["platform_slug"] = "x86_64"

    # Detect CUDA
    cuda_ver = _detect_cuda()
    if cuda_ver:
        info["cuda_version"] = cuda_ver

    # Detect NVIDIA GPU
    gpu = _detect_nvidia_gpu()
    if gpu:
        info["gpu_name"] = gpu.get("name")
        info["gpu_memory_mb"] = gpu.get("memory_mb")

    # Detect available runtimes
    info["runtimes"] = _detect_runtimes()

    return info


def get_thermal_reading() -> float | None:
    """Read current CPU/SoC temperature in Celsius.

    Works on: Jetson, Raspberry Pi, most Linux with thermal zones.
    """
    # Try Linux thermal zones (works on Jetson, RPi, most Linux)
    thermal_paths = [
        "/sys/class/thermal/thermal_zone0/temp",
        "/sys/class/thermal/thermal_zone1/temp",
        "/sys/devices/virtual/thermal/thermal_zone0/temp",
    ]

    for path in thermal_paths:
        try:
            temp = int(Path(path).read_text().strip())
            return temp / 1000.0  # millidegrees to degrees
        except (FileNotFoundError, ValueError, PermissionError):
            continue

    # Try psutil (cross-platform fallback)
    try:
        temps = psutil.sensors_temperatures()
        if temps:
            for name, entries in temps.items():
                if entries:
                    return entries[0].current
    except (AttributeError, RuntimeError):
        pass

    return None


def get_gpu_utilization() -> float:
    """Get GPU utilization percentage. Returns 0 if unavailable."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return float(result.stdout.strip().split("\n")[0])
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass

    # Try Jetson-specific tegrastats (would need parsing, skip for MVP)
    return 0.0


def format_hardware_info(hw: dict) -> Panel:
    """Format hardware info as a Rich Panel for terminal display."""
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_column("Key", style="bold cyan", min_width=12)
    table.add_column("Value")

    table.add_row("Platform", hw.get("platform_name", "Unknown"))
    table.add_row("CPU", f"{hw.get('cpu_name', '?')} ({hw.get('cpu_cores', '?')} cores)")
    table.add_row("Architecture", hw.get("cpu_arch", "?"))

    if hw.get("gpu_name"):
        gpu_str = hw["gpu_name"]
        if hw.get("gpu_memory_mb"):
            gpu_str += f" ({hw['gpu_memory_mb']} MB)"
        table.add_row("GPU", gpu_str)

    table.add_row("RAM", f"{hw.get('ram_total_mb', 0):,} MB")
    table.add_row("OS", hw.get("os_name", "?"))
    table.add_row("Python", hw.get("python_version", "?"))

    if hw.get("cuda_version"):
        table.add_row("CUDA", hw["cuda_version"])

    runtimes = hw.get("runtimes", [])
    if runtimes:
        table.add_row("Runtimes", ", ".join(runtimes))

    temp = get_thermal_reading()
    if temp is not None:
        table.add_row("Temperature", f"{temp:.1f}°C")

    return Panel(table, title="[bold]System Info[/bold]", border_style="blue")


# ── Private helpers ─────────────────────────────────────────────


def _detect_jetson() -> dict | None:
    """Detect NVIDIA Jetson platform from /proc/device-tree/model."""
    model_path = Path("/proc/device-tree/model")
    if not model_path.exists():
        return None

    try:
        model_str = model_path.read_text().strip().rstrip("\x00")
    except (PermissionError, OSError):
        return None

    if "jetson" not in model_str.lower() and "NVIDIA" not in model_str:
        return None

    model_lower = model_str.lower()
    if "orin nano" in model_lower:
        ptype, pname, slug = "jetson_orin_nano", "NVIDIA Jetson Orin Nano", "jetson-orin-nano"
    elif "orin nx" in model_lower:
        ptype, pname, slug = "jetson_orin_nx", "NVIDIA Jetson Orin NX", "jetson-orin-nx"
    elif "agx orin" in model_lower:
        ptype, pname, slug = "jetson_agx_orin", "NVIDIA Jetson AGX Orin", "jetson-agx-orin"
    elif "nano" in model_lower:
        ptype, pname, slug = "jetson_nano", "NVIDIA Jetson Nano", "jetson-nano"
    else:
        ptype, pname, slug = "jetson_unknown", model_str, "jetson-unknown"

    return {
        "platform_type": ptype,
        "platform_name": pname,
        "platform_slug": slug,
    }


def _is_raspberry_pi() -> bool:
    """Check if running on a Raspberry Pi."""
    model_path = Path("/proc/device-tree/model")
    if model_path.exists():
        try:
            return "raspberry" in model_path.read_text().lower()
        except (PermissionError, OSError):
            pass
    return False


def _detect_raspberry_pi() -> dict:
    """Detect Raspberry Pi model variant."""
    try:
        model_str = Path("/proc/device-tree/model").read_text().strip().rstrip("\x00")
    except (FileNotFoundError, PermissionError):
        model_str = "Raspberry Pi"

    if "Pi 5" in model_str:
        return {"platform_type": "raspberry_pi_5", "platform_name": model_str,
                "platform_slug": "rpi5"}
    elif "Pi 4" in model_str:
        return {"platform_type": "raspberry_pi_4", "platform_name": model_str,
                "platform_slug": "rpi4"}
    elif "Pi 3" in model_str:
        return {"platform_type": "raspberry_pi_3", "platform_name": model_str,
                "platform_slug": "rpi3"}
    else:
        return {"platform_type": "raspberry_pi", "platform_name": model_str,
                "platform_slug": "rpi"}


def _detect_cuda() -> str | None:
    """Detect CUDA version."""
    try:
        result = subprocess.run(
            ["nvcc", "--version"], capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            for line in result.stdout.split("\n"):
                if "release" in line:
                    parts = line.split("release")[-1].strip().split(",")
                    return parts[0].strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    # Try nvidia-smi fallback
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return f"(driver {result.stdout.strip()})"
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    return None


def _detect_nvidia_gpu() -> dict | None:
    """Detect NVIDIA GPU name and memory."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            parts = result.stdout.strip().split(",")
            if len(parts) >= 2:
                return {"name": parts[0].strip(), "memory_mb": int(parts[1].strip())}
    except (FileNotFoundError, subprocess.TimeoutExpired, ValueError):
        pass
    return None


def _get_x86_cpu_name() -> str:
    """Get CPU model name on x86."""
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if "model name" in line:
                    return line.split(":")[1].strip()
    except (FileNotFoundError, PermissionError):
        pass
    return platform.processor() or "x86_64 CPU"


def _get_apple_chip() -> str:
    """Get Apple Silicon chip name."""
    try:
        result = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "Silicon"


def _detect_runtimes() -> list[str]:
    """Detect available ML runtimes."""
    runtimes = []

    try:
        import onnxruntime as ort
        providers = ort.get_available_providers()
        gpu_tag = " (CUDA)" if "CUDAExecutionProvider" in providers else ""
        runtimes.append(f"onnxruntime {ort.__version__}{gpu_tag}")
    except ImportError:
        pass

    try:
        import importlib.util
        if importlib.util.find_spec("tflite_runtime") is not None:
            runtimes.append("tflite-runtime")
        else:
            raise ImportError
    except ImportError:
        try:
            import tensorflow as tf
            runtimes.append(f"tensorflow {tf.__version__}")
        except ImportError:
            pass

    try:
        import llama_cpp
        runtimes.append(f"llama-cpp-python {llama_cpp.__version__}")
    except (ImportError, AttributeError):
        pass

    return runtimes
