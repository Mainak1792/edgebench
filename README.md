<p align="center">
  <img src="assets/logo.png" alt="edge-bench" width="120"/>
</p>

<h1 align="center">edge-bench</h1>

<p align="center">
  <strong>One-command benchmarking for ML models on edge hardware.</strong><br>
  Know exactly how your model performs before you ship it.
</p>

<p align="center">
  <a href="https://pypi.org/project/edge-bench/"><img src="https://img.shields.io/pypi/v/edge-bench?color=blue" alt="PyPI"/></a>
  <a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"/></a>
  <a href="https://github.com/mainakch/edge-bench/stargazers"><img src="https://img.shields.io/github/stars/mainakch/edge-bench?style=social" alt="Stars"/></a>
  <img src="https://img.shields.io/badge/python-3.9%2B-blue" alt="Python"/>
</p>

<p align="center">
  <img src="assets/demo.gif" alt="edge-bench demo" width="700"/>
</p>

---

## Why edge-bench?

You've trained your model. You've exported it to ONNX/TFLite/GGUF. Now what?

- **"Will it fit in 512MB RAM?"** — You don't know until you measure.
- **"What's the actual latency on a Jetson Orin Nano?"** — Spec sheets lie. Benchmarks don't.
- **"INT8 vs FP16 — which should I ship?"** — Let the numbers decide.

`edge-bench` answers all of this with **one command**.

```bash
edge-bench run model.onnx
```

```
╭──────────────────── edge-bench v0.1.0 ────────────────────╮
│ Model    : yolov8n.onnx (6.3 MB)                          │
│ Device   : NVIDIA Jetson Orin Nano (8GB)                   │
│ Runtime  : ONNX Runtime 1.17.0 (CUDA EP)                  │
├────────────────────────────────────────────────────────────┤
│ Latency (ms)   │  p50: 12.3  │  p95: 14.1  │  p99: 15.8  │
│ Throughput     │  78.4 FPS                                 │
│ Memory         │  Peak: 287 MB  │  Avg: 243 MB             │
│ CPU Load       │  34.2%                                    │
│ Temperature    │  Start: 42°C  │  Peak: 61°C               │
│ Power (est.)   │  ~4.8 W                                   │
╰────────────────────────────────────────────────────────────╯
Report saved → benchmarks/yolov8n_jetson-orin-nano_20260306.json
```

## Features

- **Auto-detects hardware** — Jetson (Orin/Nano/AGX), Raspberry Pi (3/4/5), x86 CPU/GPU, Apple Silicon
- **Multi-runtime support** — ONNX Runtime, TFLite, llama.cpp (GGUF), TensorRT
- **Real system metrics** — Latency percentiles, memory, CPU/GPU utilization, thermals, power draw
- **Clean reports** — JSON, HTML, and terminal output. Diffable across runs
- **Compare models** — Side-by-side comparison of multiple models or quantization levels
- **Community benchmarks** — Submit and browse results from the community hardware fleet

## Quickstart

### Install

```bash
pip install edge-bench
```

For GPU/accelerator support:

```bash
pip install edge-bench[cuda]     # NVIDIA GPU (Jetson or desktop)
pip install edge-bench[tflite]   # TFLite (RPi, Coral TPU)
pip install edge-bench[all]      # Everything
```

### Run your first benchmark

```bash
# ONNX model
edge-bench run model.onnx

# TFLite model
edge-bench run model.tflite

# GGUF model (LLMs)
edge-bench run tinyllama.Q4_K_M.gguf --mode llm --prompt "Hello world"

# With custom input shape
edge-bench run model.onnx --input-shape 1,3,640,640

# Specify number of warmup + benchmark iterations
edge-bench run model.onnx --warmup 10 --iterations 100
```

### Compare models

```bash
# Compare two quantization levels
edge-bench compare model_fp16.onnx model_int8.onnx

# Compare against community results
edge-bench compare model.onnx --with-community
```

### Detect your hardware

```bash
edge-bench info
```

```
╭──────────── System Info ─────────────╮
│ Platform  : NVIDIA Jetson Orin Nano  │
│ CPU       : ARM Cortex-A78AE (6C)   │
│ GPU       : Ampere (1024 CUDA cores) │
│ RAM       : 8 GB LPDDR5             │
│ Storage   : 64 GB eMMC              │
│ OS        : Ubuntu 22.04 (JetPack 6)│
│ Python    : 3.10.12                  │
│ CUDA      : 12.2                     │
│ Runtimes  : onnxruntime-gpu 1.17.0  │
╰──────────────────────────────────────╯
```

### Export reports

```bash
# HTML report with charts
edge-bench run model.onnx --report html --output report.html

# JSON for CI/CD pipelines
edge-bench run model.onnx --report json --output results.json

# Markdown table for GitHub READMEs
edge-bench run model.onnx --report markdown
```

## Supported Platforms

| Platform | Status | Auto-detect | GPU Accel | Thermal Mon. |
|----------|--------|-------------|-----------|--------------|
| NVIDIA Jetson Orin Nano | ✅ | ✅ | ✅ CUDA | ✅ |
| NVIDIA Jetson Orin NX | ✅ | ✅ | ✅ CUDA | ✅ |
| NVIDIA Jetson AGX Orin | ✅ | ✅ | ✅ CUDA | ✅ |
| Raspberry Pi 5 | ✅ | ✅ | ❌ | ✅ |
| Raspberry Pi 4 | ✅ | ✅ | ❌ | ✅ |
| x86_64 (Intel/AMD) | ✅ | ✅ | ✅ CUDA | ⚠️ partial |
| Apple Silicon (M1–M4) | 🔜 | ✅ | ✅ Metal | ✅ |

## Supported Model Formats

| Format | Runtime | Typical Use |
|--------|---------|-------------|
| `.onnx` | ONNX Runtime | Vision, NLP, general ML |
| `.tflite` | TFLite | Microcontrollers, mobile, RPi |
| `.gguf` | llama.cpp | LLMs on edge |
| `.engine` | TensorRT | Jetson optimized inference |

## Use in CI/CD

```yaml
# .github/workflows/benchmark.yml
- name: Benchmark model
  run: |
    pip install edge-bench
    edge-bench run model.onnx --report json --output bench.json
    edge-bench check bench.json --max-latency-p95 20 --max-memory 512
```

`edge-bench check` returns exit code 1 if thresholds are exceeded — perfect for gating deployments.

## Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

**Easiest way to contribute:** Run `edge-bench run` on your hardware and submit the results:

```bash
edge-bench run model.onnx --submit-community
```

## Citation

If you use edge-bench in your research, please cite:

```bibtex
@software{edgebench2026,
  author = {Chakraborty, Mainak},
  title = {edge-bench: One-command benchmarking for ML models on edge hardware},
  year = {2026},
  url = {https://github.com/mainakch/edge-bench}
}
```

## License

MIT — use it however you want.

---

<p align="center">
  Built by <a href="https://www.mainakchakraborty.com">Mainak Chakraborty</a> · PhD @ IIT Delhi · <a href="https://scholar.google.com/citations?user=FzzgK7wAAAAJ">Google Scholar</a>
</p>
