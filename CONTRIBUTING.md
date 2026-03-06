# Contributing to edge-bench

Thanks for your interest in contributing! Here's how you can help.

## Easiest Contribution: Submit Benchmark Results

Run edge-bench on your hardware and share the results:

```bash
edge-bench run your_model.onnx --report json --output results.json
```

Then open a PR adding your JSON to the `benchmarks/community/` directory with the naming convention:

```
benchmarks/community/<model>_<device>_<username>.json
```

This helps everyone understand real-world performance across different hardware.

## Bug Reports

Open an issue with:
- Your hardware (`edge-bench info` output)
- Model format and size
- Full error traceback
- Steps to reproduce

## Code Contributions

1. Fork the repo
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Install dev dependencies: `pip install -e ".[dev]"`
4. Make your changes
5. Run tests: `pytest`
6. Run linting: `ruff check .`
7. Submit a PR

### Adding a New Backend

1. Create `edge_bench/backends/your_backend.py`
2. Subclass `BaseBackend` and implement `load()`, `run()`, `get_default_input_shape()`
3. Register it in `edge_bench/backends/__init__.py`
4. Add tests in `tests/`

### Adding Hardware Detection

Edit `edge_bench/utils/hardware.py` and add your platform detection logic. Include thermal reading paths if available.

## Code Style

- We use `ruff` for linting
- Type hints are encouraged
- Keep functions focused and well-documented

## Questions?

Open a Discussion on GitHub or reach out to [@mainakch](https://github.com/mainakch).
