# Contributing to PQode

Thank you for your interest in contributing to PQode! This repository is dedicated to research, profiling, and systems optimization for small code LLMs (~500M scale).

## Core Principles

1. **Fidelity to Benchmark Protocol**: All performance, memory, and throughput measurements must strictly adhere to [`profiling/BENCHMARK_PROTOCOL.md`](profiling/BENCHMARK_PROTOCOL.md).
2. **Three-State Memory Classification**: Never use arbitrary VRAM thresholds or post-hoc result filtering. Use `profiling/memory_guard.py` (`OK`, `TIGHT`, `SPILL`).
3. **Private Evaluation Integrity**: Never commit or publish held-out evaluation instances, test outputs, or answer keys to public branches. Refer to [`eval/README.md`](eval/README.md).
4. **Canonical Results & Archiving**: Never overwrite or delete historical benchmark runs. Archive contaminated or superseded runs under `results/archive/` and record changes in `results/week0_findings.md`.

## Workflow & Pull Requests

1. Fork the repository and create a feature branch off `main`.
2. Ensure environment and unit tests pass before opening a PR:
   ```bash
   python scripts/check_env.py
   python tests/test_chunked_ce.py
   python tests/test_memory_guard.py
   ```
3. Open a Pull Request detailing the changes, motivation, and reproducible benchmark commands.
