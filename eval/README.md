# Private Evaluation Policy & Guidelines

## Overview

To preserve scientific rigor and prevent benchmark contamination / data leakage into training corpora or public codebases, **all hidden evaluation instances, expected execution outputs, ground-truth solution traces, and private test suites are kept strictly off public repositories**.

## Policy Rules

1. **Held-Out Test Sets**: Future and existing hidden FIM (Fill-in-the-Middle), ExecTrace (Execution Trace), and Repair evaluation instances, expected outputs, hidden tests, or answer keys MUST NOT be published or committed to public version control.
2. **Local Directory Isolation**: Uncommitted evaluation sets should be placed in `eval/private/` or specified via external data paths. These paths are ignored by `.gitignore`.
3. **Reproducible Evaluation Code**: Evaluation harnesses, scoring scripts, and benchmark protocol definitions published in this repository remain fully public and open for audit.

For evaluation methodology details, refer to `profiling/BENCHMARK_PROTOCOL.md` and `PQode_0.5B_Master_Plan_v0.5.1.md`.
