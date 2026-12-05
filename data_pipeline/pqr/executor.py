"""Guarded execution and split-level receipts for PQR artifacts.

The local backend is a controlled verifier for trusted, statically screened
training candidates.  It is intentionally labelled ``guarded-local`` rather
than a hard sandbox: Windows cannot provide network namespaces or a read-only
mount from the Python standard library.  Production operators can require the
Docker backend, which uses a read-only container and ``--network none``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .oracles import GeneratedCase, validate_output

try:
    import psutil
except ImportError:  # pragma: no cover - production dependency probe handles it
    psutil = None


EXECUTOR_VERSION = "pqr-executor/2"
DEFAULT_DOCKER_IMAGE = "python:3.12.3-slim@sha256:unconfigured"


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()


def _network_guard() -> str:
    return r'''
import socket as __pqr_socket
def __pqr_network_denied(*args, **kwargs):
    raise PermissionError("PQR sandbox: network disabled")
__pqr_socket.socket = __pqr_network_denied
__pqr_socket.create_connection = __pqr_network_denied
__pqr_socket.getaddrinfo = __pqr_network_denied
'''


def _runner_source(code: str, case: GeneratedCase, entity: str | None) -> str:
    prefix = _network_guard()
    if case.io_mode == "STDIN_STDOUT":
        return (
            prefix
            + "\n__pqr_code = " + repr(code)
            + "\n__pqr_ns = {'__name__': '__main__', '__file__': 'candidate.py'}"
            + "\nexec(compile(__pqr_code, 'candidate.py', 'exec'), __pqr_ns, __pqr_ns)\n"
        )
    if not entity:
        raise ValueError("FUNCTION case requires a declared entity")
    payload = json.dumps(case.payload["args"], ensure_ascii=False)
    return (
        prefix
        + "\nimport json as __pqr_json"
        + "\n__pqr_code = " + repr(code)
        + "\n__pqr_ns = {'__name__': '__pqr_candidate__', '__file__': 'candidate.py'}"
        + "\nexec(compile(__pqr_code, 'candidate.py', 'exec'), __pqr_ns, __pqr_ns)"
        + "\n__pqr_entity = " + repr(entity)
        + "\n__pqr_target = __pqr_ns.get(__pqr_entity)"
        + "\nif __pqr_target is None:"
        + "\n    for __pqr_value in list(__pqr_ns.values()):"
        + "\n        if isinstance(__pqr_value, type) and hasattr(__pqr_value, __pqr_entity):"
        + "\n            __pqr_target = getattr(__pqr_value(), __pqr_entity); break"
        + "\nif __pqr_target is None: raise NameError('declared entity not found: ' + __pqr_entity)"
        + "\n__pqr_args = __pqr_json.loads(" + repr(payload) + ")"
        + "\n__pqr_result = __pqr_target(*__pqr_args)"
        + "\nsys_stdout = __import__('sys').stdout"
        + "\nsys_stdout.write(__pqr_json.dumps(__pqr_result, ensure_ascii=False, separators=(',', ':')))\n"
    )


@dataclass(frozen=True)
class ExecutorConfig:
    backend: str = "auto"
    timeout_s: float = 10.0
    memory_limit_mb: int = 512
    output_limit_bytes: int = 1 << 20
    allow_soft_sandbox: bool = False
    docker_image: str = DEFAULT_DOCKER_IMAGE

    def __post_init__(self) -> None:
        if self.backend not in {"auto", "local", "docker"}:
            raise ValueError("backend must be auto, local, or docker")
        if self.timeout_s <= 0 or self.memory_limit_mb <= 0 or self.output_limit_bytes <= 0:
            raise ValueError("execution limits must be positive")


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    input_sha256: str
    verdict: str
    passed: bool
    exit_status: int | None
    runtime_ms: int
    peak_memory_bytes: int | None
    stdout_sha256: str
    stderr_sha256: str
    expected_sha256: str
    stderr_head: str | None
    actual_summary: Any = None

    def to_dict(self, *, expose_actual: bool = False) -> dict[str, Any]:
        row = {
            "case_id": self.case_id,
            "input_sha256": self.input_sha256,
            "verdict": self.verdict,
            "passed": self.passed,
            "exit_status": self.exit_status,
            "runtime_ms": self.runtime_ms,
            "peak_memory_bytes": self.peak_memory_bytes,
            "stdout_sha256": self.stdout_sha256,
            "stderr_sha256": self.stderr_sha256,
            "expected_sha256": self.expected_sha256,
            "stderr_head": self.stderr_head,
        }
        if expose_actual:
            row["actual_summary"] = self.actual_summary
        return row


@dataclass(frozen=True)
class SplitResult:
    split: str
    backend: str
    sandbox_strength: str
    cases: tuple[CaseResult, ...]

    @property
    def passed(self) -> bool:
        return bool(self.cases) and all(case.passed for case in self.cases)

    @property
    def verdict(self) -> str:
        if self.passed:
            return "ACCEPTED"
        return next((case.verdict for case in self.cases if not case.passed), "NOT_MEASURED")

    def to_dict(self, *, expose_actual: bool = False) -> dict[str, Any]:
        runtimes = sorted(case.runtime_ms for case in self.cases)
        peaks = [case.peak_memory_bytes for case in self.cases if case.peak_memory_bytes is not None]
        return {
            "split": self.split,
            "backend": self.backend,
            "sandbox_strength": self.sandbox_strength,
            "verdict": self.verdict,
            "cases_total": len(self.cases),
            "cases_passed": sum(case.passed for case in self.cases),
            "runtime_ms_p50": runtimes[len(runtimes) // 2] if runtimes else None,
            "peak_memory_bytes_max": max(peaks) if peaks else None,
            "cases": [case.to_dict(expose_actual=expose_actual) for case in self.cases],
        }


class PythonExecutor:
    def __init__(self, config: ExecutorConfig):
        self.config = config
        self.backend = self._select_backend()
        if self.backend == "local" and not config.allow_soft_sandbox:
            raise RuntimeError(
                "hard sandbox unavailable; pass allow_soft_sandbox=True only for "
                "trusted, statically screened local candidates"
            )
        if self.backend == "local" and psutil is None:
            raise RuntimeError("guarded-local execution requires psutil for memory/process limits")

    def _select_backend(self) -> str:
        if self.config.backend == "local":
            return "local"
        if self.config.backend == "docker":
            self._require_docker()
            return "docker"
        if self._docker_available():
            if "@sha256:unconfigured" not in self.config.docker_image:
                return "docker"
            if not self.config.allow_soft_sandbox:
                raise RuntimeError(
                    "Docker is available but no immutable image digest was supplied; "
                    "refusing to downgrade without allow_soft_sandbox=True"
                )
        return "local"

    @staticmethod
    def _docker_available() -> bool:
        docker = shutil.which("docker")
        if not docker:
            return False
        probe = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        return probe.returncode == 0

    def _require_docker(self) -> None:
        if not self._docker_available():
            raise RuntimeError("Docker backend requested but daemon is unavailable")
        if "@sha256:unconfigured" in self.config.docker_image:
            raise RuntimeError("Docker backend requires an immutable image digest")

    @property
    def sandbox_strength(self) -> str:
        return "hard-container" if self.backend == "docker" else "guarded-local"

    def run_split(
        self, code: str, cases: list[GeneratedCase], *, entity: str | None = None,
    ) -> SplitResult:
        if not cases:
            raise ValueError("cannot execute an empty case split")
        split = cases[0].split
        if any(case.split != split for case in cases):
            raise ValueError("all cases in a run must belong to one split")
        results = tuple(self.run_case(code, case, entity=entity) for case in cases)
        return SplitResult(split, self.backend, self.sandbox_strength, results)

    def run_case(
        self, code: str, case: GeneratedCase, *, entity: str | None = None,
    ) -> CaseResult:
        source = _runner_source(code, case, entity)
        if self.backend == "docker":
            raw = self._run_docker(source, case)
        else:
            raw = self._run_local(source, case)

        stdout = raw["stdout"]
        stderr = raw["stderr"]
        expected_sha = hashlib.sha256(
            json.dumps(case.expected, ensure_ascii=False, sort_keys=True, default=list).encode("utf-8")
        ).hexdigest()
        verdict = raw["verdict"]
        passed = False
        actual: Any = None
        if verdict == "COMPLETED":
            try:
                passed, actual = validate_output(case, stdout)
            except Exception as exc:  # oracle failure is infrastructure, never WA
                verdict = "SANDBOX_ERROR"
                stderr = f"oracle validation failed: {type(exc).__name__}: {exc}"
            else:
                verdict = "ACCEPTED" if passed else "WRONG_ANSWER"
        return CaseResult(
            case_id=case.case_id,
            input_sha256=case.input_sha256,
            verdict=verdict,
            passed=passed,
            exit_status=raw["exit_status"],
            runtime_ms=raw["runtime_ms"],
            peak_memory_bytes=raw["peak_memory_bytes"],
            stdout_sha256=_sha256_text(stdout),
            stderr_sha256=_sha256_text(stderr),
            expected_sha256=expected_sha,
            stderr_head=stderr[:240] if stderr else None,
            actual_summary=actual,
        )

    def _run_local(self, source: str, case: GeneratedCase) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="pqr-exec-") as temp_name:
            temp = Path(temp_name)
            runner = temp / "runner.py"
            stdout_path = temp / "stdout.txt"
            stderr_path = temp / "stderr.txt"
            runner.write_text(source, encoding="utf-8")
            runner.chmod(0o444)
            env = {
                "PYTHONHASHSEED": "0",
                "PYTHONIOENCODING": "utf-8",
                "PYTHONDONTWRITEBYTECODE": "1",
                "NO_PROXY": "*",
                "no_proxy": "*",
                "HTTP_PROXY": "",
                "HTTPS_PROXY": "",
                "TEMP": str(temp),
                "TMP": str(temp),
            }
            for name in ("SYSTEMROOT", "WINDIR"):
                if os.environ.get(name):
                    env[name] = os.environ[name]
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            preexec_fn = None
            if os.name != "nt":  # pragma: no cover - exercised on Linux CI
                import resource

                def limits() -> None:
                    memory = self.config.memory_limit_mb * 1024 * 1024
                    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
                    resource.setrlimit(resource.RLIMIT_FSIZE, (
                        self.config.output_limit_bytes, self.config.output_limit_bytes,
                    ))
                    cpu = max(1, int(self.config.timeout_s) + 1)
                    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))

                preexec_fn = limits
            stdin_text = case.payload.get("stdin", "")
            started = time.perf_counter()
            with stdout_path.open("wb") as stdout_handle, stderr_path.open("wb") as stderr_handle:
                process = subprocess.Popen(
                    [sys.executable, "-I", str(runner)],
                    cwd=temp,
                    stdin=subprocess.PIPE,
                    stdout=stdout_handle,
                    stderr=stderr_handle,
                    env=env,
                    creationflags=creationflags,
                    preexec_fn=preexec_fn,
                )
                assert process.stdin is not None
                process.stdin.write(stdin_text.encode("utf-8"))
                process.stdin.close()
                peak = 0
                forced: str | None = None
                ps_process = psutil.Process(process.pid)
                while process.poll() is None:
                    elapsed = time.perf_counter() - started
                    try:
                        members = [ps_process, *ps_process.children(recursive=True)]
                        rss = sum(member.memory_info().rss for member in members if member.is_running())
                        peak = max(peak, rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    output_size = sum(
                        path.stat().st_size for path in (stdout_path, stderr_path) if path.exists()
                    )
                    if elapsed > self.config.timeout_s:
                        forced = "TIME_LIMIT_EXCEEDED"
                    elif peak > self.config.memory_limit_mb * 1024 * 1024:
                        forced = "MEMORY_LIMIT_EXCEEDED"
                    elif output_size > self.config.output_limit_bytes:
                        forced = "OUTPUT_LIMIT_EXCEEDED"
                    if forced:
                        self._kill_tree(ps_process)
                        break
                    time.sleep(0.005)
                try:
                    returncode = process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self._kill_tree(ps_process)
                    returncode = process.wait(timeout=2)
            runtime_ms = int((time.perf_counter() - started) * 1000)
            stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
            stderr = stderr_path.read_text(encoding="utf-8", errors="replace")
            if forced:
                verdict = forced
            elif returncode != 0:
                verdict = "RUNTIME_ERROR"
            else:
                verdict = "COMPLETED"
            return {
                "verdict": verdict,
                "exit_status": returncode,
                "runtime_ms": runtime_ms,
                "peak_memory_bytes": peak or None,
                "stdout": stdout,
                "stderr": stderr,
            }

    @staticmethod
    def _kill_tree(process: Any) -> None:
        try:
            for child in process.children(recursive=True):
                child.kill()
            process.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    def _run_docker(self, source: str, case: GeneratedCase) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="pqr-docker-") as temp_name:
            temp = Path(temp_name)
            runner = temp / "runner.py"
            runner.write_text(source, encoding="utf-8")
            command = [
                "docker", "run", "--rm", "--network", "none", "--read-only",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--pids-limit", "64", "--memory", f"{self.config.memory_limit_mb}m",
                "--cpus", "1", "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
                "-i", "-v", f"{temp.resolve()}:/workspace:ro", "-w", "/tmp",
                self.config.docker_image, "python", "-I", "/workspace/runner.py",
            ]
            started = time.perf_counter()
            try:
                result = subprocess.run(
                    command,
                    input=case.payload.get("stdin", ""),
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_s,
                    env={"PATH": os.environ.get("PATH", "")},
                )
            except subprocess.TimeoutExpired as exc:
                return {
                    "verdict": "TIME_LIMIT_EXCEEDED", "exit_status": None,
                    "runtime_ms": int((time.perf_counter() - started) * 1000),
                    "peak_memory_bytes": None, "stdout": exc.stdout or "",
                    "stderr": exc.stderr or "",
                }
            runtime_ms = int((time.perf_counter() - started) * 1000)
            total_output = len(result.stdout.encode()) + len(result.stderr.encode())
            if total_output > self.config.output_limit_bytes:
                verdict = "OUTPUT_LIMIT_EXCEEDED"
            else:
                verdict = "COMPLETED" if result.returncode == 0 else "RUNTIME_ERROR"
            return {
                "verdict": verdict, "exit_status": result.returncode,
                "runtime_ms": runtime_ms, "peak_memory_bytes": None,
                "stdout": result.stdout, "stderr": result.stderr,
            }


def runtime_identity() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "executable_sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
    }
