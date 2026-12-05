#!/usr/bin/env python3
r"""SWE-smith-style bug tasks, step 2: one venv per repo + the baseline passing tests. DOCKER ONLY.

Mounts: /code = pqode (ro), /raw = raw/swe_smith_v1 (ro), /work = work/swe_smith_v1 (rw).

install  (the ONLY step with network; pip runs the repos' setup code inside the container):
    docker run --rm --memory 8g --cpus 8 -v "<pqode>:/code:ro" -v "D:/PQode/M2Data/raw/swe_smith_v1:/raw:ro" \
      -v "D:/PQode/M2Data/work/swe_smith_v1:/work" pqode-sandbox python -u /code/scripts/corpus_queue/smith_v1_env.py install
baseline (network none): the same command with --network none and `baseline --workers 6`.

install: untar to /work/src/<key>, `python -m venv --copies /work/venvs/<key>`, then `pip install -e .[extras]`
(the repo's own command from the SWE-rebench table, python 3.12 instead of the table's pins) + its test
packages unpinned + pytest-timeout. If the extras fail, plain `-e .`. Writes /work/env/<key>.json.
baseline: the full test suite twice (pytest -rA, --timeout 60 per test); the tests that PASS in both
runs are the baseline; a repo with < 50 of them is dropped. Writes /work/env/<key>.baseline.json.
Python 3.12 has no compiler here, so a repo whose deps need one simply fails and is dropped.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW, WORK = Path("/raw"), Path("/work")
PYTEST = ["-m", "pytest", "--no-header", "-rA", "--tb=no", "--color=no", "-p", "no:cacheprovider",
          "-W", "ignore::DeprecationWarning", "--timeout", "60", "--continue-on-collection-errors"]
MIN_BASELINE = 50


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def key(repo: str) -> str:
    return repo.replace("/", "__")


def sh(cmd: list[str], cwd: Path, logf: Path, timeout: int, env: dict | None = None) -> int:
    with logf.open("a", encoding="utf-8") as fh:
        fh.write(f"\n$ {' '.join(cmd)}\n")
        fh.flush()
        try:
            # tarballs have no .git, so setuptools-scm cannot find a version: give it one
            env = dict(env or os.environ, SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0")
            return subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout,
                                  env=env).returncode
        except subprocess.TimeoutExpired:
            fh.write("TIMEOUT\n")
            return -9


def install(m: dict) -> dict:
    k = key(m["repo"])
    src, venv, logf = WORK / "src" / k, WORK / "venvs" / k, WORK / "logs" / f"{k}.install.log"
    if src.exists():
        shutil.rmtree(src)
    if venv.exists():
        shutil.rmtree(venv)
    tmp = WORK / "src" / f"_tmp_{k}"         # one per repo: installs run in parallel
    with tarfile.open(RAW / "tarballs" / m["file"]) as tf:
        tf.extractall(tmp, filter="data")
    top = next(tmp.iterdir())
    top.rename(src)
    tmp.rmdir()
    t0 = time.time()
    rc = sh([sys.executable, "-m", "venv", "--copies", str(venv)], WORK, logf, 600)
    pip = [str(venv / "bin/python"), "-m", "pip", "install", "--no-cache-dir", "--disable-pip-version-check"]
    # the pytest the table pinned (old conftests break on pytest 9), else the common 8.3.5
    pin = [l.strip() for l in (m["requirements"] or "").splitlines() if l.lower().startswith("pytest==")]
    pkgs = [pin[0] if pin else "pytest==8.3.5", "pytest-timeout"]
    for p in m["pip_packages"] or []:
        for q in p.split():
            name = re.split(r"[=<>!~ ]", q, maxsplit=1)[0]
            if name and name != "pytest" and name not in pkgs:
                pkgs.append(name)
    target = m["install"].split()[-1] if m["install"] else "."
    rc = rc or sh(pip + ["-e", target], src, logf, 1800)
    how = target
    if rc and target != ".":
        rc, how = sh(pip + ["-e", "."], src, logf, 1800), "."
    if rc:      # the build itself fails on 3.12 (old setup.py/versioneer): deps by name, package via PYTHONPATH
        deps = [l.split("==")[0].strip() for l in (m["requirements"] or "").splitlines() if "==" in l]
        deps = [d for d in deps if d.lower().replace("_", "-") != m["repo"].split("/")[1].lower().replace("_", "-")]
        rc, how = (sh(pip + deps, src, logf, 1800) if deps else 0), "pythonpath"
    if not rc:
        rc = sh(pip + pkgs, src, logf, 1800)
    sh([str(venv / "bin/python"), "-m", "pip", "freeze"], src, logf, 120)
    res = {"repo": m["repo"], "ok": rc == 0, "installed": how, "test_pkgs": pkgs, "sec": round(time.time() - t0)}
    (WORK / "env" / f"{k}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def test_env(k: str) -> dict:
    """Env for a test run; a repo installed as "pythonpath" imports from its own tree (src/ layout too)."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", HOME=str(WORK / "home"))
    info = json.loads((WORK / "env" / f"{k}.json").read_text(encoding="utf-8"))
    if info.get("installed") == "pythonpath":
        src = WORK / "src" / k
        env["PYTHONPATH"] = ":".join(str(p) for p in (src / "src", src) if p.is_dir())
    return env


def run_tests(k: str, tag: str, timeout: int = 1800, targets: list | None = None) -> tuple[dict, float]:
    """Run the full suite (or `targets`); returns ({test id: PASSED/FAILED/ERROR/SKIPPED...}, seconds)."""
    src, venv = WORK / "src" / k, WORK / "venvs" / k
    out = WORK / "logs" / f"{k}.{tag}.log"
    out.unlink(missing_ok=True)
    env = test_env(k)
    t0 = time.time()
    sh([str(venv / "bin/python")] + PYTEST + (targets or []), src, out, timeout, env)
    return parse_ra(out.read_text(encoding="utf-8", errors="replace")), time.time() - t0


def parse_ra(text: str) -> dict:
    """The short test summary of `pytest -rA`: lines 'PASSED tests/x.py::t' etc."""
    res = {}
    for line in text.splitlines():
        mo = re.match(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS) (\S+)", line)
        if mo and "::" in mo.group(2):
            res[mo.group(2)] = mo.group(1)
    return res


def baseline(m: dict) -> dict:
    k = key(m["repo"])
    targets = None
    r1, s1 = run_tests(k, "base1")
    if not any(v == "PASSED" for v in r1.values()):
        # nothing collected (odd file names, a broken conftest elsewhere): the test files SWE-rebench ran
        files = {t.split("::")[0] for t in m["FAIL_TO_PASS"] + m["PASS_TO_PASS"]}
        targets = sorted(f for f in files if (WORK / "src" / k / f).is_file())
        r1, s1 = run_tests(k, "base1", targets=targets)
    r2, s2 = run_tests(k, "base2", targets=targets)
    passing = sorted(t for t, v in r1.items() if v == "PASSED" and r2.get(t) == "PASSED")
    flaky = sorted(t for t in r1 if (r1[t] == "PASSED") != (r2.get(t) == "PASSED"))
    res = {"repo": m["repo"], "ok": len(passing) >= MIN_BASELINE, "n_tests": len(r1), "passing": passing,
           "flaky": flaky, "sec": round(max(s1, s2), 1), "targets": targets}
    (WORK / "env" / f"{k}.baseline.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["install", "baseline"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", help="repo names (owner/name)")
    a = ap.parse_args()
    for d in ("src", "venvs", "logs", "env", "home"):
        (WORK / d).mkdir(parents=True, exist_ok=True)
    manifest = json.loads((RAW / "manifest.json").read_text(encoding="utf-8"))
    todo = [m for r, m in manifest.items() if not a.only or r in a.only]
    if a.mode == "baseline":
        todo = [m for m in todo if (WORK / "env" / f"{key(m['repo'])}.json").exists()
                and json.loads((WORK / "env" / f"{key(m['repo'])}.json").read_text()).get("ok")]
    fn = install if a.mode == "install" else baseline
    log(f"{a.mode}: {len(todo)} repos, {a.workers} workers")
    done = good = 0
    with ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(fn, todo):
            done += 1
            good += res["ok"]
            extra = f"{len(res['passing'])}/{res['n_tests']} pass" if a.mode == "baseline" else res["installed"]
            log(f"{done}/{len(todo)} {res['repo']}: {'OK' if res['ok'] else 'FAIL'} ({extra}, {res['sec']}s)")
    log(f"{a.mode} ok {good}/{len(todo)}")
    log(f"{a.mode.upper()}_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
