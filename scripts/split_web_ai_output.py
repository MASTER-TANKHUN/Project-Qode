"""Split web-AI answers ("### FILE: <name>.py" + one ```python block each) into files, then check them.

Usage: python scripts/split_web_ai_output.py <answer.txt> [more.txt ...]
Files go to D:/PQode/M2Data/raw/web_ai_code_v1/python/. An existing file with different content is not
overwritten (written as <name>.v2.py instead), so re-pasting a batch never loses a checked file.
Then runs work/check_handcode_v2.py on the files written in this call and prints its summary.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

OUT = Path("D:/PQode/M2Data/raw/web_ai_code_v1/python")
CHECKER = Path("D:/PQode/M2Data/work/check_handcode_v2.py")
BLOCK = re.compile(r"^### FILE:\s*(\S+\.py)\s*\n+```python\n(.*?)\n```", re.M | re.S)


def split(path: Path) -> list[Path]:
    text = path.read_text(encoding="utf-8")
    written = []
    for name, code in BLOCK.findall(text):
        target = OUT / name
        code = code.rstrip() + "\n"
        if target.exists() and target.read_text(encoding="utf-8") != code:
            target = target.with_suffix(".v2.py")
        if not target.exists():
            target.write_text(code, encoding="utf-8")
        written.append(target)
    n_headers = len(re.findall(r"^### FILE:", text, re.M))
    print(f"{path.name}: {len(written)} files ({n_headers} headers)", flush=True)
    if len(written) != n_headers:
        print("  WARNING: some FILE headers had no closed ```python block (answer cut off?)", flush=True)
    return written


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = [f for arg in sys.argv[1:] for f in split(Path(arg))]
    if files:
        subprocess.run([sys.executable, str(CHECKER), "python", *map(str, files)])


if __name__ == "__main__":
    main()
