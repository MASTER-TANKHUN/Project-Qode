"""Upload large files to a Colab VM in pieces.

`colab upload` sends a whole file as one base64 PUT, and the Colab proxy drops
the connection somewhere below 131 MB (one p138m shard). The Jupyter contents
API has its own chunk protocol -- chunk=1 creates the file, 2..n append, -1
appends the last piece -- which takes the same file in slices.

Run it with the Colab CLI's interpreter, which has `colab_cli` installed:

    /opt/uv-tools/google-colab-cli/bin/python scripts/colab/chunked_upload.py \\
        -s p138mupload /mnt/d/PQode/M2Data/work/M2_SHARDS_p138m_2048 \\
        /content/drive/MyDrive/pqode/M2_SHARDS_p138m_2048

Files whose remote size already matches are skipped, so an interrupted upload
is resumed by running the same command again. Sizes are checked here; the
trainer's preflight re-hashes every shard against its header before training.
"""

from __future__ import annotations

import argparse
import base64
import time
from pathlib import Path

import requests
from colab_cli.common import state
from colab_cli.contents import ContentsClient


def remote_size(client: ContentsClient, path: str) -> int | None:
    try:
        return int(client._request("GET", path, params={"content": "0"}).get("size") or 0)
    except FileNotFoundError:
        return None


def put(client: ContentsClient, path: str, data: bytes, chunk: int) -> None:
    payload = {
        "name": path.rsplit("/", 1)[-1], "path": path, "type": "file",
        "format": "base64", "content": base64.b64encode(data).decode("ascii"), "chunk": chunk,
    }
    client._request("PUT", path, json_data=payload)


def upload(client: ContentsClient, local: Path, path: str, chunk_bytes: int) -> None:
    size = local.stat().st_size
    pieces = max(1, -(-size // chunk_bytes))
    with local.open("rb") as fh:
        for index in range(1, pieces + 1):
            data = fh.read(chunk_bytes)
            put(client, path, data, 1 if index == 1 else (-1 if index == pieces else index))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-s", "--session", required=True)
    ap.add_argument("source", type=Path, help="local directory")
    ap.add_argument("dest", help="remote directory on the VM (may be inside /content/drive)")
    ap.add_argument("--chunk-mb", type=float, default=16.0)
    ap.add_argument("--only", default=None, help="upload just this file name (for a speed test)")
    args = ap.parse_args()

    client = ContentsClient(state.get_session(state.resolve_session(args.session)))
    files = sorted(p for p in args.source.iterdir() if p.is_file())
    if args.only:
        files = [p for p in files if p.name == args.only]
    total = sum(p.stat().st_size for p in files)
    chunk_bytes = int(args.chunk_mb * 1024 * 1024)
    sent = 0
    started = time.time()
    for local in files:
        path = f"{args.dest.rstrip('/')}/{local.name}"
        size = local.stat().st_size
        if remote_size(client, path) == size:
            print(f"skip    {local.name}", flush=True)
            continue
        for attempt in range(1, 4):
            t0 = time.time()
            try:
                upload(client, local, path, chunk_bytes)
            except (requests.RequestException, OSError) as exc:
                print(f"retry   {local.name} ({exc.__class__.__name__}: {str(exc)[:120]})", flush=True)
                time.sleep(5 * attempt)
                continue
            got = remote_size(client, path)
            if got == size:
                break
            print(f"retry   {local.name}: remote {got} bytes, local {size}", flush=True)
        else:
            print(f"FAILED  {local.name}", flush=True)
            return 1
        sent += size
        rate = size / max(time.time() - t0, 1e-6) / 1e6
        elapsed = time.time() - started
        print(f"ok      {local.name}  {size / 1e6:,.0f} MB  {rate:.1f} MB/s  "
              f"[{sent / 1e9:.2f}/{total / 1e9:.2f} GB, {elapsed / 60:.1f} min]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
