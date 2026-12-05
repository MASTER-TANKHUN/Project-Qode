"""Minimal sequential reader for the simple Riegeli chunks used by CodeContests."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterator

import zstandard

BLOCK = 1 << 16
BLOCK_HEADER = 24
USABLE_BLOCK = BLOCK - BLOCK_HEADER


def varint(stream: io.BytesIO) -> int:
    value = shift = 0
    while True:
        byte = stream.read(1)
        if not byte: raise EOFError("truncated varint")
        value |= (byte[0] & 0x7f) << shift
        if not byte[0] & 0x80: return value
        shift += 7
        if shift >= 70: raise ValueError("oversized varint")


class PhysicalReader:
    def __init__(self, path: Path) -> None:
        self.handle = path.open("rb"); self.position = 0

    def close(self) -> None: self.handle.close()

    def read(self, size: int) -> bytes:
        result = bytearray()
        while size:
            offset = self.position % BLOCK
            if offset == 0:
                header = self.handle.read(BLOCK_HEADER)
                if len(header) != BLOCK_HEADER: raise EOFError("truncated block header")
                self.position += BLOCK_HEADER; offset = BLOCK_HEADER
            take = min(size, BLOCK - offset)
            block = self.handle.read(take)
            if len(block) != take: raise EOFError("truncated chunk")
            result.extend(block); self.position += take; size -= take
        return bytes(result)

    def seek_physical(self, position: int) -> None:
        self.handle.seek(position); self.position = position


def add_with_overhead(position: int, size: int) -> int:
    overhead_blocks = (size + (position + USABLE_BLOCK - 1) % BLOCK) // USABLE_BLOCK
    return position + size + overhead_blocks * BLOCK_HEADER


def round_boundary(position: int) -> int:
    remaining = (-position) % BLOCK
    return position + max(0, remaining - (USABLE_BLOCK - 1))


def decompress(block: bytes, expected: int, compression: int) -> bytes:
    stream = io.BytesIO(block); decoded_size = varint(stream) if compression else expected
    payload = stream.read()
    if compression == 0: result = payload
    elif compression == ord("z"): result = zstandard.ZstdDecompressor().decompress(payload, max_output_size=decoded_size)
    else: raise ValueError(f"unsupported Riegeli compression: {compression:#x}")
    if len(result) != decoded_size or len(result) != expected:
        raise ValueError(f"decoded size mismatch: {len(result)} != {decoded_size} != {expected}")
    return result


def records(path: Path) -> Iterator[bytes]:
    reader = PhysicalReader(path)
    try:
        while reader.position < path.stat().st_size:
            chunk_begin = reader.position if reader.position else BLOCK_HEADER
            header = reader.read(40)
            data_size = int.from_bytes(header[8:16], "little")
            chunk_type = header[24]
            num_records = int.from_bytes(header[25:32], "little")
            decoded_size = int.from_bytes(header[32:40], "little")
            data = reader.read(data_size)
            # CodeContests stores one large record per data chunk, so the
            # header+data extent already exceeds the record-position padding
            # minimum. PhysicalReader has also skipped every intervening block
            # header, leaving the cursor exactly at the next chunk.
            if num_records > 40 + data_size:
                raise ValueError("unexpected padded Riegeli chunk")
            if chunk_type in (ord("s"), ord("m"), ord("p")): continue
            if chunk_type != ord("r"): raise ValueError(f"unsupported Riegeli chunk type {chunk_type:#x} at {chunk_begin}")
            stream = io.BytesIO(data); compression = stream.read(1)[0]
            compressed_sizes_size = varint(stream)
            compressed_sizes = stream.read(compressed_sizes_size)
            compressed_values = stream.read()
            # Decode the sizes buffer first to establish its expected length by parsing
            # the prefixed decompressed size rather than guessing from record count.
            size_stream = io.BytesIO(compressed_sizes)
            sizes_decoded_len = varint(size_stream) if compression else len(compressed_sizes)
            sizes_payload = size_stream.read()
            if compression == ord("z"):
                sizes_raw = zstandard.ZstdDecompressor().decompress(sizes_payload, max_output_size=sizes_decoded_len)
            elif compression == 0: sizes_raw = sizes_payload
            else: raise ValueError(f"unsupported Riegeli compression: {compression:#x}")
            size_values = io.BytesIO(sizes_raw)
            sizes = [varint(size_values) for _ in range(num_records)]
            if size_values.read(1): raise ValueError("extra record-size bytes")
            values = decompress(compressed_values, decoded_size, compression)
            cursor = 0
            for size in sizes:
                yield values[cursor:cursor + size]; cursor += size
            if cursor != len(values): raise ValueError("record values size mismatch")
    finally:
        reader.close()
