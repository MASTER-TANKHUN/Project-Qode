#!/usr/bin/env python3
r"""Run llama.cpp's convert_hf_to_gguf.py on an export_hf_qwen3.py directory.

    python scripts/llamacpp_convert.py <hf dir> --outtype f32|f16|q8_0 --outfile x.gguf

llama.cpp picks its pre-tokenizer regex from a hash of the HF tokenizer's
output, and QTok-16k's regex is not in its table, so the stock converter
refuses. This names the closest built-in type instead (env QTOK_PRE, default
"k2-horizon": letters+marks runs, \p{N}{1,3}, same whitespace rules).
shortcut: text tokenized INSIDE llama.cpp can differ from QTok on some
punctuation/underscore runs (measure with llamacpp_tokcheck.py); token-id input
is exact. Upgrade: a "qtok" pre-type in a source build of llama.cpp.
"""

import os
import sys
from pathlib import Path

LLAMA_SRC = Path(os.environ.get("LLAMA_CPP_SRC", "D:/PQode/llamacpp/src"))
# pylib: sentencepiece installed with --target on D: (the converter imports it even for BPE)
sys.path[:0] = [str(LLAMA_SRC), str(LLAMA_SRC / "gguf-py"), str(LLAMA_SRC.parent / "pylib")]

import convert_hf_to_gguf  # noqa: E402
from conversion.base import TextModel  # noqa: E402

PRE = os.environ.get("QTOK_PRE", "k2-horizon")
TextModel.get_vocab_base_pre = lambda self, tokenizer: PRE

if __name__ == "__main__":
    convert_hf_to_gguf.main()
