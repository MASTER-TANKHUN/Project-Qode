"""Generate the tiny validation corpus.

Every file here is written by this script -- nothing is copied from any external
project, so the repository carries no third-party code and no licensing
ambiguity. The corpus exists to exercise the pipeline end to end, not to train
anything.

Fixtures are chosen so that each filter, the dedup stage, and the split
invariant all have something to bite on:

    repo_alpha    clean Python + tests + docs + config
    repo_beta     clean TypeScript / Go / Rust / C
    repo_gamma    an exact copy of a repo_alpha file (exact-dup fixture)
                  and a lightly-edited copy (near-dup fixture)
    repo_delta    files each filter should reject, one per reason

Run:  python scripts/make_sample_corpus.py [--out data/sample_corpus]
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

# --------------------------------------------------------------------------
# repo_alpha -- clean Python project
# --------------------------------------------------------------------------

ALPHA_TOKENIZE = '''\
"""Small utilities for splitting source text into rough tokens."""

from __future__ import annotations

import re
from dataclasses import dataclass

WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
NUMBER_RE = re.compile(r"\\d+(?:\\.\\d+)?")


@dataclass
class Token:
    kind: str
    value: str
    offset: int


def tokenize(text: str) -> list[Token]:
    """Return a flat token list. Unknown characters become 'symbol' tokens."""
    tokens: list[Token] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        word = WORD_RE.match(text, index)
        if word:
            tokens.append(Token("word", word.group(0), index))
            index = word.end()
            continue
        number = NUMBER_RE.match(text, index)
        if number:
            tokens.append(Token("number", number.group(0), index))
            index = number.end()
            continue
        tokens.append(Token("symbol", char, index))
        index += 1
    return tokens


def count_kinds(tokens: list[Token]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token.kind] = counts.get(token.kind, 0) + 1
    return counts
'''

ALPHA_GRAPH = '''\
"""Directed graph with cycle detection."""

from __future__ import annotations

from collections import defaultdict


class Graph:
    def __init__(self) -> None:
        self._edges: dict[str, set[str]] = defaultdict(set)

    def add_edge(self, source: str, target: str) -> None:
        self._edges[source].add(target)
        self._edges.setdefault(target, set())

    @property
    def nodes(self) -> list[str]:
        return sorted(self._edges)

    def neighbours(self, node: str) -> list[str]:
        return sorted(self._edges.get(node, ()))

    def topological_order(self) -> list[str]:
        """Kahn's algorithm. Raises ValueError when the graph has a cycle."""
        indegree = {node: 0 for node in self._edges}
        for targets in self._edges.values():
            for target in targets:
                indegree[target] += 1

        queue = sorted(node for node, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for target in self.neighbours(node):
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
            queue.sort()

        if len(order) != len(indegree):
            raise ValueError("graph contains a cycle")
        return order
'''

ALPHA_TEST = '''\
import pytest

from alpha.graph import Graph


def test_topological_order_is_deterministic():
    graph = Graph()
    graph.add_edge("a", "b")
    graph.add_edge("a", "c")
    graph.add_edge("b", "d")
    graph.add_edge("c", "d")
    assert graph.topological_order() == ["a", "b", "c", "d"]


def test_cycle_is_rejected():
    graph = Graph()
    graph.add_edge("x", "y")
    graph.add_edge("y", "x")
    with pytest.raises(ValueError):
        graph.topological_order()


def test_isolated_node_is_kept():
    graph = Graph()
    graph.add_edge("solo", "solo2")
    assert "solo" in graph.nodes
'''

ALPHA_README = """\
# alpha

A very small example package used to validate the PQode data pipeline.

## Contents

- `alpha/tokenize.py` — rough source tokenizer
- `alpha/graph.py` — directed graph with topological ordering

## Usage

```python
from alpha.graph import Graph

g = Graph()
g.add_edge("build", "test")
print(g.topological_order())
```

This package is intentionally trivial. It is not published anywhere.
"""

ALPHA_CONFIG = """\
{
  "name": "alpha",
  "version": "0.1.0",
  "python_requires": ">=3.10",
  "entry_points": {
    "console_scripts": [
      "alpha-tokenize = alpha.tokenize:main"
    ]
  }
}
"""

# --------------------------------------------------------------------------
# repo_beta -- multi-language
# --------------------------------------------------------------------------

BETA_TS = """\
export interface CacheEntry<T> {
  value: T;
  expiresAt: number;
}

export class TtlCache<T> {
  private readonly entries = new Map<string, CacheEntry<T>>();

  constructor(private readonly ttlMs: number) {}

  get(key: string): T | undefined {
    const entry = this.entries.get(key);
    if (entry === undefined) {
      return undefined;
    }
    if (entry.expiresAt <= Date.now()) {
      this.entries.delete(key);
      return undefined;
    }
    return entry.value;
  }

  set(key: string, value: T): void {
    this.entries.set(key, { value, expiresAt: Date.now() + this.ttlMs });
  }

  get size(): number {
    return this.entries.size;
  }
}
"""

BETA_GO = """\
package ratelimit

import (
	"sync"
	"time"
)

// Bucket is a simple token-bucket rate limiter.
type Bucket struct {
	mu         sync.Mutex
	tokens     float64
	capacity   float64
	refillRate float64
	lastRefill time.Time
}

func NewBucket(capacity, refillRate float64) *Bucket {
	return &Bucket{
		tokens:     capacity,
		capacity:   capacity,
		refillRate: refillRate,
		lastRefill: time.Now(),
	}
}

func (b *Bucket) Allow() bool {
	b.mu.Lock()
	defer b.mu.Unlock()

	now := time.Now()
	elapsed := now.Sub(b.lastRefill).Seconds()
	b.lastRefill = now
	b.tokens += elapsed * b.refillRate
	if b.tokens > b.capacity {
		b.tokens = b.capacity
	}

	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}
"""

BETA_RUST = """\
use std::collections::HashMap;

/// Counts occurrences of each item in an iterator.
pub fn frequency<I, T>(items: I) -> HashMap<T, usize>
where
    I: IntoIterator<Item = T>,
    T: std::hash::Hash + Eq,
{
    let mut counts = HashMap::new();
    for item in items {
        *counts.entry(item).or_insert(0) += 1;
    }
    counts
}

/// Returns the most common item, or None when the input is empty.
pub fn mode<I, T>(items: I) -> Option<T>
where
    I: IntoIterator<Item = T>,
    T: std::hash::Hash + Eq + Clone,
{
    let counts = frequency(items);
    counts
        .into_iter()
        .max_by_key(|(_, count)| *count)
        .map(|(item, _)| item)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mode_of_empty_is_none() {
        let empty: Vec<u8> = Vec::new();
        assert_eq!(mode(empty), None);
    }
}
"""

BETA_C = """\
#include <stdlib.h>
#include <string.h>

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} strbuf;

strbuf *strbuf_new(size_t cap) {
    strbuf *buf = malloc(sizeof(strbuf));
    if (buf == NULL) {
        return NULL;
    }
    buf->data = malloc(cap);
    if (buf->data == NULL) {
        free(buf);
        return NULL;
    }
    buf->len = 0;
    buf->cap = cap;
    return buf;
}

int strbuf_append(strbuf *buf, const char *text) {
    size_t n = strlen(text);
    if (buf->len + n + 1 > buf->cap) {
        size_t next = (buf->len + n + 1) * 2;
        char *grown = realloc(buf->data, next);
        if (grown == NULL) {
            return -1;
        }
        buf->data = grown;
        buf->cap = next;
    }
    memcpy(buf->data + buf->len, text, n);
    buf->len += n;
    buf->data[buf->len] = '\\0';
    return 0;
}

void strbuf_free(strbuf *buf) {
    if (buf != NULL) {
        free(buf->data);
        free(buf);
    }
}
"""

BETA_YAML = """\
service: beta
runtime: go1.22

build:
  command: go build ./...
  timeout_seconds: 300

test:
  command: go test ./...
  coverage_threshold: 0.75

deploy:
  replicas: 3
  resources:
    cpu: "500m"
    memory: "512Mi"
"""

# --------------------------------------------------------------------------
# repo_gamma -- duplication fixtures
# --------------------------------------------------------------------------

# Realistic near-duplicate: a vendored copy carrying a provenance header and a
# trivial formatting difference. This is what near-dup detection is actually
# for, and it is what the tests assert gets clustered.
# Structural variant: renamed class, reworded docstring, one extra method.
# Roughly 2/3 similar, so at the default 0.80 Jaccard threshold it is correctly
# NOT clustered. Kept in the corpus to document where the threshold sits --
# a fixture for the boundary, not for the happy path.
GAMMA_VARIANT = '''\
"""Directed graph helper with cycle checking."""

from __future__ import annotations

from collections import defaultdict


class DiGraph:
    def __init__(self) -> None:
        self._edges: dict[str, set[str]] = defaultdict(set)

    def add_edge(self, source: str, target: str) -> None:
        self._edges[source].add(target)
        self._edges.setdefault(target, set())

    @property
    def nodes(self) -> list[str]:
        return sorted(self._edges)

    def neighbours(self, node: str) -> list[str]:
        return sorted(self._edges.get(node, ()))

    def has_node(self, node: str) -> bool:
        return node in self._edges

    def topological_order(self) -> list[str]:
        """Kahn's algorithm. Raises ValueError when the graph has a cycle."""
        indegree = {node: 0 for node in self._edges}
        for targets in self._edges.values():
            for target in targets:
                indegree[target] += 1

        queue = sorted(node for node, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while queue:
            node = queue.pop(0)
            order.append(node)
            for target in self.neighbours(node):
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
            queue.sort()

        if len(order) != len(indegree):
            raise ValueError("graph contains a cycle")
        return order
'''

# --------------------------------------------------------------------------
# repo_delta -- one file per rejection reason
# --------------------------------------------------------------------------

DELTA_MINIFIED = (
    "!function(e,t){\"object\"==typeof exports&&\"undefined\"!=typeof module?t(exports):"
    "\"function\"==typeof define&&define.amd?define([\"exports\"],t):t((e=e||self).lib={})}"
    "(this,function(e){\"use strict\";function t(e,t){return e<t?-1:e>t?1:0}function n(e){"
    "return e.slice().sort(t)}function r(e,t){var n=e.length,r=t.length,i=0,o=0,a=[];"
    "while(i<n&&o<r)a.push(e[i]<=t[o]?e[i++]:t[o++]);while(i<n)a.push(e[i++]);"
    "while(o<r)a.push(t[o++]);return a}e.sort=n,e.merge=r,"
    "Object.defineProperty(e,\"__esModule\",{value:!0})});\n"
)

DELTA_LOCKFILE = """\
{
  "name": "delta",
  "lockfileVersion": 3,
  "requires": true,
  "packages": {
    "node_modules/left-pad": {
      "version": "1.3.0",
      "resolved": "https://registry.example.invalid/left-pad/-/left-pad-1.3.0.tgz",
      "integrity": "sha512-AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="
    },
    "node_modules/right-pad": {
      "version": "1.0.1",
      "resolved": "https://registry.example.invalid/right-pad/-/right-pad-1.0.1.tgz",
      "integrity": "sha512-BBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBBB=="
    }
  }
}
"""

DELTA_GENERATED = '''\
// Code generated by protoc-gen-go. DO NOT EDIT.
// versions:
//     protoc-gen-go v1.31.0

package pb

type Empty struct {
	state int32
	size  int32
}

func (m *Empty) Reset()      { *m = Empty{} }
func (m *Empty) GetState() int32 { return m.state }
'''

# Fixture for the secret scanner. The key is assembled from fragments at
# generation time so that no contiguous AWS-key-shaped literal exists anywhere in
# the committed source tree. A fabricated key is not a credential, but a string
# with that shape in a public repository trips GitHub's secret scanning and
# generates a pointless alert -- and a fixture whose only job is to be detected
# should not also be a false alarm for everyone else.
#
# It cannot contain "EXAMPLE"/"TEST"/etc. either: the filter's placeholder guard
# would classify it as a non-secret and the fixture would stop testing anything.
_FAKE_AWS_KEY = "AKIA" + "QZ3H7XK2" + "NPWD4LMV"

DELTA_SECRET = f'''\
import os

REGION = "us-east-1"

# The scanner must catch this shape regardless of the surrounding code.
AWS_ACCESS_KEY_ID = "{_FAKE_AWS_KEY}"


def client():
    import boto3

    return boto3.client("s3", region_name=REGION)
'''

DELTA_BOILERPLATE = "".join(
    "export const VALUE = 0;\n" for _ in range(200)
)

DELTA_BLOB = (
    "const ASSET_DATA = [\n"
    + "".join(
        f'  "{("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVphYmNkZWZnaGlqa2xtbm9wcXJzdHV2d3h5ejAxMjM0NTY3ODkr" * 2)}",\n'
        for _ in range(12)
    )
    + "];\n"
)

DELTA_TINY = "x = 1\n"


FILES: dict[str, str] = {
    # ---- repo_alpha ----
    "repo_alpha/alpha/tokenize.py": ALPHA_TOKENIZE,
    "repo_alpha/alpha/graph.py": ALPHA_GRAPH,
    "repo_alpha/tests/test_graph.py": ALPHA_TEST,
    "repo_alpha/README.md": ALPHA_README,
    "repo_alpha/package.json": ALPHA_CONFIG,
    # ---- repo_beta ----
    "repo_beta/src/cache.ts": BETA_TS,
    "repo_beta/ratelimit/bucket.go": BETA_GO,
    "repo_beta/src/stats.rs": BETA_RUST,
    "repo_beta/src/strbuf.c": BETA_C,
    "repo_beta/deploy.yaml": BETA_YAML,
    # ---- repo_gamma: duplication fixtures ----
    # exact duplicate of repo_alpha/alpha/graph.py
    "repo_gamma/vendored/graph.py": ALPHA_GRAPH,
    # realistic near-duplicate: provenance header + trivial edit, ~95% similar
    "repo_gamma/vendored/graph_pinned.py": (
        "# Vendored from repo_alpha v0.1.0 -- do not edit here.\n"
        "# Re-vendor from upstream instead.\n\n"
        + ALPHA_GRAPH.replace("Kahn's algorithm.", "Kahn's algorithm (upstream).")
    ),
    # structural variant: renamed class + extra method, ~2/3 similar, so at the
    # default 0.80 threshold it is correctly NOT clustered
    "repo_gamma/lib/digraph.py": GAMMA_VARIANT,
    "repo_gamma/README.md": "# gamma\n\nHolds copies used to test deduplication.\n",
    # ---- repo_delta: rejection fixtures ----
    "repo_delta/static/lib.min.js": DELTA_MINIFIED,
    "repo_delta/package-lock.json": DELTA_LOCKFILE,
    "repo_delta/pb/empty.pb.go": DELTA_GENERATED,
    "repo_delta/config/aws.py": DELTA_SECRET,
    "repo_delta/src/constants.ts": DELTA_BOILERPLATE,
    "repo_delta/src/assets.js": DELTA_BLOB,
    "repo_delta/tiny.py": DELTA_TINY,
    "repo_delta/node_modules/left-pad/index.js": "module.exports = function () {};\n",
}


def build(out_dir: Path, clean: bool = True) -> int:
    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    for relative, content in FILES.items():
        path = out_dir / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="\n" so the corpus is byte-identical on Windows and POSIX,
        # which the determinism tests depend on.
        path.write_text(content, encoding="utf-8", newline="\n")
    return len(FILES)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/sample_corpus")
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()

    out = Path(args.out)
    count = build(out, clean=not args.no_clean)
    repos = sorted({p.split("/")[0] for p in FILES})
    print(f"wrote {count} files across {len(repos)} repositories -> {out}")
    for repo in repos:
        n = sum(1 for p in FILES if p.startswith(repo + "/"))
        print(f"  {repo:<12} {n} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
