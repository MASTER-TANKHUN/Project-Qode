"""Re-derive the Gate-D code corpus under the preregistered rules.

The v1 admission run (`build_gate_d_admission_v1.py`) produced a usable universe
but selected from it with an ad-hoc rule: a language round-robin over
`(repository, path, content_sha256)` ascending.  The preregistered sampler is
`HASH_BERNOULLI_WATERFILL_V1` (corpus protocol §10.6.5/§10.6.6).  Ratifying the
round-robin after the fact would be a post-hoc protocol change, so the selection
is redone here under the frozen rule instead.

Three defects are closed before re-selection, in this order, because each one
feeds the next:

  1. CODE_LANGUAGE_CANONICALIZATION_V1.  v1 computed
     `SUFFIX_LANGUAGE.get(suffix, language_primary)` -- so any extension missing
     from the table silently inherited the REPOSITORY's declared language.  That
     labelled 484 `.s` assembly files as Go, 53 `.scala` and 40 `.kt` as Java,
     716 `.ts` as JavaScript (18.2 MB, about half the JavaScript byte supply),
     and mapped `.h` to C unconditionally, putting 9,153 C++ headers in C.
     Language is the sampler's cell coordinate, so this must be right BEFORE
     sampling, not after.

  2. An explicit frozen universe manifest.  v1 wrote a manifest of 120,694 rows
     (post-EXACT-dedup) while reporting a universe of 111,800 (post-NEAR-dedup).
     The universe therefore existed only as a side effect of re-running a script.
     Here the frozen universe is an artifact with a SHA-256, and the sampler
     consumes that artifact.

  3. Protected-eval contamination.  v1's `PASS_SCOPE_EXCLUSION` only established
     that no row from the protected/copyleft PARTITION entered the manifest.  It
     did not run the replacement corpus through the protected-eval registry at
     all.  CodeNet was retired by exactly that check; its replacement inherits
     the obligation rather than being clean by default.

MEASUREMENT AND SELECTION ONLY.  Reads immutable source manifests and the
materialized trees, writes new manifests under GATE_D_CODE_CORPUS_V2.  It does
not rewrite v1 artifacts, does not touch the protected registry, and creates no
training mixture and no binary shards.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_pipeline.contamination import ProtectedEvalRegistry  # noqa: E402
from data_pipeline.normalization import normalize_code  # noqa: E402

V1_ADMITTED = Path(r"D:\PQode\M2Data\manifests\GATE_D_ADMISSION_V1\gate_d_admitted_manifest_v1.jsonl")
EXTRA_MATERIALIZED = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\materialized")
EXISTING_MATERIALIZED = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\materialized")
REGISTRY = Path(r"C:\Users\OS\3D Objects\Project Qode\pqode\configs\protected_eval_registry.yaml")

OUT = Path(r"D:\PQode\M2Data\manifests\GATE_D_CODE_CORPUS_V2")
UNIVERSE_MANIFEST = OUT / "gate_d_code_universe_v1.jsonl"
UNIVERSE_SUMMARY = OUT / "gate_d_code_universe_v1.summary.json"
SELECTED_MANIFEST = OUT / "gate_d_code_selected_v1.jsonl"
SELECTED_SUMMARY = OUT / "gate_d_code_selected_v1.summary.json"
QUARANTINE = OUT / "gate_d_code_protected_quarantine_v1.jsonl"

SAMPLER = "HASH_BERNOULLI_WATERFILL_V1"
PROTOCOL = "GATE_D_ADMISSION_SIZE_POLICY_V1"
CANON_VERSION = "CODE_LANGUAGE_CANONICALIZATION_V1"
TARGET_BYTES = 700_000_000
TWO256 = 1 << 256
REPO_CAP_SHARE = 0.10
NEAR_DEDUP_RAW_FLOOR = 512
NEAR_DEDUP_NORM_FLOOR = 256

# GATE_D_TARGET_CODE_LANGUAGES_V1, canonical order = the tie-break order for
# largest-remainder apportionment.
TARGET_LANGUAGES = ("C", "C#", "C++", "Go", "Java", "JavaScript", "Python", "Rust")

# CODE_LANGUAGE_CANONICALIZATION_V1.
#
# An extension appears here only if it determines the language on its own.  The
# table is the authority; the repository's declared language is NEVER a fallback,
# because a fallback is what silently produced Go-labelled assembly in v1.
UNAMBIGUOUS_EXTENSION = {
    ".c": "C",
    ".cpp": "C++", ".cc": "C++", ".cxx": "C++", ".c++": "C++",
    ".hpp": "C++", ".hh": "C++", ".hxx": "C++", ".ipp": "C++",
    ".inl": "C++", ".tcc": "C++",
    ".cs": "C#",
    ".go": "Go",
    ".java": "Java",
    ".js": "JavaScript", ".jsx": "JavaScript", ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".py": "Python", ".pyi": "Python",
    ".rs": "Rust",
}
# `.h` is C, C++ or Objective-C and the extension cannot tell them apart.  It is
# resolved ONLY from the repository's declared primary language, and only when
# that declaration is itself one of the two candidate languages.  A `.h` in a C#
# or Python repository (dotnet/runtime, ray-project/ray) is left unresolved and
# dropped rather than guessed.
AMBIGUOUS_EXTENSION = {".h": ("C", "C++")}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def source_path(row: dict[str, Any]) -> Path:
    if row["corpus_origin"] == "EXTRACODECORPUS_WAVE_ACQUIRED":
        return EXTRA_MATERIALIZED / row["repository"].replace("/", "__") / row["path"]
    # The existing-candidate tree is keyed by its own on-disk slug ("bokeh_bokeh"),
    # NOT by the "owner/name" repository id derived from provenance.
    slug = row.get("repo", row["repository"]).removesuffix(".git")
    return EXISTING_MATERIALIZED / slug / row["path"]


def canonicalize(row: dict[str, Any]) -> tuple[str | None, str]:
    """Return (canonical_language, disposition).  None means excluded."""
    path = row["path"].lower()
    dot = path.rfind(".")
    ext = path[dot:] if dot >= 0 else ""
    if ext in UNAMBIGUOUS_EXTENSION:
        return UNAMBIGUOUS_EXTENSION[ext], "RESOLVED_UNAMBIGUOUS_EXTENSION"
    if ext in AMBIGUOUS_EXTENSION:
        declared = row.get("language_raw") or row.get("language_primary")
        if declared in AMBIGUOUS_EXTENSION[ext]:
            return declared, "RESOLVED_AMBIGUOUS_BY_REPOSITORY_DECLARATION"
        return None, "UNRESOLVED_AMBIGUOUS_EXTENSION"
    return None, "UNMAPPED_EXTENSION"


def normalize_for_diagnostic(data: bytes) -> bytes | None:
    if len(data) < NEAR_DEDUP_RAW_FLOOR:
        return None
    text = data.decode("utf-8", errors="replace").lstrip("\ufeff")
    result = re.sub(r"\s+", " ", text).strip().encode("utf-8")
    return result if len(result) >= NEAR_DEDUP_NORM_FLOOR else None


def apportion(total: int, counts: dict[str, int]) -> dict[str, int]:
    """Largest-remainder apportionment; sum(Q_l) == total exactly (§10.6.6)."""
    order = {lang: i for i, lang in enumerate(TARGET_LANGUAGES)}
    n = sum(counts.values())
    base = {l: (total * c) // n for l, c in counts.items()}
    rem = {l: (total * c) % n for l, c in counts.items()}
    surplus = total - sum(base.values())
    for lang in sorted(counts, key=lambda l: (-rem[l], order.get(l, 99)))[:surplus]:
        base[lang] += 1
    assert sum(base.values()) == total, "apportionment invariant violated"
    return base


def waterfill(supplies: list[int], target: int) -> Fraction | None:
    """Exact rational lambda with sum_c min(S_c, lambda) == target (§10.6.6)."""
    ordered = sorted(supplies)
    n, run = len(ordered), 0
    for i, value in enumerate(ordered):
        if run + value * (n - i) >= target:
            return Fraction(target - run, n - i)
        run += value
    return None


def selected(digest: int, supply: int, lam: Fraction) -> bool:
    """Integer inclusion test.  No float touches this decision."""
    if Fraction(supply) <= lam:
        return True
    return digest * supply * lam.denominator < lam.numerator * TWO256


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    print("STAGE 1  CODE_LANGUAGE_CANONICALIZATION_V1")
    rows: list[dict[str, Any]] = []
    canon_counts: Counter[str] = Counter()
    reassigned: Counter[tuple[str, str]] = Counter()
    agree = disagree = 0
    for row in read_jsonl(V1_ADMITTED):
        language, disposition = canonicalize(row)
        canon_counts[disposition] += 1
        if language is None or language not in TARGET_LANGUAGES:
            if language is None:
                continue
            canon_counts["EXCLUDED_LANGUAGE_OUT_OF_SCOPE"] += 1
            continue
        if language != row["language_canonical"]:
            reassigned[(row["language_canonical"], language)] += 1
        declared = row.get("language_raw") or row.get("language_primary")
        if declared == language:
            agree += 1
        else:
            disagree += 1
        row["language_canonical_v1"] = row["language_canonical"]
        row["language_canonical"] = language
        row["language_canonicalization"] = disposition
        rows.append(row)
    for key, value in sorted(canon_counts.items()):
        print(f"  {key:<46}{value:>9,}")
    print(f"  {'kept':<46}{len(rows):>9,}")
    print("  reassigned vs v1 (v1 -> v2):")
    for (was, now), count in reassigned.most_common():
        print(f"    {was:<12} -> {now:<12}{count:>8,}")
    print(f"  repository declaration agrees {agree:,} / disagrees {disagree:,} "
          f"(diagnostic only, never a decision)")

    print("\nSTAGE 2+3  read, verify, normalize, protected-eval scan (single pass)",
          flush=True)
    registry = ProtectedEvalRegistry.from_yaml(REGISTRY)
    # A degenerate normalized value is one that survives normalization with no
    # content left -- a pure `#define` header normalizes to "".  Its hash sits in
    # 7-10 unrelated benchmark families at once, so it identifies nothing.  §10.9
    # already ratified this reasoning for CodeNet: "a value shared by 7 unrelated
    # benchmark families carries no family-specific information".
    #
    # Note the two channels differ.  normalize_code("") gives
    #   normalized_hash   = cae66941d9efbd404e4d88758ea67670   (a 128-bit digest)
    #   sha256(detection) = e3b0c442...b855                    (sha256 of "")
    # so guarding only the sha256 side lets every content-free file through the
    # normalized_hash side, which is exactly what happened on the first run:
    # 753 of 758 quarantined files had an EMPTY detection representation.
    _empty = normalize_code("")
    degenerate = {sha256_bytes(b""), _empty.normalized_hash,
                  sha256_bytes(_empty.detection.encode("utf-8"))}
    degenerate_skipped = 0
    quarantined: list[dict[str, Any]] = []
    family_hits: Counter[str] = Counter()
    clean: list[dict[str, Any]] = []
    below_floor = 0
    # File bytes are never retained: each file is read, hashed, normalized,
    # scanned and released within one iteration.  Holding 1.2 GB of payloads to
    # make two passes was the previous shape and it bought nothing.
    for i, row in enumerate(rows):
        data = source_path(row).read_bytes()
        if sha256_bytes(data) != row["content_sha256"]:
            raise RuntimeError(f"hash mismatch {row['repository']}:{row['path']}")
        normalized = normalize_for_diagnostic(data)
        row["normalized_diagnostic_sha256"] = (
            sha256_bytes(normalized) if normalized is not None else None)
        row["near_dedup_eligible"] = normalized is not None
        if normalized is None:
            below_floor += 1
        matches: set[str] = set()
        exact = sha256_bytes(data)
        if exact in registry.exact_hashes:
            matches.add("unknown:exact")
        for benchmark, (bloom, _tag) in registry.exact_blooms.items():
            if exact in bloom:
                matches.add(f"{benchmark}:exact")
        try:
            result = normalize_code(data.decode("utf-8", errors="replace"))
            if result.detection.strip():
                values = {result.normalized_hash,
                          sha256_bytes(result.detection.encode("utf-8"))}
            else:
                values = set()
                degenerate_skipped += 1
        except Exception:  # noqa: BLE001
            values = set()
        for value in values - degenerate:
            if value in registry.normalized_hashes:
                matches.add("unknown:normalized")
            for benchmark, (bloom, _tag) in registry.normalized_blooms.items():
                if value in bloom:
                    matches.add(f"{benchmark}:normalized")
        if matches:
            for name in matches:
                family_hits[name] += 1
            quarantined.append({
                "repository": row["repository"], "path": row["path"],
                "content_sha256": row["content_sha256"],
                "file_bytes": row["file_bytes"],
                "language_canonical": row["language_canonical"],
                "protected_matches": sorted(matches),
            })
        else:
            clean.append(row)
        if (i + 1) % 5000 == 0:
            print(f"  {i+1:,}/{len(rows):,}  quarantined {len(quarantined):,}  "
                  f"below floor {below_floor:,}", flush=True)
    print(f"  scanned {len(rows):,}   quarantined {len(quarantined):,}   "
          f"clean {len(clean):,}")
    print(f"  below the {NEAR_DEDUP_RAW_FLOOR} B admission floor {below_floor:,}")
    print(f"  normalized channel skipped as degenerate (empty representation) "
          f"{degenerate_skipped:,}")
    for name, count in family_hits.most_common(12):
        print(f"    {name:<44}{count:>8,}")
    with QUARANTINE.open("w", encoding="utf-8") as handle:
        for item in quarantined:
            handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")

    print("\nSTAGE 4  freeze the universe")
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in clean:
        if row["near_dedup_eligible"]:
            buckets[row["normalized_diagnostic_sha256"]].append(row)
    universe = [bucket[0] for bucket in buckets.values()]
    near_removed = sum(len(b) - 1 for b in buckets.values())
    universe.sort(key=lambda r: (r["repository"], r["path"], r["content_sha256"]))
    revision = hashlib.sha256("\0".join(
        f"{repo}@{commit}" for repo, commit in sorted(
            {(r["repository"], r.get("commit_sha") or "") for r in universe})
    ).encode("utf-8")).hexdigest()
    for row in universe:
        row["gate_d_universe"] = "FROZEN_CODE_UNIVERSE_V1"
        row["corpus_source_revision"] = revision
    with UNIVERSE_MANIFEST.open("w", encoding="utf-8") as handle:
        for row in universe:
            handle.write(json.dumps(
                {k: v for k, v in row.items() if not k.startswith("_")},
                ensure_ascii=False, sort_keys=True) + "\n")
    universe_sha = sha256_file(UNIVERSE_MANIFEST)
    universe_bytes = sum(r["file_bytes"] for r in universe)
    print(f"  rows {len(universe):,}   bytes {universe_bytes:,}")
    print(f"  near-duplicates removed {near_removed:,}")
    print(f"  corpus source revision {revision[:16]}...")
    print(f"  manifest sha256 {universe_sha}")

    print(f"\nSTAGE 5  {SAMPLER}, cell = (repository, canonical_language)")
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in universe:
        cells[(row["repository"], row["language_canonical"])].append(row)
    counts = Counter(r["language_canonical"] for r in universe)
    missing = [l for l in TARGET_LANGUAGES if l not in counts]
    if missing:
        print(f"  TARGET_LANGUAGE_UNREPRESENTED: {missing}")
    quotas = apportion(TARGET_BYTES, dict(counts))
    supply = Counter()
    for (_repo, language), members in cells.items():
        supply[language] += sum(r["file_bytes"] for r in members)
    lambdas: dict[str, Fraction] = {}
    for language in sorted(counts):
        if supply[language] < quotas[language]:
            print(f"  LANGUAGE_SUPPLY_INSUFFICIENT {language}: "
                  f"supply {supply[language]:,} < Q {quotas[language]:,}")
            return 1
        sizes = [sum(r["file_bytes"] for r in members)
                 for (_r, l), members in cells.items() if l == language]
        lam = waterfill(sizes, quotas[language])
        if lam is None:
            print(f"  LANGUAGE_SUPPLY_INSUFFICIENT {language}: water-fill infeasible")
            return 1
        lambdas[language] = lam

    chosen: list[dict[str, Any]] = []
    variance: dict[str, float] = defaultdict(float)
    for (repo, language), members in cells.items():
        cell_supply = sum(r["file_bytes"] for r in members)
        lam = lambdas[language]
        budget = min(Fraction(cell_supply), lam)
        if budget == 0:
            continue
        pi = float(budget) / cell_supply if cell_supply else 0.0
        variance[language] += pi * (1 - pi) * sum(r["file_bytes"] ** 2 for r in members)
        for row in members:
            identity = "|".join((SAMPLER, PROTOCOL, revision, repo,
                                 language, row["path"]))
            digest = int.from_bytes(hashlib.sha256(identity.encode("utf-8")).digest(), "big")
            if selected(digest, cell_supply, lam):
                chosen.append(row)

    print("\nSTAGE 6  verify and freeze the selection")
    for row in chosen:
        row["selection_status"] = "SELECTED_GATE_D_CODE_V1"
        row["sampler"] = SAMPLER
    chosen.sort(key=lambda r: (r["repository"], r["path"], r["content_sha256"]))
    with SELECTED_MANIFEST.open("w", encoding="utf-8") as handle:
        for row in chosen:
            handle.write(json.dumps(
                {k: v for k, v in row.items() if not k.startswith("_")},
                ensure_ascii=False, sort_keys=True) + "\n")
    selected_sha = sha256_file(SELECTED_MANIFEST)
    selected_bytes = sum(r["file_bytes"] for r in chosen)

    realized = Counter()
    for row in chosen:
        realized[row["language_canonical"]] += row["file_bytes"]
    max_sub = defaultdict(int)
    for row in universe:
        max_sub[row["language_canonical"]] = max(
            max_sub[row["language_canonical"]], row["file_bytes"])
    print(f"  {'lang':<12}{'n_l':>8}{'Q_l':>13}{'R_l':>13}{'dev':>8}"
          f"{'sigma':>11}{'z':>7}{'maxsub/sig':>11}")
    language_report = {}
    for language in sorted(counts):
        q, r = quotas[language], realized[language]
        sigma = variance[language] ** 0.5
        z = (r - q) / sigma if sigma > 0 else 0.0
        language_report[language] = {
            "n_l": counts[language], "Q_l": q, "R_l": r,
            "deviation_pct": 100 * (r - q) / q,
            "sigma_l": sigma, "z_l": z,
            "lambda_l": str(lambdas[language]),
            "max_file_bytes": max_sub[language],
            "granularity_sigma_ratio_l": max_sub[language] / sigma if sigma else None,
            "granularity_quota_ratio_l": max_sub[language] / q,
            "byte_share_pct": 100 * r / selected_bytes,
        }
        print(f"  {language:<12}{counts[language]:>8,}{q:>13,}{r:>13,}"
              f"{100*(r-q)/q:>7.2f}%{sigma:>11,.0f}{z:>7.2f}"
              f"{max_sub[language]/sigma if sigma else 0:>11.2f}")
    repo_bytes = Counter()
    for row in chosen:
        repo_bytes[row["repository"]] += row["file_bytes"]
    universe_repos = {r["repository"] for r in universe}
    max_repo, max_repo_bytes = repo_bytes.most_common(1)[0]
    print(f"\n  selected {len(chosen):,} files   {selected_bytes:,} B "
          f"({100*(selected_bytes-TARGET_BYTES)/TARGET_BYTES:+.3f}% vs T)")
    print(f"  repositories eligible {len(universe_repos)}   represented "
          f"{len(repo_bytes)}   zero-selected {len(universe_repos)-len(repo_bytes)}")
    print(f"  largest repository share {max_repo} {max_repo_bytes:,} B = "
          f"{100*max_repo_bytes/selected_bytes:.2f}%  (cap {100*REPO_CAP_SHARE:.0f}% "
          f"is NOT enforced by the frozen sampler; this is a measurement)")
    print(f"  manifest sha256 {selected_sha}")

    summary_common = {
        "schema_version": "gate-d-code-corpus-v2",
        "canonicalization_version": CANON_VERSION,
        "protocol_version": PROTOCOL,
        "target_languages": list(TARGET_LANGUAGES),
        "corpus_source_revision": revision,
        "input_manifest": str(V1_ADMITTED),
        "protected_eval_registry": str(REGISTRY),
    }
    UNIVERSE_SUMMARY.write_text(json.dumps({
        **summary_common,
        "artifact": str(UNIVERSE_MANIFEST),
        "manifest_sha256": universe_sha,
        "rows": len(universe), "bytes": universe_bytes,
        "repositories": len(universe_repos),
        "canonicalization_dispositions": dict(sorted(canon_counts.items())),
        "reassigned_from_v1": {f"{a}->{b}": c for (a, b), c in reassigned.items()},
        "repository_declaration_agrees": agree,
        "repository_declaration_disagrees": disagree,
        "removed_below_admission_floor": below_floor,
        "removed_near_duplicate": near_removed,
        "removed_protected_eval": len(quarantined),
        "protected_eval_family_hits": dict(family_hits),
        "protected_eval_scan": "PASS" if not quarantined else "QUARANTINED",
        "protected_eval_degenerate_skipped": degenerate_skipped,
        "protected_eval_degenerate_rule": "a file whose normalized detection "
            "representation is empty carries no family-specific information and "
            "is not evidence of overlap (corpus protocol §10.9); the normalized "
            "channel is skipped for it. No minimum-content threshold is applied "
            "to non-degenerate values.",
        "admission_floor_bytes": NEAR_DEDUP_RAW_FLOOR,
        "admission_floor_note": "declared admission filter, not merely near-dedup "
                                "eligibility; files below it cannot be selected",
        "by_language": {l: {"files": counts[l],
                            "bytes": sum(r["file_bytes"] for r in universe
                                         if r["language_canonical"] == l)}
                        for l in sorted(counts)},
        "by_repository": {repo: {"files": sum(1 for r in universe if r["repository"] == repo),
                                 "bytes": sum(r["file_bytes"] for r in universe
                                              if r["repository"] == repo)}
                          for repo in sorted(universe_repos)},
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    SELECTED_SUMMARY.write_text(json.dumps({
        **summary_common,
        "artifact": str(SELECTED_MANIFEST),
        "manifest_sha256": selected_sha,
        "universe_manifest_sha256": universe_sha,
        "sampler": SAMPLER,
        "sampler_cell": "(repository, canonical_language)",
        "target_bytes": TARGET_BYTES,
        "rows": len(chosen), "bytes": selected_bytes,
        "deviation_from_target_pct": 100 * (selected_bytes - TARGET_BYTES) / TARGET_BYTES,
        "by_language": language_report,
        "by_repository": {r: repo_bytes[r] for r in sorted(repo_bytes)},
        "repositories_eligible": len(universe_repos),
        "repositories_represented": len(repo_bytes),
        "repositories_zero_selected": sorted(universe_repos - set(repo_bytes)),
        "max_repository_share_pct": 100 * max_repo_bytes / selected_bytes,
        "repository_cap_enforced": False,
        "repository_cap_note": "the frozen sampler bounds per-CELL exposure by "
                               "lambda_l; a cross-language repository cap is not "
                               "part of it and is reported, not imposed",
        "all_target_languages_present": sorted(realized) == sorted(TARGET_LANGUAGES),
        "training_mixture_created": False,
        "binary_training_shards": "NOT_CREATED",
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nwrote {UNIVERSE_MANIFEST.name}, {SELECTED_MANIFEST.name}, summaries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
