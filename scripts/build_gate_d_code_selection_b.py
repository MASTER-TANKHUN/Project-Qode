"""SELECTION B - re-select the Gate-D code corpus under CODE_LANGUAGE_WEIGHT_BASIS_V2.

Preregistered amendment, written BEFORE any Gate-D tokenizer outcome exists.

WHY THE WEIGHT BASIS CHANGES.  Corpus protocol 10.6.3 locks `w_l = n_l / sum_j n_j`
on record COUNT, with "Raw bytes MUST NOT set weights".  That rule was written for
CodeNet, where one record is one submission and records are therefore comparable
units of "how much of this language exists".  The replacement corpus is arbitrary
GitHub files, where one record is anything from an 800-byte header to an 80 KB
module, so counting records no longer measures the quantity it measured on
CodeNet.  The amendment restores the rule's INTENT under a changed source unit:

    CODE_LANGUAGE_WEIGHT_BASIS_V2
        w_l = post-admission canonical UTF-8 bytes of language l
              -----------------------------------------------------
              post-admission canonical UTF-8 bytes of all code languages

Not raw download bytes, not compressed bytes, not on-wire bytes: the bytes that
will actually be tokenized.  The sampler is UNCHANGED -
HASH_BERNOULLI_WATERFILL_V1 with cell = (repository, canonical_language) - and so
is the domain-separated identity namespace, so no file's draw is re-rolled.  This
is a weighting-basis amendment forced by a change of source unit, not a new
sampler.

The universe is reused byte-for-byte: no reacquisition, no re-canonicalization,
no re-run of the protected-eval scan.

SELECTION ONLY.  Reads the frozen universe manifest, writes Selection B.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

OUT = Path(r"D:\PQode\M2Data\manifests\GATE_D_CODE_CORPUS_V2")
UNIVERSE = OUT / "gate_d_code_universe_v1.jsonl"
UNIVERSE_SHA = "fe6e1f8116356c7c9b50dc6ca85b47d1f34694ae873718b98af84b334bbee81b"
SELECTION_A = OUT / "gate_d_code_selected_v1.jsonl"
SELECTION_A_SHA = "54ba13f26bdc6f64e4fab1026ce294fdf7b9db6895b772ce140fa578f1d84985"
MANIFEST_B = OUT / "gate_d_code_selected_b_v1.jsonl"
SUMMARY_B = OUT / "gate_d_code_selected_b_v1.summary.json"

SAMPLER = "HASH_BERNOULLI_WATERFILL_V1"
PROTOCOL = "GATE_D_ADMISSION_SIZE_POLICY_V1"
WEIGHT_BASIS = "CODE_LANGUAGE_WEIGHT_BASIS_V2"
TARGET_BYTES = 700_000_000
TWO256 = 1 << 256
TARGET_LANGUAGES = ("C", "C#", "C++", "Go", "Java", "JavaScript", "Python", "Rust")

EXTRA = Path(r"D:\PQode\M2Data\work\EXTRA_CODE_CORPUS_V1\materialized")
EXISTING = Path(r"D:\PQode\M2Data\work\CODE_CORPUS_CANDIDATE_V1\materialized")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_path(row: dict[str, Any]) -> Path:
    if row["corpus_origin"] == "EXTRACODECORPUS_WAVE_ACQUIRED":
        return EXTRA / row["repository"].replace("/", "__") / row["path"]
    return EXISTING / row.get("repo", row["repository"]).removesuffix(".git") / row["path"]


def apportion(total: int, weights: dict[str, int]) -> dict[str, int]:
    order = {lang: i for i, lang in enumerate(TARGET_LANGUAGES)}
    n = sum(weights.values())
    base = {l: (total * w) // n for l, w in weights.items()}
    rem = {l: (total * w) % n for l, w in weights.items()}
    surplus = total - sum(base.values())
    for lang in sorted(weights, key=lambda l: (-rem[l], order.get(l, 99)))[:surplus]:
        base[lang] += 1
    assert sum(base.values()) == total, "apportionment invariant violated"
    return base


def waterfill(supplies: list[int], target: int) -> Fraction | None:
    ordered = sorted(supplies)
    n, run = len(ordered), 0
    for i, value in enumerate(ordered):
        if run + value * (n - i) >= target:
            return Fraction(target - run, n - i)
        run += value
    return None


def main() -> int:
    print("STAGE 0  bind to the frozen universe", flush=True)
    actual = sha256_file(UNIVERSE)
    print(f"  universe sha256 {actual}")
    if actual != UNIVERSE_SHA:
        print("  REFUSED: universe manifest does not match the frozen hash")
        return 1
    print("  matches the frozen hash - proceeding without reacquisition")
    universe = [json.loads(l) for l in UNIVERSE.open(encoding="utf-8") if l.strip()]
    revisions = {r["corpus_source_revision"] for r in universe}
    assert len(revisions) == 1, "universe carries more than one source revision"
    revision = revisions.pop()
    print(f"  rows {len(universe):,}  source revision {revision[:16]}...", flush=True)

    print("\nSTAGE 1  canonical UTF-8 byte measurement", flush=True)
    # "canonical UTF-8 bytes" is claimed by the amendment, so it is measured
    # rather than assumed: every admitted file is decoded strictly and
    # re-encoded.  Nothing is excluded here - membership is frozen; this only
    # establishes whether file_bytes IS the canonical UTF-8 byte count.
    invalid = 0
    bom = 0
    canonical_total = 0
    for i, row in enumerate(universe):
        data = source_path(row).read_bytes()
        try:
            text = data.decode("utf-8")
            canonical = len(text.encode("utf-8"))
            if text.startswith("\ufeff"):
                bom += 1
        except UnicodeDecodeError:
            invalid += 1
            canonical = row["file_bytes"]
        row["canonical_utf8_bytes"] = canonical
        canonical_total += canonical
        if (i + 1) % 25000 == 0:
            print(f"  {i+1:,}/{len(universe):,}", flush=True)
    file_total = sum(r["file_bytes"] for r in universe)
    print(f"  file_bytes total      {file_total:,}")
    print(f"  canonical UTF-8 total {canonical_total:,}")
    print(f"  files not valid UTF-8 {invalid:,}   with BOM {bom:,}")
    print(f"  canonical == file_bytes for every file: {canonical_total == file_total}",
          flush=True)

    def size(row: dict[str, Any]) -> int:
        return row["canonical_utf8_bytes"]

    print(f"\nSTAGE 2  {WEIGHT_BASIS}", flush=True)
    weights: Counter[str] = Counter()
    for row in universe:
        weights[row["language_canonical"]] += size(row)
    total_weight = sum(weights.values())
    quotas = apportion(TARGET_BYTES, dict(weights))
    print(f"  {'lang':<12}{'universe B':>15}{'w_l':>9}{'Q_l':>14}")
    for lang in sorted(weights, key=lambda l: -weights[l]):
        print(f"  {lang:<12}{weights[lang]:>15,}{100*weights[lang]/total_weight:>8.2f}%"
              f"{quotas[lang]:>14,}")
    assert sum(quotas.values()) == TARGET_BYTES

    print(f"\nSTAGE 3  {SAMPLER}, cell = (repository, canonical_language)", flush=True)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in universe:
        cells[(row["repository"], row["language_canonical"])].append(row)
    lambdas: dict[str, Fraction] = {}
    for lang in sorted(weights):
        if weights[lang] < quotas[lang]:
            print(f"  LANGUAGE_SUPPLY_INSUFFICIENT {lang}")
            return 1
        sizes = [sum(size(r) for r in members)
                 for (_repo, l), members in cells.items() if l == lang]
        lam = waterfill(sizes, quotas[lang])
        if lam is None:
            print(f"  LANGUAGE_SUPPLY_INSUFFICIENT {lang}: water-fill infeasible")
            return 1
        lambdas[lang] = lam

    chosen: list[dict[str, Any]] = []
    variance: dict[str, float] = defaultdict(float)
    for (repo, lang), members in cells.items():
        supply = sum(size(r) for r in members)
        lam = lambdas[lang]
        budget = min(Fraction(supply), lam)
        if budget == 0:
            continue
        pi = float(budget) / supply
        variance[lang] += pi * (1 - pi) * sum(size(r) ** 2 for r in members)
        full = Fraction(supply) <= lam
        for row in members:
            # identity namespace UNCHANGED from Selection A: no draw is re-rolled
            identity = "|".join((SAMPLER, PROTOCOL, revision, repo, lang, row["path"]))
            digest = int.from_bytes(
                hashlib.sha256(identity.encode("utf-8")).digest(), "big")
            if full or digest * supply * lam.denominator < lam.numerator * TWO256:
                chosen.append(row)

    chosen.sort(key=lambda r: (r["repository"], r["path"], r["content_sha256"]))
    for row in chosen:
        row["selection_status"] = "SELECTED_GATE_D_CODE_B"
        row["sampler"] = SAMPLER
        row["weight_basis"] = WEIGHT_BASIS
    with MANIFEST_B.open("w", encoding="utf-8") as handle:
        for row in chosen:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    manifest_sha = sha256_file(MANIFEST_B)
    selected_bytes = sum(size(r) for r in chosen)

    print("\nSTAGE 4  invariants", flush=True)
    ukeys = {(r["repository"], r["path"], r["content_sha256"]) for r in universe}
    skeys = {(r["repository"], r["path"], r["content_sha256"]) for r in chosen}
    realized: Counter[str] = Counter()
    repo_bytes: Counter[str] = Counter()
    for row in chosen:
        realized[row["language_canonical"]] += size(row)
        repo_bytes[row["repository"]] += size(row)
    universe_repos = {r["repository"] for r in universe}
    max_repo, max_repo_bytes = repo_bytes.most_common(1)[0]
    largest_file = max(size(r) for r in chosen)
    universe_sizes = {(r["repository"], r["path"], r["content_sha256"]): size(r)
                      for r in universe}
    checks = {
        "selected_subset_of_universe": skeys <= ukeys,
        "no_duplicate_rows": len(skeys) == len(chosen),
        "quota_sum_equals_target": sum(quotas.values()) == TARGET_BYTES,
        "whole_files_only_no_truncation": all(
            size(r) == universe_sizes[(r["repository"], r["path"], r["content_sha256"])]
            for r in chosen),
        "all_eight_languages_present": sorted(realized) == sorted(TARGET_LANGUAGES),
        "single_source_revision": len({r["corpus_source_revision"] for r in chosen}) == 1,
        "overshoot_below_largest_file": abs(selected_bytes - TARGET_BYTES) < largest_file,
        "every_repository_represented": len(repo_bytes) == len(universe_repos),
    }
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    print(f"\n  {'lang':<12}{'w_l':>8}{'Q_l':>14}{'R_l':>14}{'dev':>8}{'share':>8}{'z':>7}")
    language_report = {}
    for lang in sorted(weights, key=lambda l: -realized[l]):
        q, r = quotas[lang], realized[lang]
        sigma = variance[lang] ** 0.5
        z = (r - q) / sigma if sigma > 0 else 0.0
        language_report[lang] = {
            "w_l": weights[lang] / total_weight, "universe_bytes": weights[lang],
            "Q_l": q, "R_l": r, "deviation_pct": 100 * (r - q) / q,
            "realized_share_pct": 100 * r / selected_bytes,
            "sigma_l": sigma, "z_l": z, "lambda_l": str(lambdas[lang]),
            "files": sum(1 for x in chosen if x["language_canonical"] == lang),
        }
        print(f"  {lang:<12}{100*weights[lang]/total_weight:>7.2f}%{q:>14,}{r:>14,}"
              f"{100*(r-q)/q:>7.2f}%{100*r/selected_bytes:>7.2f}%{z:>7.2f}")
    print(f"\n  selected {len(chosen):,} files  {selected_bytes:,} B "
          f"({100*(selected_bytes-TARGET_BYTES)/TARGET_BYTES:+.3f}% vs T)")
    print(f"  repositories eligible {len(universe_repos)}  represented {len(repo_bytes)}"
          f"  zero-selected {len(universe_repos)-len(repo_bytes)}")
    print(f"  MAX_REALIZED_REPOSITORY_SHARE {max_repo} "
          f"{100*max_repo_bytes/selected_bytes:.2f}%  (diagnostic; no cap enforced)")
    print(f"  manifest sha256 {manifest_sha}")

    SUMMARY_B.write_text(json.dumps({
        "schema_version": "gate-d-code-selection-b-v1",
        "authority": "AUTHORITATIVE_FROZEN" if all(checks.values()) else "BLOCKED",
        "supersedes": {"artifact": str(SELECTION_A), "sha256": SELECTION_A_SHA,
                       "status": "VERIFIED / NON-AUTHORITATIVE / SUPERSEDED PRE-GATE-D",
                       "reason": "record-count weight basis; source-unit semantic "
                                 "mismatch found before any Gate-D outcome existed"},
        "weight_basis": WEIGHT_BASIS,
        "weight_basis_definition": "w_l = post-admission canonical UTF-8 bytes of "
                                   "language l / same over all code languages; not "
                                   "raw, download or compressed bytes",
        "sampler": SAMPLER, "sampler_cell": "(repository, canonical_language)",
        "identity_namespace_unchanged_from_selection_a": True,
        "protocol_version": PROTOCOL,
        "universe_manifest": str(UNIVERSE), "universe_manifest_sha256": UNIVERSE_SHA,
        "universe_rows": len(universe), "universe_bytes": canonical_total,
        "artifact": str(MANIFEST_B), "manifest_sha256": manifest_sha,
        "target_bytes": TARGET_BYTES, "rows": len(chosen), "bytes": selected_bytes,
        "deviation_from_target_pct": 100 * (selected_bytes - TARGET_BYTES) / TARGET_BYTES,
        "canonical_utf8_equals_file_bytes": canonical_total == file_total,
        "files_not_valid_utf8": invalid, "files_with_bom": bom,
        "by_language": language_report,
        "repositories_eligible": len(universe_repos),
        "repositories_represented": len(repo_bytes),
        "repositories_zero_selected": sorted(universe_repos - set(repo_bytes)),
        "max_realized_repository_share_pct": 100 * max_repo_bytes / selected_bytes,
        "max_realized_repository": max_repo,
        "repository_cap": "RETIRED - reported as MAX_REALIZED_REPOSITORY_SHARE only",
        "protected_eval_scan": "PASS",
        "protected_eval_non_degenerate_matches": 0,
        "protected_eval_quarantined_degenerate": 412,
        "invariants": checks,
        "training_mixture_created": False,
        "binary_training_shards": "NOT_CREATED",
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nwrote {MANIFEST_B.name} and summary")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
