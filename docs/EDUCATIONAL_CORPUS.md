# PQode educational corpus: manifest-first workflow

This workflow treats `deep-research-report(1).md` as a discovery input, not a
whitelist. A downloader is allowed to acquire a source only when its title /
version policy row is `APPROVED`, has license evidence, and explicitly permits
AI training. Unknown report candidates are emitted as
`NEEDS_LICENSE_REVIEW`.

## Layout

The default output is `D:\PQode\educational_corpus`; use `--output-root
F:\...` when the pilot is assigned to F:. The generated layout is:

```text
educational_corpus/
  sources/source_manifest.jsonl
  sources/approved_sources.jsonl
  sources/license_review.jsonl
  sources/excluded_sources.jsonl
  raw/<source_id>/snapshot-<sha256>.html|bin
  extracted/documents.jsonl
  clean/educational.jsonl
  clean/dataset.jsonl
  reserve/benchmark_fingerprints.jsonl
  manifests/acquisition_manifest.json
  manifests/extraction_manifest.json
```

The pilot budget defaults to 20M words/tokens as a hard upper bound in the
processor. It is an engineering pilot, not a claim that the report's public
catalog pages contain that many clean tokens.

## Commands

```powershell
python scripts/build_educational_corpus.py manifest
python scripts/build_educational_corpus.py download
python scripts/build_educational_corpus.py process --max-tokens 20000000
```

Run `manifest` first. `download` fails closed for review, denied and reserve
rows. Raw snapshots are content-addressed and their SHA-256 is recorded in the
acquisition manifest. The processing output keeps source URL, version,
license, domain, language, snapshot hash, quality scores, equation signal,
benchmark risk and content hash on every document.

The deny registry stores no benchmark or exam payload text. It supports exact,
normalized and 5-gram fingerprint records, plus source/identity aliases. Add
fingerprints from a separately controlled evaluation environment with
`educational_corpus.deny_registry.build_fingerprints`; never commit the source
questions or answers.
