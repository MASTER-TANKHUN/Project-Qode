#!/usr/bin/env python3
"""Resolve metadata-only immutable manifests for every frozen allocation.

This performs API metadata requests only. It never calls a payload download
endpoint and never writes under the raw/cache/download directories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import requests
import yaml
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs" / "m17_acquisition_manifests"
UA = "PQODE-M1.7-acquisition/1.0"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def source_repo(locator: str):
    tail = locator.split("/datasets/", 1)[1]
    repo, revision = tail.split("/tree/", 1)
    return repo, revision.split("/", 1)[0]


def hf_manifest(source):
    repo, revision = source_repo(source["acquisition_locator"])
    info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
    files = []
    for sibling in sorted(info.siblings, key=lambda x: x.rfilename):
        lfs = getattr(sibling, "lfs", None)
        files.append({
            "path": sibling.rfilename,
            "size": sibling.size,
            "blob_id": sibling.blob_id,
            "sha256": getattr(lfs, "sha256", None) if lfs else None,
        })
    return {
        "schema_version": "1.0", "manifest_kind": "hf_dataset_tree", "metadata_only": True,
        "allocation_id": source["id"], "source_dataset": source["source_dataset"],
        "source_revision": source["immutable_revision"], "locator": source["acquisition_locator"],
        "repo_id": repo, "revision": revision, "file_count": len(files),
        "total_size": sum(int(row["size"] or 0) for row in files), "files": files,
        "selection": {"target_raw_bytes": source["target_raw_bytes"], "sampling_unit": source.get("sampling_unit"),
                      "selection_unit": source.get("selection_unit"),
                      "rank_rule": "sha256(allocation_id\\0source_revision\\0path)"},
    }


def git_manifest(source):
    parsed = urlparse(source["acquisition_locator"])
    pieces = [piece for piece in parsed.path.split("/") if piece]
    owner, repo = pieces[0], pieces[1]
    url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{source['immutable_revision']}?recursive=1"
    response = requests.get(url, headers={"User-Agent": UA, "Accept": "application/vnd.github+json"}, timeout=120)
    response.raise_for_status()
    payload = response.json()
    tree = [{"path": row["path"], "mode": row.get("mode"), "type": row.get("type"),
             "size": row.get("size"), "sha": row.get("sha")} for row in payload.get("tree", [])]
    return {"schema_version": "1.0", "manifest_kind": "git_tree", "metadata_only": True,
            "allocation_id": source["id"], "source_dataset": source["source_dataset"],
            "source_revision": source["immutable_revision"], "locator": source["acquisition_locator"],
            "repository": f"{owner}/{repo}", "commit": source["immutable_revision"],
            "truncated": bool(payload.get("truncated")), "tree_count": len(tree), "tree": tree,
            "selection": {"target_raw_bytes": source["target_raw_bytes"], "sampling_unit": source.get("sampling_unit"),
                          "rank_rule": "sha256(allocation_id\\0source_revision\\0path)"}}


class LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href: self.links.append(href)


def sha1_manifest(url: str, source):
    response = requests.get(url, headers={"User-Agent": UA}, timeout=120)
    response.raise_for_status()
    objects = []
    for line in response.text.splitlines():
        fields = line.strip().split()
        if len(fields) >= 2 and re.fullmatch(r"[0-9a-fA-F]{40}", fields[0]):
            name = fields[-1].lstrip("*")
            objects.append({"name": name, "sha1": fields[0].lower(),
                            "url": url.rsplit("/", 1)[0] + "/" + name})
    return objects


def wikimedia_manifest(source):
    revision = "20260801"
    objects = []
    for family in ("enwiki", "thwiki"):
        url = f"https://dumps.wikimedia.org/{family}/{revision}/{family}-{revision}-sha1sums.txt"
        objects.extend([{**row, "family": family} for row in sha1_manifest(url, source)])
    return {"schema_version": "1.0", "manifest_kind": "http_object_manifest", "metadata_only": True,
            "allocation_id": source["id"], "source_dataset": source["source_dataset"],
            "source_revision": source["immutable_revision"], "locator": source["acquisition_locator"],
            "objects": objects, "object_count": len(objects),
            "selection": {"target_raw_bytes": source["target_raw_bytes"], "rank_rule": "sha256(family\\0name)"}}


def wikidata_manifest(source):
    url = source["metadata_url"]
    objects = sha1_manifest(url, source)
    return {"schema_version": "1.0", "manifest_kind": "http_object_manifest", "metadata_only": True,
            "allocation_id": source["id"], "source_dataset": source["source_dataset"],
            "source_revision": source["immutable_revision"], "locator": source["acquisition_locator"],
            "objects": objects, "object_count": len(objects),
            "selection": {"target_raw_bytes": source["target_raw_bytes"], "rank_rule": "sha256(name)"}}


def pmc_manifest(source):
    payload = requests.get(source["acquisition_locator"], headers={"User-Agent": UA}, timeout=120).json()
    objects = [{"key": row["key"], "size": row.get("size"), "md5": row.get("MD5checksum"),
                "url": "https://pmc-oa-opendata.s3.amazonaws.com/" + row["key"]} for row in payload.get("files", [])]
    return {"schema_version": "1.0", "manifest_kind": "http_object_manifest", "metadata_only": True,
            "allocation_id": source["id"], "source_dataset": source["source_dataset"],
            "source_revision": source["immutable_revision"], "locator": source["acquisition_locator"],
            "inventory": {"sourceBucket": payload.get("sourceBucket"), "creationTimestamp": payload.get("creationTimestamp")},
            "objects": objects, "object_count": len(objects),
            "selection": {"target_raw_bytes": source["target_raw_bytes"], "rank_rule": "sha256(key)"}}


def local_manifest(source):
    paths = {
        "code_project_codenet_source_manifest": "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/heavy_acquisition/manifests/project_codenet_manifest_summary.json",
        "repair_project_codenet": "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/heavy_acquisition/manifests/project_codenet_manifest_summary.json",
        "repair_runbugrun": "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/runbugrun/v2/acquisition-manifest.json",
        "repair_swe_gym": "D:/PQode/M17Pilot/raw_cache/external_closure_evidence/swe_gym_safe_yield/acquisition-manifest.json",
    }
    path = Path(paths[source["id"]])
    body = json.loads(path.read_text(encoding="utf-8"))
    if source["id"] in {"code_project_codenet_source_manifest", "repair_project_codenet"}:
        payload_path = Path(str(body["archive"]))
        expected_size = int(body["archive_bytes"])
        expected_sha = str(body["archive_sha256"])
    else:
        artifact_name = str(body["artifact"])
        payload_path = path.parent / "payload" / artifact_name if source["id"] == "repair_swe_gym" else path.parent / artifact_name
        expected_size = int(body["expected_size_bytes"])
        expected_sha = str(body["sha256"])
    return {"schema_version": "1.0", "manifest_kind": "verified_local_artifact", "metadata_only": True,
            "allocation_id": source["id"], "source_dataset": source["source_dataset"],
            "source_revision": source["immutable_revision"], "locator": source["acquisition_locator"],
            "evidence_path": str(path), "evidence_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "artifact": body, "payload_path": str(payload_path), "payload_expected_size": expected_size,
            "payload_expected_sha256": expected_sha,
            "selection": {"target_raw_bytes": source["target_raw_bytes"]}}


def provenance_plan(source, provenance, synthetic):
    locator = str(source["acquisition_locator"])
    if source["source_dataset"] == "internally_generated_verified_derivatives":
        names = {"synthetic_wikidata_derived": "wikidata_derived", "synthetic_grounded_bilingual": "grounded_bilingual",
                 "synthetic_verified_math": "verified_math", "synthetic_code_mutation_repair": "code_mutation_repair",
                 "repair_synthetic_code_mutation_repair": "repair_r2e_replacement"}
        tranche = synthetic["tranches"][names[source["id"]]]
        inputs = tranche.get("seed_sources", [])
        return {"schema_version": "1.0", "manifest_kind": "generated_materialization_plan", "metadata_only": True,
                "allocation_id": source["id"], "source_dataset": source["source_dataset"],
                "source_revision": source["immutable_revision"], "locator": locator,
                "generator_revision": tranche.get("verifier_revision"),
                "generator_config": {k: v for k, v in tranche.items() if k not in {"seed_sources"}},
                "inputs": inputs, "materializer": "data_pipeline.m17_execution.materialize_generated"}
    ref = locator.split("#", 1)[1]
    component = provenance["component_manifests"].get(ref)
    if component is None:
        component = provenance.get("approved_repository_neighborhoods_v1") if ref == "approved_repository_neighborhoods_v1" else None
    if component is None:
        raise ValueError(f"missing provenance component manifest: {ref}")
    inputs = component.get("components", component.get("repositories", []))
    return {"schema_version": "1.0", "manifest_kind": "composite_materialization_plan", "metadata_only": True,
            "allocation_id": source["id"], "source_dataset": source["source_dataset"],
            "source_revision": source["immutable_revision"], "locator": locator,
            "inputs": inputs, "input_identity_sha256": sha(canonical(inputs)),
            "materializer": "data_pipeline.m17_execution.materialize_composite",
            "selection": {"target_raw_bytes": source["target_raw_bytes"], "sampling_unit": source.get("sampling_unit")}}


def make_manifest(source, provenance, synthetic):
    dataset = source["source_dataset"]
    locator = source["acquisition_locator"]
    if dataset in {"project_codenet", "runbugrun", "swe_gym_training_partition"}:
        return local_manifest(source)
    if dataset == "internally_generated_verified_derivatives" or locator.startswith("configs/"):
        return provenance_plan(source, provenance, synthetic)
    if "huggingface.co/datasets/" in locator:
        return hf_manifest(source)
    if dataset == "wikimedia_wikipedia_wikisource_direct":
        return wikimedia_manifest(source)
    if dataset == "wikidata_snapshot":
        return wikidata_manifest(source)
    if dataset == "pmc_oa_cc0_ccby_residual":
        return pmc_manifest(source)
    if locator.startswith("https://github.com/"):
        return git_manifest(source)
    raise ValueError(f"no metadata manifest resolver for {source['id']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/m17_pilot_16gb.yaml")
    parser.add_argument("--output-dir", default="configs/m17_acquisition_manifests")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    provenance = yaml.safe_load((ROOT / config["source_provenance_freeze"]).read_text(encoding="utf-8"))
    synthetic = yaml.safe_load((ROOT / config["synthetic_generation_freeze"]).read_text(encoding="utf-8"))
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for source in config["sources"]:
        manifest = make_manifest(source, provenance, synthetic)
        path = out / f"{source['id']}.json"
        path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        results.append({"allocation_id": source["id"], "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "manifest_kind": manifest["manifest_kind"],
                        "metadata_only": manifest["metadata_only"]})
        print(json.dumps(results[-1], sort_keys=True), flush=True)
    summary = {"schema_version": "1.0", "metadata_only": True, "allocation_count": len(results), "manifests": results}
    (out / "index.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"allocation_count": len(results), "output_dir": str(out), "payload_downloaded": False}, indent=2))


if __name__ == "__main__":
    main()
