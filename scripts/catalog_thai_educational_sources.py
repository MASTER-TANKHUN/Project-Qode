"""Record Thai educational-media candidates without downloading training data."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_ROOT = Path(r"D:\PQode\M2Data")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


SOURCES = [
    {
        "source_id": "thai-wikibooks",
        "title": "Thai Wikibooks",
        "language": ["th"],
        "content_type": "open_textbooks_and_learning_manuals",
        "is_educational_media": True,
        "is_web_only": False,
        "status": "READY_FOR_LICENSE_AND_PAYLOAD_PROBE",
        "payload_status": "METADATA_ONLY",
        "canonical_url": "https://th.wikibooks.org/wiki/หน้าหลัก",
        "download_locator": "https://dumps.wikimedia.org/thwikibooks/",
        "license_status": "CC-BY-SA project license; per-page and media attribution/filter still required",
        "license_evidence": "https://th.wikibooks.org/wiki/วิกิตำรา:ยินดีต้อนรับ",
        "reason": "actual Thai textbook/manual project; not Thai Wikipedia, but dump revision must be pinned before acquisition",
        "next_action": "pin thwikibooks dump revision, inspect namespaces/categories, acquire bounded text dump after contract",
    },
    {
        "source_id": "thai-oer-learn-in",
        "title": "OER Thailand / คลังทรัพยากรการศึกษาแบบเปิด",
        "language": ["th"],
        "content_type": "lessons_worksheets_quizzes_video_images_ebooks",
        "is_educational_media": True,
        "is_web_only": False,
        "status": "READY_FOR_LICENSE_AND_PAYLOAD_PROBE",
        "payload_status": "METADATA_ONLY",
        "canonical_url": "https://oer.learn.in.th/",
        "download_locator": "https://oer.learn.in.th/",
        "license_status": "portal describes Creative Commons resources; item-level license must be captured per asset",
        "license_evidence": "https://lib.hcu.ac.th/index.php/oer/",
        "reason": "real Thai OER portal with lesson/media objects; no verified bulk payload or uniform license export yet",
        "next_action": "discover catalog/API, collect item metadata and license evidence, then select bounded text-first subset",
    },
    {
        "source_id": "thai-textbook-corpus-ttc",
        "title": "Thai Textbook Corpus (TTC)",
        "language": ["th"],
        "content_type": "derived_school_textbook_word_frequency",
        "is_educational_media": False,
        "is_web_only": False,
        "status": "AUXILIARY_STATISTICS",
        "payload_status": "DERIVED_LEXICON_ONLY",
        "canonical_url": "https://stichula.org/thai-textbook-corpus/",
        "download_locator": "https://github.com/PyThaiNLP/pythainlp/blob/dev/pythainlp/corpus/ttc_freq.txt",
        "license_status": "PyThaiNLP mirror is code/package licensed; underlying textbook text is not released here",
        "license_evidence": "https://pythainlp.org/docs/5.1/_modules/pythainlp/corpus/ttc.html",
        "reason": "genuine school-textbook-derived resource, but only a frequency list is available; not raw teaching text",
        "next_action": "stage only as a small lexical/provenance resource; do not count it as Thai educational media volume",
    },
    {
        "source_id": "thai-mooc-up003",
        "title": "Thai MOOC UP003 การใช้ภาษาไทย",
        "language": ["th"],
        "content_type": "course_modules_exercises_assessments",
        "is_educational_media": True,
        "is_web_only": False,
        "status": "BLOCKED_LICENSE",
        "payload_status": "ACCESSIBLE_COURSE_PAGE_PAYLOAD_NOT_ADMITTED",
        "canonical_url": "https://lms.thaimooc.org/courses/course-v1%3AUP%2BUP003%2B2017/about",
        "download_locator": "https://lms.thaimooc.org/",
        "license_status": "CC-BY-NC-SA; non-commercial restriction conflicts with unrestricted model training policy",
        "license_evidence": "https://lms.thaimooc.org/courses/course-v1%3AUP%2BUP003%2B2017/about",
        "reason": "real Thai instructional course, but CC-BY-NC-SA is not admitted to the current training path",
        "next_action": "permission or a compatible commercial-training grant; otherwise keep eval/contract-only",
    },
    {
        "source_id": "thai-ipst-myipst",
        "title": "My IPST / SciMath Thai teaching media",
        "language": ["th"],
        "content_type": "teacher_guides_lesson_plans_presentations_video_quizzes_worksheets",
        "is_educational_media": True,
        "is_web_only": False,
        "status": "BLOCKED_RIGHTS_UNRESOLVED",
        "payload_status": "CATALOG_ACCESSIBLE_PAYLOAD_NOT_ADMITTED",
        "canonical_url": "https://myipst.ipst.ac.th/",
        "download_locator": "https://myipst.ipst.ac.th/",
        "license_status": "all-rights-reserved or item-level terms not cleared",
        "license_evidence": "https://myipst.ipst.ac.th/",
        "reason": "definitely real Thai teaching media, but portal access does not grant corpus redistribution/training rights",
        "next_action": "request permission or use only as discovery/metadata; do not bulk fetch",
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    root = args.output_root.resolve()
    payload = {
        "schema_version": "m2-thai-educational-source-candidates-v1",
        "generated_at": now(),
        "source_count": len(SOURCES),
        "actual_educational_media_count": sum(row["is_educational_media"] for row in SOURCES),
        "raw_payloads_staged": 0,
        "policy": "discovery and rights ledger only; no source was bulk downloaded by this catalog step",
        "sources": SOURCES,
    }
    path = root / "manifests" / "thai_educational_source_candidates.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"path": str(path), "source_count": len(SOURCES), "raw_payloads_staged": 0}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
