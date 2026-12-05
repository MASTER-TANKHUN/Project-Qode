from __future__ import annotations

from scripts.build_j19_python_posttrain_replay import payload_without_path_header, push_lowest


def test_path_header_is_not_part_of_protected_eval_payload() -> None:
    assert payload_without_path_header("# owner/repo/main.py\n\nprint('ok')\n") == "print('ok')\n"
    assert payload_without_path_header("print('ok')\n") == "print('ok')\n"


def test_hash_sampler_keeps_exact_capacity_deterministically() -> None:
    rows = [
        {"document_id": f"doc-{index}", "text": str(index)} for index in range(20)
    ]
    first: list[tuple[int, str, dict]] = []
    second: list[tuple[int, str, dict]] = []
    for row in rows:
        push_lowest(first, row, 5, 17)
    for row in reversed(rows):
        push_lowest(second, row, 5, 17)
    assert len(first) == len(second) == 5
    assert {item[2]["document_id"] for item in first} == {
        item[2]["document_id"] for item in second
    }
