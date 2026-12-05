from eval.code_benchmarks import CodeTask, postprocess, tasks


def test_evalplus_is_streamed_and_has_expected_first_task():
    first = next(iter(tasks("humaneval_plus", limit=1)))
    assert isinstance(first, CodeTask)
    assert first.task_id == "HumanEval/0"
    assert "def has_close_elements" in first.prompt


def test_lcb_v6_is_test6_only():
    selected = list(tasks("livecodebench_v6", limit=2))
    assert len(selected) == 2
    assert all(item.benchmark == "livecodebench_v6" for item in selected)


def test_postprocess_evalplus_keeps_function_prompt():
    assert postprocess("humaneval_plus", "def f():\n", "    return 1") == "def f():\n    return 1"


def test_postprocess_livecodebench_extracts_python_fence():
    raw = "text\n```python\nprint(1)\n```\nmore"
    assert postprocess("livecodebench_v6", "", raw) == "print(1)"


def test_postprocess_swebench_rejects_non_diff():
    assert postprocess("swebench_verified", "", "I would edit x.py") == ""


def test_postprocess_swebench_accepts_official_patch_tag():
    raw = "<patch>\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n</patch>"
    assert postprocess("swebench_verified", "", raw).startswith("--- a/x.py")
