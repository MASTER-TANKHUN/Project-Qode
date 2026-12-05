"""PQ-Gym verifiers and reward table (PQ_GYM_PLAN §3-§4)."""

from gym.verifiers import NON_TERMINATING, PROFILES, reward, verify


def task(name, args, spec="if", mode="chat"):
    return {"verifier": {"name": name, "args": args}, "reward_spec": spec, "prompt_mode": mode}


def test_non_terminating_is_never_better():
    for spec, p in PROFILES.items():
        assert NON_TERMINATING <= min(p.values()), spec
        t = task("if_constraints", {"constraints": []}, spec)
        assert reward(t, {"pass": True}, terminated=False) == NON_TERMINATING


def test_if_constraints():
    c = [{"id": "bullets", "n": 3}, {"id": "no_commas"}, {"id": "end_phrase", "phrase": "That is all."}]
    good = "* one\n* two\n* three\nThat is all."
    assert verify(task("if_constraints", {"constraints": c}), good)["pass"]
    assert not verify(task("if_constraints", {"constraints": c}), "* one, two\n* three\nThat is all.")["pass"]
    para = [{"id": "paragraphs", "n": 2}, {"id": "title"}, {"id": "postscript", "marker": "P.S."}]
    assert verify(task("if_constraints", {"constraints": para}), "<<T>>\nfirst\n***\nsecond\nP.S. bye")["pass"]
    th = [{"id": "language_th"}, {"id": "include_keywords", "words": ["แผน", "ง่าย"]}]
    assert verify(task("if_constraints", {"constraints": th}), "วางแผนให้ง่ายที่สุด")["pass"]
    assert verify(task("if_constraints", {"constraints": [{"id": "json"}]}), '```json\n{"a": 1}\n```')["pass"]


def test_math_answer():
    t = task("math_answer", {"answer": "132194.02", "money": True}, "math")
    assert verify(t, "steps...\nAnswer: 132,194.02 baht")["pass"]
    assert verify(t, "so \\boxed{132194.02}")["pass"]
    assert not verify(t, "Answer: 132,000")["pass"]
    f = task("math_answer", {"answer": "\\frac{3}{4}"}, "math")
    assert verify(f, "\\boxed{0.75}")["pass"] and verify(f, "\\boxed{\\dfrac{3}{4}}")["pass"]
    assert reward(f, verify(f, "no idea")) == PROFILES["math"]["violation"]


def test_logic_exact():
    t = task("logic_exact", {"answer": "tea"}, "mcq")
    assert verify(t, "House 3 drinks tea.\nAnswer: Tea")["pass"]
    assert not verify(t, "Answer: coffee")["pass"]
    s = task("logic_exact", {"set": ["alice", "ben"]}, "mcq")
    assert verify(s, "Answer: Ben, Alice")["pass"] and verify(s, "Answer: Alice and Ben")["pass"]
    assert not verify(s, "Answer: Alice")["pass"]


def test_tool_call():
    calc = task("tool_call", {"expect": "calculator", "value": 391.0}, "tool")
    assert verify(calc, '<tool_call>{"name": "calculator", "arguments": {"expression": "17*23"}}')["pass"]
    v = verify(calc, '<tool_call>{"name": "calculator", "arguments": {"expression": "17+23"}}')
    assert not v["pass"] and reward(calc, v) == 0.2
    none = task("tool_call", {"expect": None}, "tool")
    assert verify(none, "Bangkok is the capital of Thailand.")["pass"]
    assert not verify(none, '<tool_call>{"name": "web_search", "arguments": {"query": "capital"}}')["pass"]
    ws = task("tool_call", {"expect": "web_search", "keywords": ["gold", "price"]}, "tool")
    assert verify(ws, '<tool_call>{"name": "web_search", "arguments": {"query": "gold price today"}}')["pass"]
