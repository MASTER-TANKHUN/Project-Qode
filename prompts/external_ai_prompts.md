# Prompts for external AI (Perplexity Deep Research + web chat AI)

Written 2026-10-04. Prompts are in English because search and code quality come out better that way.
Put every result in a new folder, e.g. `D:/PQode/M2Data/raw/web_ai_code_v1/`. Never put it on M:.

---------------------------------------------------------------------
## Part 1: Perplexity Deep Research (5 prompts, each a separate session)

Paste the "shared criteria" block above each prompt.

### Shared criteria (paste at the top of every prompt)
```
I am building the training corpus for a small (~572M parameter) code+Thai+English language model.
I need ONLY the highest-quality ("tier SSS") source code. A source passes SSS only if ALL hold:
1. Human-written (or machine-written but fully verified by tests), idiomatic, readable, with comments/docstrings that explain why.
2. Self-contained files or small modules that run; ideally ships tests or doctests.
3. Permissive licence verified from the actual LICENSE file or dataset card: MIT, BSD, Apache-2.0, PSF, CC0, CC-BY. List GPL / CC-BY-SA separately. Exclude any NC (non-commercial) licence.
4. Low benchmark contamination: must not contain HumanEval, MBPP, LiveCodeBench, CRUXEval, MultiPL-E, APPS or CodeContests solutions.
I ALREADY HAVE (do not suggest): Stack-Edu (HuggingFaceTB), Common Pile stack-v2-edu, AOSA, Open Data Structures, Jeff Erickson's Algorithms, Google eng-practices.
For every source give: exact URL, licence (quote the licence file name), size (files, MB, or tokens), languages, has tests yes/no, contamination risk, and a tier S / SS / SSS with one line of evidence.
Finish with a ranked table and a "best 20M tokens" pick list. Mark anything you could not verify as UNVERIFIED.
```

### Prompt 1: Python exemplary repositories
```
Find the 15 best GitHub repositories (or official source trees) of exemplary, well-tested Python code suitable as "textbook" training data: algorithm collections, teaching repos, clean small libraries, standard-library-quality code. Candidates to check and compare (verify, do not assume): TheAlgorithms/Python, CPython Lib/ and Lib/test, norvig/pytudes, more-itertools, sortedcontainers, attrs, networkx/algorithms, sympy small modules, Python Cookbook recipe repos, "Problem Solving with Algorithms and Data Structures", Composing Programs. Rank them by the criteria above and estimate tokens per repo.
```

### Prompt 2: Non-Python languages (C, C++, Java, JavaScript/TypeScript, Rust, Go, C#)
```
For each of C, C++, Java, JavaScript/TypeScript, Rust, Go and C#, find the 2-4 best sources of exemplary, tested, permissively licensed code for training: e.g. standard libraries (Go stdlib, Rust std + Rust by Example), TheAlgorithms per language, KACTL and other competitive-programming notebooks, cp-algorithms, Exercism example solutions per track, well-known small libraries. Verify each licence. Give an estimated token count per source and a per-language pick list.
```

### Prompt 3: Filtered Hugging Face code datasets for late-pretraining (annealing)
```
Survey quality-filtered code datasets on Hugging Face that are meant for the final annealing stage of pretraining, for example OpenCoder opc-annealing-corpus (algorithmic corpus, synthetic QA, code snippets), SmolLM-Corpus python-edu, Stack-Edu subsets, StarCoder2 self-instruct, and any newer 2025-2026 ones. For each: how it was filtered or verified, licence (dataset and generating model's terms), size in tokens, decontamination done against HumanEval/MBPP, and whether it overlaps with Stack-Edu. Recommend the best ~20M tokens that do NOT duplicate Stack-Edu.
```

### Prompt 4: Exercise-shaped data with unit tests (for SFT and RFT)
```
Compare instruction/exercise code datasets that ship executable unit tests: KodCode (V1 and V1-SFT), Magicoder OSS-Instruct-75K and Evol-Instruct-110K, OpenCoder SFT stage 1/2, and any newer verified-by-tests datasets (2025-2026). For each: licence of the dataset AND the terms of the model that generated it (e.g. GPT-4o, gpt-3.5), rows, tokens, % with tests, pass rate of reference solutions, decontamination against HumanEval/MBPP/LiveCodeBench, download size. Which are safest for training a model that may be released publicly?
```

### Prompt 5: Thai-language programming content
```
Find permissively licensed Thai-language programming material: tutorials, course notes, textbooks, Q&A or exercises with code (Python, C, JavaScript), e.g. from Thai universities, government open courseware, open textbooks, GitHub repos with Thai comments/explanations. For each: URL, licence (verified), size, format (HTML/PDF/repo), and quality notes. I need code explained in Thai, so mixed Thai text + code is ideal.
```

---------------------------------------------------------------------
## Part 2: Web chat AI writes Python files (no compiling on their side)

Note: the terms of some providers (e.g. OpenAI, Google) forbid using their output to build competing models. Read each provider's terms before using the files for training.

Note on volume: one answer is about 1-3 files (~3-10k tokens). That suits a small, very clean seed set (hundreds of files), not 20M tokens. Bug injection then multiplies each file about 12-16 times.

### Main prompt (paste once per topic batch; change the TOPICS list)
```
You are an expert Python engineer writing textbook-quality reference code. Write ONE complete Python file per topic below.

Hard requirements for every file:
- Python 3.11+, standard library only, no network, no file writes, no input().
- 300-600 lines. Self-contained. Runs with `python file.py` and exits with code 0.
- If a docstring or doctest contains `"""` or `""` quote runs, delimit that docstring with ''' instead.
- Before writing each assert, trace the code by hand on that input; the assert must match what the code (per its documented rules) actually returns.
- Top module docstring: what the code does and the key idea or algorithm, in plain English.
- Type hints on every function. Each public function has a docstring that states its contract and has 1-3 doctest examples.
- Comments explain WHY (invariants, edge cases, complexity), not what the next line does.
- A main() that runs doctest.testmod(), then 15+ plain asserts covering edge cases (empty input, zero, negatives, ties, unicode where relevant), then prints a one-line summary. End with `if __name__ == "__main__": main()`.
- No TODO, no "...", no placeholders, no pseudo-code. Every expected value in the asserts must be correct; compute them by hand if needed.
- Do not reproduce well-known benchmark problems (HumanEval, MBPP, LeetCode, Project Euler) or their wording.
Output format: for each topic, a line `### FILE: <name>.py` followed by one ```python code block, nothing else.

TOPICS:
<paste 2-3 topics from a batch below>
```

### Topic batches (new topics; they do not repeat hand code 1-250)
Batch A, data and text:
- w001_csv_dialect_sniffer: detect delimiter, quoting and header in CSV text
- w002_markdown_table_formatter: parse and re-align markdown tables
- w003_ini_config_merger: layered config with overrides and type coercion
- w004_diff_lines_lcs: line diff with LCS and unified-diff output
- w005_template_engine_mini: {{var}}, loops and if blocks with escaping
- w006_json_path_query: a small subset of JSONPath over nested dicts
- w007_log_line_parser: parse access logs and aggregate by status/hour
- w008_text_wrap_justify: full justification and hyphen-aware wrapping

Batch B, algorithms:
- w101_interval_tree: insert, delete and stabbing queries
- w102_suffix_array_lcp: suffix array + LCP, longest repeated substring
- w103_fenwick_2d: 2D binary indexed tree with range sums
- w104_a_star_grid: A* on weighted grids with tie-breaking and path rebuild
- w105_max_flow_dinic: Dinic max flow with min-cut extraction
- w106_lru_lfu_caches: LRU and LFU caches with O(1) operations
- w107_bloom_and_count_min: Bloom filter and count-min sketch with error checks
- w108_rational_simplex_small: tiny LP solver with fractions.Fraction

Batch C, simulations and systems:
- w201_bank_ledger_double_entry: double-entry ledger with Decimal and audits
- w202_elevator_scheduler: discrete-event elevator simulation
- w203_rate_limiter_variants: token bucket, leaky bucket, sliding window
- w204_task_scheduler_deps: DAG task runner with retries and timeouts (simulated clock)
- w205_inventory_fifo_costing: FIFO/LIFO/average cost inventory valuation
- w206_traffic_light_fsm: finite state machine with timed transitions
- w207_tiny_regex_engine: Thompson NFA for . * + ? | () and character classes
- w208_stack_vm: bytecode VM with a small assembler and disassembler

Batch D, maths and science (school/university level):
- w301_projectile_with_drag: RK4 with air drag vs analytic no-drag case
- w302_matrix_rref_fractions: exact RREF, rank, inverse and solve with Fraction
- w303_statistics_from_scratch: mean, variance, regression, correlation, z-scores
- w304_prime_tools: segmented sieve, Miller-Rabin, factorisation
- w305_numerical_integration: trapezoid, Simpson, Romberg with error estimates
- w306_circuit_resistors: series/parallel networks and Kirchhoff solve
- w307_probability_dice: exact distributions of dice sums with Fraction
- w308_unit_converter_dimensions: units with dimension checking

### Checking after you get the files
Save each file under `D:/PQode/M2Data/raw/web_ai_code_v1/python/`, then tell me. I will run:
`python D:/PQode/M2Data/work/check_handcode_v2.py python <files>`
Files that pass get bug injection; files that fail go back for fixing.
