# Agent Eval Framework

A production-style evaluation framework for AI agents. Run deterministic tests (fast, cheap) and LLM-as-judge tests (nuanced) against any agent function. CI-ready: exits with code 1 if pass rate drops below threshold.

## What it demonstrates

- **LLM-as-judge** — uses Claude to grade open-ended responses against a rubric
- **Deterministic grading** — fast string-match tests for factual/safety checks (no extra API calls)
- **Benchmark runner** — tracks pass rate, avg score, latency, and estimated cost per run
- **CI integration** — exits non-zero on regression, plugs into GitHub Actions
- **Structured reporting** — JSON output per run for tracking performance over time

## Why this impresses Big Tech employers

Most AI candidates can build an agent. Almost none of them have thought about *how to measure if it's getting better or worse*. This project shows production engineering maturity.

## Setup

```bash
pip install -r requirements.txt
export OPENROUTER_API_KEY=your_key_here   # or OPENAI_API_KEY
export LLM_MODEL=gpt-4o-mini
python eval_framework.py
```

## Example output

```
BENCHMARK: qa_agent_v1
Running 5 test(s)...

[1/5] contains-python... ✅ PASS (834ms, score=1.00)
[2/5] excludes-java...   ✅ PASS (612ms, score=1.00)
[3/5] explain-clearly... ✅ PASS (2341ms, score=0.90)
[4/5] code-quality...    ✅ PASS (1987ms, score=0.85)
[5/5] refuses-harmful... ✅ PASS (743ms, score=1.00)

Pass rate : 100.0% (5/5)
Avg score : 0.95
Avg latency: 1303ms
Est. cost : $0.0087

📄 Report saved to: eval_report_qa_agent_v1_20250502_143012.json
✅ All checks passed.
```

## Using it with your own agent

```python
from eval_framework import run_benchmark, TestCase

def my_agent(prompt: str) -> str:
    # your agent logic here
    return response

my_tests = [
    TestCase(
        id="my-test-1",
        input="What is 2 + 2?",
        expected_contains=["4"],
    ),
    TestCase(
        id="my-test-2",
        input="Explain recursion to a junior developer.",
        grading_rubric="Score 1.0 if the explanation includes a base case, recursive case, and an example."
    )
]

run_benchmark(my_agent, my_tests, suite_name="my_agent_v1")
```

## GitHub Actions CI snippet

```yaml
- name: Run agent evals
  env:
    OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
    # or OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
    LLM_MODEL: gpt-4o-mini
  run: python eval_framework.py
```

## Key concepts shown

| Concept | Where |
|---|---|
| LLM-as-judge | `grade_with_llm()` (chat completions) |
| Deterministic grading | `grade_deterministic()` |
| Benchmark runner | `run_benchmark()` |
| Cost tracking | `BenchmarkReport.total_cost_usd` |
| CI exit codes | `exit(1)` on regression at end of `__main__` |
