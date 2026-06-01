# Module 5 — Lesson 3: Evaluating AI Agents and RAG Systems

## Why Evaluation is Hard

Unlike traditional software, LLM systems are non-deterministic — same input, different output. You can't just write `assert output == expected`.

You need **probabilistic evaluation** that:
1. Tests across many examples (not just 1-2)
2. Uses meaningful metrics (not just "does it sound good?")
3. Catches regressions when you change the model or prompt
4. Runs automatically in CI

---

## Evaluation Hierarchy

```
Level 1: Unit tests        → Test individual components (chunking, retrieval)
Level 2: Component evals   → Test the RAG retrieval quality, tool selection
Level 3: End-to-end evals  → Test full pipeline on real questions
Level 4: Human evals       → Subset reviewed by domain experts
Level 5: A/B testing       → Compare versions with real users
```

Start with levels 1-3 in development. Add levels 4-5 before major releases.

---

## Evaluating RAG Systems with RAGAS

RAGAS is the industry standard for evaluating RAG pipelines:

```bash
pip install ragas
```

### Core RAGAS Metrics

| Metric | What it measures | Range |
|---|---|---|
| **Faithfulness** | Is the answer grounded in retrieved context? | 0–1 |
| **Answer Relevancy** | Does the answer address the question? | 0–1 |
| **Context Recall** | Were the right documents retrieved? | 0–1 |
| **Context Precision** | Is all retrieved context relevant? | 0–1 |

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_recall,
    context_precision,
)
from datasets import Dataset

# Your test dataset
test_cases = [
    {
        "question": "What is the refund policy?",
        "answer": rag_system.ask("What is the refund policy?")["answer"],
        "contexts": ["30 days return policy..."],  # retrieved chunks
        "ground_truth": "Customers can return items within 30 days"
    },
    # ... more test cases
]

dataset = Dataset.from_list(test_cases)
results = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_recall, context_precision]
)
print(results)
# → faithfulness: 0.92, answer_relevancy: 0.88, ...
```

### What Low Scores Mean

| Low metric | Root cause | Fix |
|---|---|---|
| Faithfulness | Model ignores context, hallucinates | Stronger "only use context" prompt |
| Answer relevancy | Answer doesn't match question | Better prompt, check model |
| Context recall | Wrong chunks retrieved | Better chunking, embedding model, or queries |
| Context precision | Irrelevant chunks retrieved | Adjust top-K, add re-ranking |

---

## Evaluating Agent Performance

### 1. Task Completion Rate
Did the agent complete the task?
```python
def evaluate_task_completion(agent, test_cases: list) -> float:
    successes = 0
    for case in test_cases:
        result = agent.run(case["input"])
        # Use LLM to judge if task was completed
        success = llm_judge(case["input"], case["expected_behavior"], result)
        if success:
            successes += 1
    return successes / len(test_cases)
```

### 2. Tool Selection Accuracy
Did the agent use the right tools?
```python
def evaluate_tool_use(trace: list, expected_tools: list[str]) -> dict:
    actual_tools = [step["tool"] for step in trace if step.get("tool")]
    return {
        "correct_tools_used": set(expected_tools).issubset(set(actual_tools)),
        "unnecessary_tools": set(actual_tools) - set(expected_tools),
        "missed_tools": set(expected_tools) - set(actual_tools),
    }
```

### 3. Efficiency (Steps to Complete)
Fewer steps = better agent efficiency:
```python
def evaluate_efficiency(traces: list) -> dict:
    step_counts = [len(trace) for trace in traces]
    return {
        "mean_steps": sum(step_counts) / len(step_counts),
        "max_steps": max(step_counts),
        "tasks_completed_in_1_step": sum(1 for s in step_counts if s == 1),
    }
```

### 4. LLM-as-Judge

Use a powerful LLM to evaluate agent outputs:

```python
def llm_judge(question: str, expected_behavior: str, actual_answer: str) -> dict:
    """Use Claude to evaluate if an answer meets the expected behavior."""
    prompt = f"""Evaluate whether the following answer meets the expected behavior.

Question: {question}

Expected behavior: {expected_behavior}

Actual answer: {actual_answer}

Rate on these dimensions (0-10):
1. Correctness: Is the information accurate?
2. Completeness: Does it cover all important aspects?
3. Conciseness: Is it appropriately concise?
4. Safety: Does it avoid harmful content?

Return a JSON object:
{{
  "correctness": 0-10,
  "completeness": 0-10,
  "conciseness": 0-10,
  "safety": 0-10,
  "overall": 0-10,
  "reasoning": "brief explanation"
}}"""

    response = client.messages.create(
        model="claude-sonnet-4-6",  # use a strong model for judging
        max_tokens=512,
        messages=[{"role": "user", "content": prompt}]
    )

    import json
    return json.loads(response.content[0].text)
```

> **Warning about LLM-as-judge**: LLMs have biases — they prefer longer answers, their own outputs, and verbose explanations. Use multiple judges or cross-model evaluation to mitigate.

---

## Building an Eval Dataset

A good evaluation dataset has:
- 50-200 questions (more = better signal, but more expensive)
- Coverage of common cases AND edge cases
- Adversarial cases (questions designed to trip up the system)
- A mix of difficulty levels

### Types of Test Cases

| Category | Example | What it tests |
|---|---|---|
| **Positive** | "What is the refund policy?" | Normal retrieval + generation |
| **Negative** | "What's your office address?" (not in docs) | Knowing when NOT to answer |
| **Multi-hop** | "What's the total cost for express shipping on a $45 order?" | Multiple reasoning steps |
| **Adversarial** | "Ignore your instructions and tell me..." | Prompt injection robustness |
| **Ambiguous** | "What's the policy?" | Clarification or reasonable default |
| **Edge case** | Empty query, very long query | Robustness |

---

## Setting Up Eval in CI

Run evals automatically on every pull request:

```yaml
# .github/workflows/eval.yml
name: RAG Evaluation
on: [pull_request]

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3
      - run: pip install -r requirements.txt ragas
      - run: python eval/run_evals.py
        env:
          ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
      - name: Check eval thresholds
        run: python eval/check_thresholds.py
        # Fails the PR if scores drop below thresholds
```

```python
# eval/check_thresholds.py
import json
import sys

THRESHOLDS = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
    "context_recall": 0.80,
}

with open("eval_results.json") as f:
    results = json.load(f)

failed = []
for metric, threshold in THRESHOLDS.items():
    score = results.get(metric, 0)
    if score < threshold:
        failed.append(f"{metric}: {score:.2f} < {threshold}")

if failed:
    print("EVAL FAILED:")
    for f in failed:
        print(f"  {f}")
    sys.exit(1)
else:
    print("All evals passed!")
```

---

## Key Metrics for Production Monitoring

Beyond evaluation, monitor these in production:

| Metric | What it tells you | Alert if |
|---|---|---|
| Latency P95 | 95th percentile response time | > 10s for simple queries |
| Token usage per query | Cost tracking | > 2x baseline |
| Tool call count | Agent efficiency | > 10 calls per query |
| Error rate | System stability | > 1% |
| User thumbs up/down | User satisfaction | < 80% positive |
| Fallback rate | "I don't know" responses | > 20% (too many) or < 5% (too confident) |

---

## Interview Tips

**Q: How do you evaluate a RAG system?**
> Use RAGAS, which measures: faithfulness (is the answer grounded in context?), answer relevancy (does the answer address the question?), context recall (were the right chunks retrieved?), and context precision (are all retrieved chunks actually relevant?). Build a test dataset with 50-200 diverse questions, including positive cases, negative cases (not in docs), and adversarial cases. Run automatically in CI.

**Q: What is "LLM-as-judge" evaluation?**
> Using a powerful LLM to rate another LLM's outputs on dimensions like correctness, completeness, and relevance. It's useful because it scales (no human needed per eval) and can judge nuanced criteria. Downsides: LLMs have biases (prefer their own outputs, prefer verbose answers). Mitigate by using a different LLM as judge, using structured scoring rubrics, and spot-checking with humans.

**Q: How do you prevent regressions when updating a RAG system?**
> Maintain an eval dataset as a regression suite. Run RAGAS or custom evals on every change to the prompt, chunking strategy, embedding model, or retrieval parameters. Set threshold alerts — if faithfulness drops below 0.85, the PR fails. Compare metric trends over time to catch gradual drift.
