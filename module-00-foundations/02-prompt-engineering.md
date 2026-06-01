# Module 0 — Lesson 2: Prompt Engineering

## What is Prompt Engineering?

A **prompt** is the text input you send to an LLM. **Prompt engineering** is the craft of designing prompts that reliably produce the output you want.

In agentic AI systems, prompt engineering is critical — your agent's behavior, reliability, and quality are almost entirely determined by how well you've written its prompts.

---

## Anatomy of a Prompt

Most modern LLM APIs use a **chat format** with distinct roles:

```
System message   → Sets the persona, rules, and context for the model
User message     → The human's input / question
Assistant message → The model's response (can be pre-filled)
```

Example:
```python
messages = [
    {
        "role": "system",
        "content": "You are a helpful Python tutor. Always explain with code examples. Be concise."
    },
    {
        "role": "user",
        "content": "What is a list comprehension?"
    }
]
```

The **system prompt** is the most powerful tool you have. Get it right and your agent behaves consistently. Get it wrong and no amount of user-message tweaking will fix it.

---

## Core Prompting Techniques

### 1. Zero-Shot Prompting
Asking the model directly with no examples:
```
"Classify this email as spam or not spam: 'You won a free iPhone! Click here.'"
```
Works for simple tasks where the model has strong built-in understanding.

### 2. Few-Shot Prompting
Providing 2–5 examples before your actual question:
```
Classify the sentiment of these reviews:

Review: "Amazing product, love it!" → Positive
Review: "Terrible quality, broke in a day" → Negative
Review: "It's okay, nothing special" → Neutral

Review: "Best purchase I've made this year!" → ???
```
Works much better than zero-shot for tasks that need a specific output format or subtle classification.

### 3. Chain-of-Thought (CoT) Prompting
Asking the model to "think step by step" before giving the final answer:
```
Q: Roger has 5 tennis balls. He buys 2 more cans of 3 balls each. How many does he have?

Let's think step by step:
- Roger starts with 5 balls
- He buys 2 cans × 3 balls = 6 new balls
- Total = 5 + 6 = 11 balls

A: 11
```
This dramatically improves performance on reasoning tasks. The model "uses" the intermediate steps as scratch paper.

### 4. ReAct (Reason + Act)
Critical for agents — covered in depth in Module 1. The model alternates between:
- **Thought**: reasoning about what to do
- **Action**: calling a tool
- **Observation**: processing the tool's result

### 5. Structured Output Prompting
Telling the model exactly what format to use:
```
Extract the person's info and return as JSON:
{
  "name": "...",
  "age": ...,
  "city": "..."
}

Input: "John is a 28-year-old software engineer from Seattle."
```
Modern LLMs support **JSON mode** and **structured outputs** natively, which is even better.

---

## Prompt Engineering Principles

### Be Specific, Not Vague
❌ "Write a good summary"
✅ "Write a 3-sentence summary of the following article, focusing on the main argument and conclusion"

### Use Delimiters to Separate Content
Use XML tags, triple backticks, or ---:
```
Summarize the text below.

<article>
{{ article_text }}
</article>

Summary:
```
This prevents "prompt injection" attacks where malicious input in `article_text` tries to override your instructions.

### Tell the Model What Role to Play
```
You are a senior software engineer reviewing a pull request.
Your job is to find bugs, security issues, and suggest improvements.
Be direct. Use bullet points.
```

### Specify Output Format Explicitly
```
Return your answer as a JSON object with these exact keys:
- "answer": string
- "confidence": number between 0 and 1
- "sources": list of strings
```

### Handle Edge Cases in the Prompt
```
If the user asks something outside of tax law, respond:
"I can only help with tax-related questions."
```

---

## System Prompt Best Practices for Agents

When building agents, your system prompt should include:

1. **Persona**: What role the agent plays
2. **Goal**: What the agent is trying to accomplish
3. **Tools available**: What tools it can use and when
4. **Constraints**: What it should NOT do
5. **Output format**: How it should structure responses
6. **Fallback behavior**: What to do when uncertain

Example agent system prompt:
```
You are a research assistant with access to a web search tool and a calculator.

Your goal: Answer the user's question as accurately as possible using your tools.

Tools available:
- search(query): Returns web search results
- calculate(expression): Evaluates a math expression

Rules:
- Always search before answering factual questions you're uncertain about
- Never make up citations or sources
- If you cannot find the answer, say so clearly
- Format your final answer in plain English, not bullet points

When you use a tool, explain why before calling it.
```

---

## Common Mistakes

| Mistake | Fix |
|---|---|
| Vague instructions | Be explicit about format, length, tone |
| No examples for complex tasks | Add 2-3 few-shot examples |
| Allowing prompt injection | Use delimiters to separate instructions from data |
| Not testing with edge cases | Always test: empty input, long input, adversarial input |
| Overcrowding the system prompt | Keep it focused; agents get confused with 20+ rules |

---

## Temperature and Sampling — When to Use What

| Task | Recommended temperature |
|---|---|
| Code generation | 0.0 – 0.2 |
| Data extraction / classification | 0.0 |
| Factual Q&A | 0.0 – 0.3 |
| Creative writing | 0.7 – 1.0 |
| Brainstorming | 0.8 – 1.0 |
| Agent reasoning | 0.0 – 0.3 (you want consistency) |

---

## Interview Tips

**Q: What is few-shot prompting and when would you use it?**
> Few-shot prompting means including 2-5 examples of input→output pairs in the prompt before your actual query. Use it when zero-shot fails — especially for tasks with a specific output format, subtle classification criteria, or domain-specific reasoning patterns.

**Q: What is chain-of-thought prompting?**
> CoT is the technique of asking the model to "think step by step" before giving the final answer. It dramatically improves performance on multi-step reasoning tasks because the intermediate steps act as a scratchpad that the model can reason with.

**Q: How do you prevent prompt injection in an LLM application?**
> Use delimiters (XML tags, triple backticks) to clearly separate instructions from user-supplied data. Validate and sanitize user input. Use a privilege model — user content should never be able to override system instructions. Monitor outputs for anomalies.

**Q: What's the difference between a system prompt and a user prompt?**
> The system prompt sets the context, persona, and rules for the entire conversation — it's under the developer's control and typically invisible to the end user. The user prompt is the actual query. In most APIs, the system message has higher authority than the user message.
