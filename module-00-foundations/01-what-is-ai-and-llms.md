# Module 0 — Lesson 1: What is AI, and What are LLMs?

## The Big Picture

Artificial Intelligence (AI) is a broad field. When people say "AI" today, they almost always mean **Large Language Models (LLMs)** — systems like GPT-4, Claude, or Gemini that can read and generate human language.

This course focuses on **Agentic AI**: building systems where LLMs don't just answer questions — they *plan, decide, use tools, and take actions* to complete complex tasks.

---

## What is a Language Model?

A language model is a system trained to **predict the next word** (technically: the next *token*) given what came before.

```
Input:  "The capital of France is ___"
Output: "Paris"
```

That sounds simple, but at massive scale — trained on billions of documents — this ability to predict the next word produces systems that can:
- Write code
- Reason through problems step by step
- Understand context across a long conversation
- Follow complex instructions

---

## What is a Token?

LLMs don't process characters or words directly — they process **tokens**.

A token is roughly 3/4 of a word on average. Examples:
```
"Hello"       → 1 token
"Hello world" → 2 tokens
"Unbelievable" → 3 tokens  (Un, believ, able)
```

**Why tokens matter:**
- Every LLM has a **context window** — a maximum number of tokens it can "see" at once
- Claude 3.5 Sonnet: ~200,000 tokens (~150,000 words — a full novel)
- GPT-4o: ~128,000 tokens
- You pay per token (input + output)
- Longer context = slower + more expensive

> **Mental model**: Think of the context window as the LLM's "working memory". It can only reason about what fits in this window.

---

## How LLMs Are Trained

Three stages (simplified):

### 1. Pre-training
The model reads enormous amounts of text (internet, books, code) and learns to predict the next token. This is where most knowledge is absorbed. This costs millions of dollars and takes months on thousands of GPUs.

### 2. Fine-tuning / Instruction Tuning
The model is trained on examples of (instruction → good response) pairs. This teaches it to be helpful rather than just continue text.

### 3. RLHF — Reinforcement Learning from Human Feedback
Humans rate the model's responses. The model is nudged to produce responses humans prefer. This is how ChatGPT learned to be "assistant-like".

---

## The Transformer Architecture (Just Enough)

LLMs are built on the **Transformer** architecture (introduced in Google's 2017 paper "Attention Is All You Need"). You don't need to implement one, but understanding the key idea helps:

### Self-Attention
Every token "attends to" (looks at) every other token in the context. This is how the model understands relationships between distant words.

```
"The animal didn't cross the street because it was too tired"
                                              ↑
                              What does "it" refer to? → "The animal"
```

Self-attention allows the model to resolve this.

### Parameters
A model's "size" (7B, 70B, 405B parameters) refers to the number of learnable weights. More parameters = more capacity to store knowledge, but slower and more expensive to run.

---

## LLMs vs Traditional Software

| Traditional Software | LLM |
|---|---|
| Deterministic: same input → same output | Probabilistic: same input → varies slightly |
| Explicit rules written by humans | Rules *learned* from data |
| Fails gracefully with clear errors | Can "hallucinate" (confidently be wrong) |
| Narrow: only does what it's programmed to | Generalizes to novel tasks |
| Easy to test | Hard to test comprehensively |

---

## Key Concepts You'll Hear in Interviews

| Term | Meaning |
|---|---|
| **Hallucination** | Model generates a confident but false answer |
| **Temperature** | Controls randomness (0 = deterministic, 1 = creative) |
| **Top-p / Top-k** | Other sampling parameters that affect output randomness |
| **Context window** | Max tokens the model can process at once |
| **Inference** | Running the model to generate a response (vs training) |
| **Latency** | Time to first token / time to complete response |
| **Grounding** | Connecting model outputs to real, verifiable sources |
| **Fine-tuning** | Further training a pre-trained model on your data |

---

## Interview Tips

**Q: What is a hallucination and how do you prevent it?**
> A hallucination is when an LLM generates text that is factually incorrect but sounds confident. Mitigation strategies: (1) RAG — give the model real documents to base answers on, (2) chain-of-thought prompting to make reasoning explicit, (3) output validation, (4) asking the model to say "I don't know" when uncertain.

**Q: What is the context window and why does it matter for agents?**
> The context window limits how much information an agent can reason over at once. For agents running long tasks, the conversation history can overflow the context, causing the agent to "forget" earlier steps. Solutions include summarization, memory systems, and careful context management.

**Q: What's the difference between a model's parameters and its context window?**
> Parameters are fixed weights learned during training — they encode the model's knowledge and capabilities. The context window is dynamic input — what the model can "see" during a single inference call. You can change what's in the context; you can't change the parameters without retraining.
