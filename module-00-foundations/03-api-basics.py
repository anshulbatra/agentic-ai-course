"""
Module 0 — Lesson 3: Making API Calls to LLMs

This file shows you how to call LLM APIs programmatically.
We'll use the Anthropic (Claude) API as our primary example,
with OpenAI equivalents shown side-by-side where helpful.

Prerequisites:
    pip install anthropic openai
    export ANTHROPIC_API_KEY="your-key-here"
    export OPENAI_API_KEY="your-key-here"
"""

import os
import anthropic

# ─────────────────────────────────────────────
# EXAMPLE 1: Basic API Call
# ─────────────────────────────────────────────

def basic_call():
    """The simplest possible API call."""
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[
            {"role": "user", "content": "What is 2 + 2? Answer in one word."}
        ]
    )

    # The response lives in message.content[0].text
    print(message.content[0].text)   # → "Four"
    print(f"Input tokens:  {message.usage.input_tokens}")
    print(f"Output tokens: {message.usage.output_tokens}")


# ─────────────────────────────────────────────
# EXAMPLE 2: System Prompt + User Message
# ─────────────────────────────────────────────

def with_system_prompt():
    """Using a system prompt to set the agent's persona."""
    client = anthropic.Anthropic()

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=512,
        system="You are a pirate. Every response must include nautical slang.",
        messages=[
            {"role": "user", "content": "What is machine learning?"}
        ]
    )

    print(message.content[0].text)


# ─────────────────────────────────────────────
# EXAMPLE 3: Multi-Turn Conversation
# ─────────────────────────────────────────────

def multi_turn_conversation():
    """
    LLM APIs are stateless — the model doesn't remember previous calls.
    You must pass the full conversation history on every request.
    """
    client = anthropic.Anthropic()

    # Build up conversation history manually
    history = []

    def chat(user_message: str) -> str:
        history.append({"role": "user", "content": user_message})

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system="You are a helpful AI tutor.",
            messages=history,  # ← always send the full history
        )

        assistant_reply = response.content[0].text
        history.append({"role": "assistant", "content": assistant_reply})
        return assistant_reply

    print(chat("What is a neural network?"))
    print(chat("Can you give me a simple analogy?"))
    print(chat("How does that relate to what you just said?"))  # works because history is preserved


# ─────────────────────────────────────────────
# EXAMPLE 4: Streaming
# ─────────────────────────────────────────────

def streaming_response():
    """
    For long responses, streaming lets you display text as it's generated
    rather than waiting for the full response. Critical for good UX.
    """
    client = anthropic.Anthropic()

    with client.messages.stream(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": "Write a haiku about machine learning."}]
    ) as stream:
        for text_chunk in stream.text_stream:
            print(text_chunk, end="", flush=True)
    print()  # newline at end


# ─────────────────────────────────────────────
# EXAMPLE 5: Structured Output (JSON)
# ─────────────────────────────────────────────

import json

def structured_output():
    """
    Ask the model to return JSON. Then parse it.
    This is how you extract structured data from unstructured text.
    """
    client = anthropic.Anthropic()

    text = "John Smith is a 34-year-old data scientist living in Austin, TX."

    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=256,
        system="You are a data extraction assistant. Always respond with valid JSON only. No explanation.",
        messages=[
            {
                "role": "user",
                "content": f"""Extract the person's details from this text and return as JSON with keys:
name, age, job_title, city.

Text: {text}"""
            }
        ]
    )

    raw = message.content[0].text
    parsed = json.loads(raw)
    print(parsed)
    # → {"name": "John Smith", "age": 34, "job_title": "data scientist", "city": "Austin"}


# ─────────────────────────────────────────────
# EXAMPLE 6: Temperature and Sampling
# ─────────────────────────────────────────────

def compare_temperatures():
    """
    Low temperature = deterministic/focused
    High temperature = creative/varied
    """
    client = anthropic.Anthropic()
    prompt = "Give me a one-sentence product name for a fitness app."

    for temp in [0.0, 0.5, 1.0]:
        msg = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=64,
            temperature=temp,
            messages=[{"role": "user", "content": prompt}]
        )
        print(f"Temperature {temp}: {msg.content[0].text.strip()}")


# ─────────────────────────────────────────────
# EXAMPLE 7: Token Counting (Cost Management)
# ─────────────────────────────────────────────

def count_tokens_before_sending():
    """
    Count tokens BEFORE sending a request to estimate cost
    and check if you'll fit within the context window.
    """
    client = anthropic.Anthropic()

    messages = [{"role": "user", "content": "Explain quantum computing in simple terms."}]

    response = client.messages.count_tokens(
        model="claude-sonnet-4-6",
        messages=messages,
    )
    print(f"This request will use {response.input_tokens} input tokens")
    # Claude Sonnet pricing (approximate): $3 per million input tokens
    cost = response.input_tokens / 1_000_000 * 3
    print(f"Estimated cost: ${cost:.6f}")


# ─────────────────────────────────────────────
# OPENAI EQUIVALENT (for reference)
# ─────────────────────────────────────────────

def openai_equivalent():
    """
    The OpenAI SDK is nearly identical.
    Knowing one means you basically know the other.
    """
    from openai import OpenAI
    client = OpenAI()  # reads OPENAI_API_KEY from env

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 2 + 2?"}
        ],
        max_tokens=64,
        temperature=0.0,
    )

    print(response.choices[0].message.content)
    print(f"Tokens used: {response.usage.total_tokens}")


# ─────────────────────────────────────────────
# KEY CONCEPTS RECAP
# ─────────────────────────────────────────────
"""
Things to remember:

1. API calls are STATELESS — send full history every time
2. Count tokens → manage cost and context window
3. system prompt → controls persona and rules
4. temperature=0 for agents and structured tasks
5. Stream for better UX on long responses
6. Always validate JSON output (models sometimes slip up)
7. Handle API errors: rate limits, timeouts, content filters
"""


if __name__ == "__main__":
    print("=== Basic Call ===")
    basic_call()

    print("\n=== System Prompt ===")
    with_system_prompt()

    print("\n=== Multi-Turn ===")
    multi_turn_conversation()

    print("\n=== Streaming ===")
    streaming_response()

    print("\n=== Structured Output ===")
    structured_output()

    print("\n=== Temperature Comparison ===")
    compare_temperatures()

    print("\n=== Token Counting ===")
    count_tokens_before_sending()
