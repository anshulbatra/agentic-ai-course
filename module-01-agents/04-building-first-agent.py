"""
Module 1 — Lesson 4: Building Your First Agent

A complete, runnable AI agent with:
- Tool use (web search + calculator + datetime)
- Full ReAct loop
- Error handling
- Step logging for debugging

Prerequisites:
    pip install anthropic
    export ANTHROPIC_API_KEY="your-key-here"
"""

import anthropic
import json
import math
import datetime
from typing import Any

client = anthropic.Anthropic()

# ─────────────────────────────────────────────────────────────
# STEP 1: Define the tool implementations
# These are real Python functions — the agent doesn't run them,
# YOUR code does. The agent just decides which to call.
# ─────────────────────────────────────────────────────────────

def search_web(query: str) -> str:
    """
    Simulated web search. In production, use Tavily, SerpAPI, or Bing Search API.
    Sign up at: https://tavily.com (generous free tier)
    """
    # Simulated results for the demo
    fake_results = {
        "capital of australia": "Canberra is the capital of Australia.",
        "population of canberra": "Canberra has a population of approximately 472,000 (2024).",
        "population of sydney": "Sydney has a population of approximately 5.3 million (2024).",
        "eiffel tower height": "The Eiffel Tower is 330 meters (1,083 feet) tall.",
        "speed of light": "The speed of light is approximately 299,792,458 meters per second.",
    }
    query_lower = query.lower()
    for key, value in fake_results.items():
        if key in query_lower:
            return value
    return f"Search results for '{query}': No specific results found in demo data. In production, real results would appear here."


def calculate(expression: str) -> str:
    """
    Safely evaluate mathematical expressions.

    NEVER use eval() in production — it's a security vulnerability.
    Use a proper math library instead.
    """
    try:
        # Only allow safe math operations
        allowed_names = {
            k: v for k, v in math.__dict__.items() if not k.startswith("_")
        }
        allowed_names.update({"abs": abs, "round": round, "min": min, "max": max})

        # Restrict to safe characters only
        safe_chars = set("0123456789.+-*/()%, ")
        if not all(c in safe_chars or c.isalpha() for c in expression):
            return "Error: Expression contains unsafe characters"

        result = eval(expression, {"__builtins__": {}}, allowed_names)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"


def get_current_datetime() -> str:
    """Returns the current date and time."""
    now = datetime.datetime.now()
    return now.strftime("Today is %A, %B %d, %Y. The time is %I:%M %p.")


# ─────────────────────────────────────────────────────────────
# STEP 2: Define tool schemas for the model
# The model reads these to know WHAT tools exist and WHEN to use them.
# ─────────────────────────────────────────────────────────────

TOOLS = [
    {
        "name": "search_web",
        "description": (
            "Search the internet for current information. "
            "Use this when you need factual information about the world, "
            "current events, statistics, or anything that requires external knowledge. "
            "Do NOT use for math calculations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A clear, specific search query. Use keywords, not full sentences."
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "calculate",
        "description": (
            "Evaluate mathematical expressions. "
            "Use for arithmetic, percentages, and math involving numbers. "
            "Supports: +, -, *, /, %, (), and math functions like sqrt, sin, cos, log."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "A mathematical expression to evaluate, e.g. '(5 + 3) * 2' or 'sqrt(144)'"
                }
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_current_datetime",
        "description": "Get the current date and time. Use when the user asks about today's date or current time.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]

# Map names to actual functions
TOOL_FUNCTIONS = {
    "search_web": search_web,
    "calculate": calculate,
    "get_current_datetime": get_current_datetime,
}


# ─────────────────────────────────────────────────────────────
# STEP 3: The Agent class
# ─────────────────────────────────────────────────────────────

class SimpleAgent:
    def __init__(self, max_steps: int = 10, verbose: bool = True):
        self.max_steps = max_steps
        self.verbose = verbose
        self.system_prompt = """You are a helpful research assistant with access to web search,
a calculator, and a clock.

For every task:
1. Think about what information you need
2. Use your tools to gather it
3. Reason over the results
4. Give a clear, complete final answer

Always cite where you got information from (e.g., "According to my search...").
If a tool fails, try a different approach."""

    def log(self, label: str, content: Any):
        if self.verbose:
            print(f"\n{'='*50}")
            print(f"  {label}")
            print(f"{'='*50}")
            if isinstance(content, (dict, list)):
                print(json.dumps(content, indent=2))
            else:
                print(content)

    def run(self, user_message: str) -> str:
        self.log("USER", user_message)

        messages = [{"role": "user", "content": user_message}]
        step = 0

        while step < self.max_steps:
            step += 1
            self.log(f"STEP {step} — Calling LLM", "")

            # Call the LLM
            response = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=2048,
                system=self.system_prompt,
                tools=TOOLS,
                messages=messages,
            )

            self.log(f"STEP {step} — Stop reason", response.stop_reason)

            # ── Agent is done ────────────────────────────────────
            if response.stop_reason == "end_turn":
                final_text = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        final_text += block.text
                self.log("FINAL ANSWER", final_text)
                return final_text

            # ── Agent wants to call tools ────────────────────────
            elif response.stop_reason == "tool_use":
                # Add the model's response to history
                messages.append({"role": "assistant", "content": response.content})

                # Execute all requested tool calls
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        tool_name = block.name
                        tool_input = block.input

                        self.log(f"TOOL CALL: {tool_name}", tool_input)

                        # Execute the tool
                        fn = TOOL_FUNCTIONS.get(tool_name)
                        if fn:
                            try:
                                result = fn(**tool_input)
                            except Exception as e:
                                result = f"Tool error: {str(e)}"
                        else:
                            result = f"Error: Tool '{tool_name}' not found"

                        self.log(f"TOOL RESULT: {tool_name}", result)

                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": str(result),
                        })

                # Feed results back to the model
                messages.append({"role": "user", "content": tool_results})

            else:
                return f"Unexpected stop reason: {response.stop_reason}"

        return "Agent reached maximum step limit without completing the task."


# ─────────────────────────────────────────────────────────────
# STEP 4: Try it out
# ─────────────────────────────────────────────────────────────

def main():
    agent = SimpleAgent(max_steps=10, verbose=True)

    # Test queries — from simple to complex
    queries = [
        # Single tool
        "What is today's date?",

        # Math only
        "What is 15% of 847?",

        # Search only
        "How tall is the Eiffel Tower?",

        # Multi-step: search + math
        "The population of Canberra vs Sydney — what percentage is Canberra of Sydney's population?",
    ]

    for query in queries:
        print("\n" + "█"*60)
        print(f"QUERY: {query}")
        print("█"*60)
        result = agent.run(query)
        print(f"\n>>> RESULT: {result}")
        print()
        input("Press Enter for next query...")


# ─────────────────────────────────────────────────────────────
# BONUS: Minimal version (no verbose logging)
# For when you just want the answer
# ─────────────────────────────────────────────────────────────

def ask(question: str) -> str:
    """One-liner agent call."""
    return SimpleAgent(verbose=False).run(question)


if __name__ == "__main__":
    main()

    # Quick one-liner usage:
    # print(ask("What is 2 + 2?"))
