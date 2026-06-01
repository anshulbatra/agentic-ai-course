"""
Module 3 — Lesson 3: Agentic Workflows with LangGraph

Two complete examples:
1. Research Agent — multi-step research with tool use
2. Code Review Agent — reflection pattern (write → review → improve)

Prerequisites:
    pip install langgraph langchain-anthropic
    export ANTHROPIC_API_KEY="your-key-here"
"""

from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, BaseMessage
from typing import TypedDict, Annotated, Sequence
import operator
import json


# ═════════════════════════════════════════════════════════════
# EXAMPLE 1: Research Agent
# Takes a research question, searches multiple times, synthesizes answer
# ═════════════════════════════════════════════════════════════

class ResearchState(TypedDict):
    question: str
    messages: Annotated[Sequence[BaseMessage], operator.add]
    search_count: int
    final_report: str


def make_research_agent():
    # ── Tools ───────────────────────────────────────────────────
    tools = [
        {
            "name": "search",
            "description": "Search the internet for information on a topic",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "get_page_content",
            "description": "Get the full content of a specific URL",
            "input_schema": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "URL to fetch"}
                },
                "required": ["url"]
            }
        }
    ]

    def search(query: str) -> str:
        # Simulated — replace with Tavily: tavily_client.search(query)
        return f"""Search results for "{query}":
1. [Article] Key findings about {query}: ...
2. [Paper] Research on {query} shows that...
3. [News] Recent developments in {query}..."""

    def get_page_content(url: str) -> str:
        return f"Content from {url}: [Detailed article content would appear here]"

    tool_functions = {"search": search, "get_page_content": get_page_content}

    llm = ChatAnthropic(model="claude-sonnet-4-6").bind_tools(tools)
    writer_llm = ChatAnthropic(model="claude-sonnet-4-6")

    # ── Nodes ───────────────────────────────────────────────────
    def researcher_node(state: ResearchState) -> dict:
        """LLM decides what to search for."""
        # First call: give the question; subsequent calls: give accumulated results
        if not state["messages"]:
            messages = [HumanMessage(
                content=f"Research this question thoroughly: {state['question']}\n"
                        f"Use search to find relevant information. Make at least 2-3 searches."
            )]
        else:
            messages = list(state["messages"])

        response = llm.invoke(messages)
        return {
            "messages": [response] if not state["messages"] else [response],
        }

    def tool_executor_node(state: ResearchState) -> dict:
        """Execute all tool calls from the last message."""
        last_message = state["messages"][-1]
        results = []

        for tool_call in last_message.tool_calls:
            fn = tool_functions.get(tool_call["name"])
            result = fn(**tool_call["args"]) if fn else "Tool not found"
            results.append(ToolMessage(
                content=str(result),
                tool_call_id=tool_call["id"]
            ))

        return {"messages": results, "search_count": state["search_count"] + 1}

    def synthesizer_node(state: ResearchState) -> dict:
        """Write the final research report."""
        # Gather all search results from tool messages
        research_data = []
        for msg in state["messages"]:
            if isinstance(msg, ToolMessage):
                research_data.append(msg.content)

        synthesis_prompt = f"""Based on the following research data, write a comprehensive
report answering: "{state['question']}"

Research Data:
{chr(10).join(research_data)}

Write a clear, structured report with:
- Executive summary (2-3 sentences)
- Key findings (bullet points)
- Conclusion

Be factual and cite which searches provided which information."""

        response = writer_llm.invoke([HumanMessage(content=synthesis_prompt)])
        return {"final_report": response.content}

    # ── Routing ─────────────────────────────────────────────────
    def route_after_research(state: ResearchState) -> str:
        last_message = state["messages"][-1]

        # If model called tools, execute them
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"

        # If we've done enough searches, synthesize
        if state["search_count"] >= 3:
            return "synthesize"

        # Otherwise, prompt for more research (shouldn't happen often)
        return "synthesize"

    # ── Build Graph ─────────────────────────────────────────────
    graph = StateGraph(ResearchState)
    graph.add_node("researcher", researcher_node)
    graph.add_node("tools", tool_executor_node)
    graph.add_node("synthesizer", synthesizer_node)

    graph.set_entry_point("researcher")
    graph.add_conditional_edges(
        "researcher",
        route_after_research,
        {"tools": "tools", "synthesize": "synthesizer"}
    )
    graph.add_edge("tools", "researcher")
    graph.add_edge("synthesizer", END)

    return graph.compile()


# ═════════════════════════════════════════════════════════════
# EXAMPLE 2: Code Review Agent (Reflection Pattern)
# Generates code, reviews it, improves it — iteratively
# ═════════════════════════════════════════════════════════════

class CodeState(TypedDict):
    task: str
    code: str
    review: str
    iteration: int
    max_iterations: int
    approved: bool
    history: Annotated[list[str], operator.add]


def make_code_review_agent():
    llm = ChatAnthropic(model="claude-sonnet-4-6")

    def generator_node(state: CodeState) -> dict:
        """Generate or improve code based on the task and previous review."""
        if state["iteration"] == 0:
            prompt = f"""Write clean, production-quality Python code for:

Task: {state["task"]}

Requirements:
- Add type hints
- Handle edge cases
- Include docstring
- No print statements (use return values)

Return ONLY the code, no explanation."""
        else:
            prompt = f"""Improve this Python code based on the review.

Task: {state["task"]}

Current code:
```python
{state["code"]}
```

Review feedback:
{state["review"]}

Return ONLY the improved code, no explanation."""

        response = llm.invoke([HumanMessage(content=prompt)])
        new_code = response.content.strip()
        # Strip markdown code blocks if present
        if new_code.startswith("```python"):
            new_code = new_code[9:]
        if new_code.startswith("```"):
            new_code = new_code[3:]
        if new_code.endswith("```"):
            new_code = new_code[:-3]

        return {
            "code": new_code.strip(),
            "iteration": state["iteration"] + 1,
            "history": [f"--- Iteration {state['iteration'] + 1} code generated ---"]
        }

    def reviewer_node(state: CodeState) -> dict:
        """Review the generated code and decide if it's good enough."""
        prompt = f"""You are a senior Python engineer doing a code review.

Task the code should solve: {state["task"]}

Code to review:
```python
{state["code"]}
```

Review this code for:
1. Correctness — does it solve the task?
2. Edge cases — are they handled?
3. Code quality — is it clean and readable?
4. Type hints — are they present?
5. Error handling — is it appropriate?

At the end, write either:
VERDICT: APPROVED (if the code is good enough)
VERDICT: NEEDS_IMPROVEMENT (if changes are needed)

If NEEDS_IMPROVEMENT, list the specific improvements needed."""

        response = llm.invoke([HumanMessage(content=prompt)])
        review_text = response.content
        approved = "VERDICT: APPROVED" in review_text

        return {
            "review": review_text,
            "approved": approved,
            "history": [f"Review iteration {state['iteration']}: {'APPROVED' if approved else 'NEEDS_IMPROVEMENT'}"]
        }

    def should_continue_review(state: CodeState) -> str:
        """Decide: improve more or finish?"""
        if state["approved"]:
            return END
        if state["iteration"] >= state["max_iterations"]:
            return END  # stop even if not approved (hit max iterations)
        return "generator"

    # Build graph
    graph = StateGraph(CodeState)
    graph.add_node("generator", generator_node)
    graph.add_node("reviewer", reviewer_node)

    graph.set_entry_point("generator")
    graph.add_edge("generator", "reviewer")
    graph.add_conditional_edges("reviewer", should_continue_review, {
        "generator": "generator",
        END: END
    })

    return graph.compile()


# ═════════════════════════════════════════════════════════════
# MAIN — Run both agents
# ═════════════════════════════════════════════════════════════

def main():
    # ── Research Agent ───────────────────────────────────────────
    print("=" * 60)
    print("RESEARCH AGENT")
    print("=" * 60)

    research_agent = make_research_agent()
    research_result = research_agent.invoke({
        "question": "What are the main benefits and risks of using AI agents in enterprise software?",
        "messages": [],
        "search_count": 0,
        "final_report": ""
    })
    print("\nFINAL RESEARCH REPORT:")
    print(research_result["final_report"])

    # ── Code Review Agent ─────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CODE REVIEW AGENT (Reflection Pattern)")
    print("=" * 60)

    code_agent = make_code_review_agent()
    code_result = code_agent.invoke({
        "task": "Write a function that finds the top N most frequent words in a text string",
        "code": "",
        "review": "",
        "iteration": 0,
        "max_iterations": 3,
        "approved": False,
        "history": []
    })

    print("\nFINAL CODE:")
    print("```python")
    print(code_result["code"])
    print("```")
    print(f"\nApproved: {code_result['approved']}")
    print(f"Iterations: {code_result['iteration']}")
    print("\nHistory:")
    for entry in code_result["history"]:
        print(f"  {entry}")


if __name__ == "__main__":
    main()
