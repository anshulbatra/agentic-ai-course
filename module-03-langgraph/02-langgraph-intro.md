# Module 3 — Lesson 2: LangGraph Introduction

## What is LangGraph?

LangGraph is a library (built on top of LangChain) for building **stateful, multi-step agents** as graphs.

The key idea: instead of a linear chain (A → B → C), LangGraph lets you define:
- **Nodes**: steps (LLM calls, tool executions, logic)
- **Edges**: transitions between steps (including conditional branches and loops)
- **State**: a shared data structure that persists across all nodes

This makes it possible to build agents that:
- Loop back to earlier steps based on conditions
- Pause and wait for human input
- Branch into different paths based on the LLM's decision
- Maintain complex state across many steps

---

## Why LangGraph Over Plain Loops?

A plain while-loop agent works fine for simple cases. LangGraph shines when you need:

| Feature | Plain Loop | LangGraph |
|---|---|---|
| Branching logic | Messy if/else | Clean conditional edges |
| Human-in-the-loop | Hard to add | Built-in interrupt mechanism |
| Persistence (resume after crash) | DIY | Built-in checkpointing |
| Parallel execution | Complex threading | Native parallel nodes |
| Debugging and visualization | Manual logging | Built-in graph visualization |
| Complex state management | DIY dict | Typed state schema |

---

## Core Concepts

### State
A TypedDict (or Pydantic model) that holds all data flowing through the graph.
Every node reads from and writes to this state.

```python
from typing import TypedDict, Annotated
import operator

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]  # each node appends, never overwrites
    current_step: str
    tool_results: list
    final_answer: str
```

### Nodes
Python functions that take state as input and return a partial state update:

```python
def call_llm(state: AgentState) -> dict:
    # Read from state
    messages = state["messages"]

    # Do something (call LLM)
    response = llm.invoke(messages)

    # Return ONLY the fields you're updating (not the full state)
    return {"messages": [response], "current_step": "llm_called"}
```

### Edges
Connections between nodes. Three types:
1. **Normal edge**: always go A → B
2. **Conditional edge**: go to A, B, or C based on a condition
3. **END**: terminate the graph

---

## Building a Simple Agent with LangGraph

```python
# pip install langgraph langchain-anthropic
from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage
from typing import TypedDict, Annotated, Sequence
import operator
import json

# ── 1. Define state ─────────────────────────────────────────────
class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], operator.add]

# ── 2. Define tools ─────────────────────────────────────────────
tools = [
    {
        "name": "search",
        "description": "Search the web for information",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"]
        }
    }
]

def search(query: str) -> str:
    return f"Results for '{query}': [simulated web search results]"

tool_functions = {"search": search}

llm = ChatAnthropic(model="claude-sonnet-4-6").bind_tools(tools)

# ── 3. Define nodes ─────────────────────────────────────────────
def agent_node(state: AgentState) -> dict:
    """Call the LLM with current messages."""
    response = llm.invoke(state["messages"])
    return {"messages": [response]}

def tool_node(state: AgentState) -> dict:
    """Execute tool calls from the last message."""
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_input = tool_call["args"]

        fn = tool_functions.get(tool_name)
        result = fn(**tool_input) if fn else f"Unknown tool: {tool_name}"

        tool_results.append(
            ToolMessage(content=str(result), tool_call_id=tool_call["id"])
        )

    return {"messages": tool_results}

# ── 4. Define routing ────────────────────────────────────────────
def should_continue(state: AgentState) -> str:
    """Decide: call tools or finish?"""
    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tools"
    return END

# ── 5. Build the graph ───────────────────────────────────────────
graph = StateGraph(AgentState)

# Add nodes
graph.add_node("agent", agent_node)
graph.add_node("tools", tool_node)

# Set entry point
graph.set_entry_point("agent")

# Add edges
graph.add_conditional_edges(
    "agent",          # from this node
    should_continue,  # run this function to decide
    {
        "tools": "tools",  # if returns "tools" → go to tools node
        END: END,          # if returns END → terminate
    }
)
graph.add_edge("tools", "agent")  # after tools → always back to agent

# Compile
app = graph.compile()

# ── 6. Run it ────────────────────────────────────────────────────
result = app.invoke({
    "messages": [HumanMessage(content="What are the latest developments in quantum computing?")]
})

print(result["messages"][-1].content)
```

---

## Visualizing the Graph

```python
# Print ASCII visualization
print(app.get_graph().draw_ascii())

# Or get Mermaid diagram (paste into mermaid.live)
print(app.get_graph().draw_mermaid())
```

The above agent looks like:
```
[START] → [agent] → (should_continue?) → [tools] → [agent] → ... → [END]
                  ↘                                                 ↗
                   ──────────────────────────────────────────────────
```

---

## Checkpointing — Pause and Resume

One of LangGraph's killer features: you can pause a graph mid-execution and resume it later. This enables:
- Human-in-the-loop review
- Long-running tasks that span hours/days
- Recovery from crashes

```python
from langgraph.checkpoint.memory import MemorySaver

# In-memory checkpointer (use SqliteSaver or PostgresSaver for production)
checkpointer = MemorySaver()
app = graph.compile(checkpointer=checkpointer)

# Run with a thread_id to track this conversation
config = {"configurable": {"thread_id": "user-123-session-1"}}
result = app.invoke({"messages": [HumanMessage("What's the weather?")]}, config=config)

# Later, continue the same conversation
result2 = app.invoke(
    {"messages": [HumanMessage("And in Tokyo?")]},
    config=config  # same thread_id → resumes from checkpoint
)
```

---

## Human-in-the-Loop

```python
from langgraph.graph import interrupt_before

# Add a "human_review" node that pauses for approval
def human_review(state: AgentState) -> dict:
    # This node pauses — the human sees the state and can modify it
    return state

graph.add_node("human_review", human_review)

# Compile with interrupt BEFORE human_review node
app = graph.compile(
    checkpointer=MemorySaver(),
    interrupt_before=["human_review"]  # pause here and wait
)

# First run: pauses at human_review
result = app.invoke(input, config)
# → returns with state up to the pause point

# Human reviews and approves...
# Resume:
result = app.invoke(None, config)  # None input = resume from checkpoint
```

---

## Interview Tips

**Q: What is LangGraph and how does it differ from a simple agent loop?**
> LangGraph is a graph-based framework for building stateful agents. Unlike a simple while-loop, it defines agents as nodes (steps) and edges (transitions) in a graph, with a shared typed state. This enables conditional branching, cycles, human-in-the-loop interrupts, built-in checkpointing for persistence, and parallel execution — things that are messy to implement correctly in a plain loop.

**Q: What is the "state" in LangGraph?**
> State is a shared TypedDict that persists across all nodes in the graph. Each node reads from it and returns a partial update. The graph handles merging updates (using reducers like `operator.add` for lists). This separation of concerns — each node only knows what it needs — makes agents composable and testable.

**Q: How does human-in-the-loop work in LangGraph?**
> LangGraph's `interrupt_before` or `interrupt_after` parameters cause the graph to pause at specified nodes, saving the full state to a checkpointer. The application can read the current state, present it to a human for review or modification, then resume execution with `app.invoke(None, config)`. The thread_id in config tracks which conversation to resume.
