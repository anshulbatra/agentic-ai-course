# Module 5 — Lesson 1: Multi-Agent Systems

## What is a Multi-Agent System?

A multi-agent system is a collection of AI agents that collaborate to complete tasks that would be too complex, too long, or too specialized for a single agent.

Each agent is specialized for a specific role, and they communicate by passing messages, artifacts, or task results to each other.

---

## Why Multi-Agent?

### Single Agent Limitations

| Limitation | Problem |
|---|---|
| Context window | A 100k-token task needs to be broken up |
| Quality | Specialist > generalist for complex domains |
| Parallelism | Single agent is sequential |
| Reliability | If one monolithic agent fails, everything fails |
| Cost | Sending everything to one big model is expensive |

### Multi-Agent Benefits

- **Specialization**: A code-writing agent + a code-reviewing agent beats one agent doing both
- **Parallelism**: Multiple agents work simultaneously, reducing latency
- **Scale**: Tasks can be decomposed indefinitely
- **Resilience**: Agents can retry, restart, or be replaced independently

---

## Multi-Agent Architectures

### 1. Orchestrator-Subagent Pattern

The most common architecture. One "orchestrator" agent plans and delegates; multiple "subagent" agents execute specialized tasks.

```
User Request
    │
    ▼
┌─────────────────────────────────────┐
│        ORCHESTRATOR AGENT           │
│  (plans, delegates, synthesizes)    │
└──────┬──────────┬──────────┬────────┘
       │          │          │
       ▼          ▼          ▼
  ┌─────────┐ ┌─────────┐ ┌─────────┐
  │Research │ │  Code   │ │ Writer  │
  │ Agent   │ │  Agent  │ │  Agent  │
  └─────────┘ └─────────┘ └─────────┘
       │          │          │
       └──────────┴──────────┘
                  │
                  ▼
         SYNTHESIZED RESULT
```

Example: "Write a blog post about using RAG in production"
- Orchestrator: Plan the post, delegate tasks
- Research agent: Find recent papers and benchmarks
- Code agent: Write code examples
- Writer agent: Combine everything into prose

### 2. Peer-to-Peer (Decentralized)

Agents can contact each other directly based on capabilities:

```
Agent A ◄──────────────── Agent B
   ↑                          ↓
   └──────── Agent C ──────────┘
```

Harder to debug, but more flexible. Good for open-ended tasks.

### 3. Pipeline (Sequential)

Output of each agent feeds into the next. Like an assembly line:

```
Data Collection → Analysis → Writing → Editing → Publishing
     Agent 1      Agent 2    Agent 3   Agent 4    Agent 5
```

Great for well-defined, linear workflows.

### 4. Competitive (Judge + Generator)

Multiple agents generate solutions, a judge picks the best:

```
Generator A ──┐
Generator B ──┼──► Judge Agent ──► Best Solution
Generator C ──┘
```

Used when you need high-quality output and can afford the extra cost.

---

## Implementing an Orchestrator-Subagent System

```python
import anthropic
from typing import Any
import json

client = anthropic.Anthropic()

# ── Subagents ────────────────────────────────────────────────

def research_agent(topic: str) -> str:
    """Specialized agent for research tasks."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",  # cheaper for specialized tasks
        max_tokens=1024,
        system="You are a research specialist. Find key facts, statistics, and insights.",
        messages=[{"role": "user", "content": f"Research this topic thoroughly: {topic}"}]
    )
    return response.content[0].text

def code_agent(task: str) -> str:
    """Specialized agent for code writing."""
    response = client.messages.create(
        model="claude-sonnet-4-6",  # better model for code quality
        max_tokens=2048,
        system="You are a senior software engineer. Write clean, documented code.",
        messages=[{"role": "user", "content": task}]
    )
    return response.content[0].text

def writing_agent(brief: str) -> str:
    """Specialized agent for content writing."""
    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=2048,
        system="You are a technical writer. Write clear, engaging content.",
        messages=[{"role": "user", "content": brief}]
    )
    return response.content[0].text

# ── Orchestrator ─────────────────────────────────────────────

ORCHESTRATOR_TOOLS = [
    {
        "name": "delegate_research",
        "description": "Delegate a research task to the research specialist agent",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "What to research"}
            },
            "required": ["topic"]
        }
    },
    {
        "name": "delegate_coding",
        "description": "Delegate a coding task to the software engineer agent",
        "input_schema": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "Coding task description"}
            },
            "required": ["task"]
        }
    },
    {
        "name": "delegate_writing",
        "description": "Delegate a writing task to the content writer agent",
        "input_schema": {
            "type": "object",
            "properties": {
                "brief": {"type": "string", "description": "Writing brief with all context"}
            },
            "required": ["brief"]
        }
    }
]

AGENT_FUNCTIONS = {
    "delegate_research": lambda topic: research_agent(topic),
    "delegate_coding": lambda task: code_agent(task),
    "delegate_writing": lambda brief: writing_agent(brief),
}

def orchestrator(user_request: str) -> str:
    """Orchestrator that plans and delegates to specialized subagents."""
    messages = [{"role": "user", "content": user_request}]
    system = """You are an orchestrator. Break complex tasks into specialized subtasks 
and delegate them to the right specialist agent. 
Research: facts, data, background
Coding: code examples, implementations  
Writing: prose, reports, summaries

After all delegations, synthesize the results into a cohesive final answer."""

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",  # use best model for orchestration
            max_tokens=2048,
            system=system,
            tools=ORCHESTRATOR_TOOLS,
            messages=messages
        )

        if response.stop_reason == "end_turn":
            return response.content[0].text

        elif response.stop_reason == "tool_use":
            messages.append({"role": "assistant", "content": response.content})
            tool_results = []

            for block in response.content:
                if block.type == "tool_use":
                    print(f"[Orchestrator] Delegating to: {block.name}")
                    fn = AGENT_FUNCTIONS[block.name]
                    result = fn(**block.input)
                    print(f"[Orchestrator] Received result from {block.name}")

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result
                    })

            messages.append({"role": "user", "content": tool_results})
```

---

## Communication Between Agents

Agents communicate by passing **structured messages**. Design these carefully:

```python
from dataclasses import dataclass
from typing import Optional
from datetime import datetime
import uuid

@dataclass
class AgentMessage:
    id: str
    from_agent: str
    to_agent: str
    task_type: str
    payload: dict
    priority: int = 1           # 1=low, 3=high
    deadline: Optional[str] = None
    parent_task_id: Optional[str] = None  # for tracing

    @classmethod
    def create(cls, from_agent, to_agent, task_type, payload):
        return cls(
            id=str(uuid.uuid4()),
            from_agent=from_agent,
            to_agent=to_agent,
            task_type=task_type,
            payload=payload,
        )
```

---

## Parallelism with asyncio

Run independent subagent tasks in parallel:

```python
import asyncio

async def research_agent_async(topic: str) -> str:
    # async version of research_agent
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, research_agent, topic)

async def parallel_orchestrator(request: str) -> dict:
    """Run multiple subagents in parallel."""
    # All three run simultaneously
    research, code, writing = await asyncio.gather(
        research_agent_async("RAG in production systems"),
        research_agent_async("vector database benchmarks"),
        research_agent_async("LLM performance metrics"),
    )

    return {
        "research": research,
        "benchmarks": code,
        "metrics": writing,
    }

# This takes max(t1, t2, t3) time instead of t1 + t2 + t3
results = asyncio.run(parallel_orchestrator("Tell me about production RAG systems"))
```

---

## Common Failure Modes in Multi-Agent Systems

| Problem | Cause | Fix |
|---|---|---|
| Circular delegation | Agents calling each other infinitely | Add cycle detection, max depth |
| Context loss | Subagent doesn't have enough info | Pass full context in task handoff |
| Inconsistent outputs | Different agents use different assumptions | Shared system prompts, style guides |
| Cost explosion | Too many agents called unnecessarily | Audit delegation patterns, add guards |
| Debugging nightmare | Can't trace what happened | Structured logging with trace IDs |

---

## Interview Tips

**Q: What is an orchestrator-subagent pattern?**
> One orchestrator agent is responsible for planning, task decomposition, and delegation. Specialized subagents handle specific tasks (research, coding, writing). The orchestrator synthesizes results. This mirrors how human teams work: a manager delegates to specialists, then combines their work. It improves quality through specialization and enables parallelism.

**Q: How do you prevent runaway costs in a multi-agent system?**
> (1) Use cheaper/faster models for subagents — only the orchestrator needs the best model. (2) Set maximum step and delegation limits. (3) Implement circuit breakers that stop if costs exceed a threshold. (4) Monitor and alert on cost per request. (5) Design tasks to avoid unnecessary agent calls — sometimes a single well-prompted agent is better than five specialized ones.

**Q: How do you debug a multi-agent system?**
> Use structured logging with a shared trace ID that flows through all agents. Log every task handoff: from_agent, to_agent, task, result. Build a timeline visualization from logs. Use deterministic test seeds for reproducibility. Start debugging at the orchestrator level (was the plan correct?), then drill into specific subagents.
