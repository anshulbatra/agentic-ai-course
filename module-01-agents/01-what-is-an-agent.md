# Module 1 — Lesson 1: What is an AI Agent?

## The Core Idea

A plain LLM call is a **one-shot transaction**: you send a prompt, you get a response, done. The model has no memory of what happened before and cannot take any action in the world.

An **AI agent** is different. An agent is a system where an LLM:
1. **Perceives** its environment (reads inputs, tool outputs, memory)
2. **Reasons** about what to do
3. **Acts** (calls tools, writes to memory, generates text)
4. **Observes** the result
5. **Repeats** — looping until the task is complete

> **Simple definition**: An agent is an LLM that can *use tools* and *run in a loop* until it finishes a task.

---

## Agent vs Chatbot — What's the Difference?

| Chatbot | Agent |
|---|---|
| One question → one answer | Multi-step task execution |
| No tools | Can call APIs, search web, write files |
| Stateless between messages | Maintains state across steps |
| Human drives the interaction | Agent drives itself to completion |
| Example: ChatGPT basic | Example: "Research this topic and write a report" |

---

## The Agent Loop

This is the fundamental execution pattern every agent follows:

```
┌─────────────────────────────────────────────┐
│                  AGENT LOOP                 │
│                                             │
│  ┌──────────┐     ┌──────────┐              │
│  │  INPUT   │────▶│   LLM    │              │
│  │ (task +  │     │ (reason) │              │
│  │ history) │     └────┬─────┘              │
│  └──────────┘          │                   │
│                        ▼                   │
│                  ┌─────────────┐           │
│                  │ Tool call?  │           │
│                  └──────┬──────┘           │
│                  Yes ───┘    No ───▶ DONE  │
│                  │                         │
│                  ▼                         │
│           ┌──────────────┐                 │
│           │  Execute     │                 │
│           │  Tool        │                 │
│           └──────┬───────┘                 │
│                  │                         │
│           Add result to history            │
│                  │                         │
│                  └──────────────────────▶ (back to top)
└─────────────────────────────────────────────┘
```

The loop terminates when:
- The LLM decides the task is complete and returns a final answer
- A maximum number of steps is reached (safety limit)
- An error occurs that can't be recovered from

---

## What are Tools?

Tools are **functions that the agent can call**. They give the agent the ability to interact with the real world.

Common tools:
| Tool | What it does |
|---|---|
| `web_search(query)` | Search the internet |
| `read_file(path)` | Read a local file |
| `write_file(path, content)` | Write to a file |
| `run_code(code)` | Execute Python code |
| `query_database(sql)` | Run a SQL query |
| `send_email(to, subject, body)` | Send an email |
| `call_api(url, params)` | Make an HTTP request |
| `get_current_time()` | Get today's date/time |

You define these tools and the agent decides *which ones to call and when*.

---

## Types of Agents

### 1. ReAct Agent (Reason + Act)
The most common pattern. The agent alternates between reasoning and acting. Covered in depth in Lesson 2.

### 2. Plan-and-Execute Agent
- First phase: Create a full plan of steps
- Second phase: Execute each step
- Good for complex tasks where upfront planning helps

### 3. Tool-Calling Agent (Modern Standard)
Modern LLMs natively support "function calling" — the model outputs a structured tool call instead of freeform text. The application executes the function and passes the result back. This is now the industry standard.

### 4. Reflection Agent
After producing an output, the agent calls itself again to review and improve it. Example: Write code → test it → fix bugs → test again.

### 5. Multi-Agent System
Multiple specialized agents working together, orchestrated by a "manager" agent. Covered in Module 5.

---

## The Agent's Building Blocks

Every agent system has these components:

```
┌─────────────────────────────────────────────┐
│                AGENT SYSTEM                 │
│                                             │
│  ┌─────────────┐    ┌──────────────────┐    │
│  │    MODEL    │    │      TOOLS       │    │
│  │  (Claude,  │    │ (search, code,   │    │
│  │   GPT-4)   │    │  DB, APIs...)    │    │
│  └─────────────┘    └──────────────────┘    │
│                                             │
│  ┌─────────────┐    ┌──────────────────┐    │
│  │   MEMORY    │    │   ORCHESTRATOR   │    │
│  │ (context,  │    │ (the loop, state │    │
│  │  vector DB)│    │  management)     │    │
│  └─────────────┘    └──────────────────┘    │
└─────────────────────────────────────────────┘
```

- **Model**: The LLM that does the reasoning
- **Tools**: Functions the agent can call
- **Memory**: Short-term (context window) + long-term (external storage)
- **Orchestrator**: The code that runs the loop and manages state

---

## A Concrete Example: Research Agent

Task: "Who is the current CEO of Apple and what did they last say about AI?"

Agent's internal monologue:
```
Step 1 — Thought: I need to find the current Apple CEO.
Step 1 — Action: web_search("current Apple CEO 2024")
Step 1 — Observation: "Tim Cook is the CEO of Apple Inc."

Step 2 — Thought: Now I need their recent comments on AI.
Step 2 — Action: web_search("Tim Cook AI comments 2024")
Step 2 — Observation: [search results with quotes]

Step 3 — Thought: I have enough information to answer.
Step 3 — Final Answer: "Tim Cook is Apple's CEO. In [date], he said [quote] about AI."
```

This whole loop runs automatically. The user just sees the final answer.

---

## Why Agents Are Hard

Building a demo agent is easy. Building a *reliable* agent is hard:

| Challenge | Why it's hard |
|---|---|
| **Reliability** | Agents can get stuck in loops, hallucinate tool calls, or stop early |
| **Error handling** | Tools fail; agents need to recover gracefully |
| **Context management** | Long tasks overflow the context window |
| **Cost** | Multi-step loops mean multiple API calls = $$$ |
| **Latency** | Each tool call + LLM call adds seconds |
| **Security** | Agents with tools can do real damage (delete files, send emails) |
| **Evaluation** | Hard to test because behavior is non-deterministic |

---

## Interview Tips

**Q: What is an AI agent?**
> An AI agent is a system where an LLM is given tools and runs in a loop until a task is complete. Unlike a chatbot that answers one question at a time, an agent can plan, execute multi-step tasks, use external tools (search, code execution, APIs), and reason about its own progress.

**Q: What components make up an agent system?**
> Four components: (1) the LLM (the reasoning engine), (2) tools (functions the agent can invoke), (3) memory (short-term context + optional long-term storage), and (4) an orchestrator (the loop logic and state management).

**Q: How do you prevent an agent from running forever?**
> Set a maximum step limit. Track the number of loop iterations and terminate if exceeded. Also: set timeouts on individual tool calls, detect repeated actions (looping behavior), and implement circuit breakers for tool failures.

**Q: What's the difference between a ReAct agent and a plan-and-execute agent?**
> ReAct agents interleave reasoning and acting in each step — they decide what to do next based on what just happened. Plan-and-execute agents first generate a complete plan, then execute each step. ReAct is more adaptive; plan-and-execute is more predictable and better for tasks where upfront planning prevents wasted work.
