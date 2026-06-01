# Agentic AI Course — Beginner to Advanced

A structured, hands-on course to take you from zero to confident in building production-grade agentic AI systems, fully aligned with what's tested in AI engineer interviews.

---

## Who This Is For

- Beginners who understand basic Python but are new to AI/ML
- Developers who've used ChatGPT but never built AI systems
- Anyone preparing for AI engineer or ML engineer interviews

---

## Learning Path

```
Module 0  → Foundations (LLMs, Tokens, Prompt Engineering, API calls)
Module 1  → AI Agents (What they are, ReAct, Tool Use, Building one)
Module 2  → RAG Pipelines (Embeddings, Vector DBs, Retrieval, Advanced RAG)
Module 3  → LangGraph (LangChain basics, Graphs, State, Agentic workflows)
Module 4  → MCP — Model Context Protocol (Architecture, Servers, Clients)
Module 5  → Advanced Topics (Multi-agent, Memory, Evaluation, Production)
Module 6  → Interview Prep (Q&A, System Design, Coding Challenges)
```

---

## Course Structure

```
agentic-ai-course/
├── README.md                          ← You are here
│
├── module-00-foundations/
│   ├── 01-what-is-ai-and-llms.md
│   ├── 02-prompt-engineering.md
│   └── 03-api-basics.py
│
├── module-01-agents/
│   ├── 01-what-is-an-agent.md
│   ├── 02-react-pattern.md
│   ├── 03-tool-use-and-function-calling.md
│   └── 04-building-first-agent.py
│
├── module-02-rag/
│   ├── 01-what-is-rag.md
│   ├── 02-embeddings-and-vector-dbs.md
│   ├── 03-basic-rag-pipeline.py
│   └── 04-advanced-rag.md
│
├── module-03-langgraph/
│   ├── 01-langchain-basics.md
│   ├── 02-langgraph-intro.md
│   ├── 03-state-and-graphs.py
│   └── 04-agentic-workflows.py
│
├── module-04-mcp/
│   ├── 01-what-is-mcp.md
│   ├── 02-mcp-architecture.md
│   └── 03-building-mcp-server.py
│
├── module-05-advanced/
│   ├── 01-multi-agent-systems.md
│   ├── 02-memory-systems.md
│   ├── 03-evaluation.md
│   └── 04-production-best-practices.md
│
└── module-06-interview-prep/
    ├── 01-common-questions-and-answers.md
    ├── 02-system-design.md
    └── 03-coding-challenges.py
```

---

## Prerequisites

- Python 3.10+
- pip / conda for package management
- An Anthropic API key (for Claude examples) or OpenAI API key

Install core dependencies:
```bash
pip install anthropic openai langchain langgraph chromadb sentence-transformers tiktoken
```

---

## Key Concepts Map

| Concept | Where to learn | Interview weight |
|---|---|---|
| LLMs, Tokens, Context window | Module 0 | High |
| Prompt engineering | Module 0 | High |
| Function calling / Tool use | Module 1 | Very High |
| ReAct pattern | Module 1 | High |
| RAG pipeline | Module 2 | Very High |
| Embeddings + Vector DBs | Module 2 | Very High |
| LangGraph state machines | Module 3 | High |
| MCP protocol | Module 4 | Medium |
| Multi-agent orchestration | Module 5 | High |
| Agent memory | Module 5 | High |
| Evaluation & evals | Module 5 | Medium |
| Production cost/latency | Module 5 | Medium |

---

## How to Use This Course

1. Read each `.md` file for concepts and theory
2. Run each `.py` file hands-on — modify the code to experiment
3. Each module ends with **Interview Tips** — don't skip them
4. Module 6 is a complete interview simulation — do it last

---

> Tip: Don't rush. A solid understanding of Module 0–2 will get you 70% of the way in most AI engineer interviews.
