# Module 6 — Interview Prep: Common Questions and Answers

This module compiles every important question you might face in an AI engineer interview, with model answers. Read these, then practice explaining them *out loud*.

---

## Category 1: LLM Fundamentals

**Q: What is a large language model and how does it work?**
> An LLM is a neural network trained to predict the next token in a sequence, trained on vast amounts of text data. The Transformer architecture, with its self-attention mechanism, allows it to model relationships between tokens at any distance in the sequence. At massive scale — billions of parameters — this simple "predict the next word" objective produces a system that can reason, write code, and follow complex instructions.

**Q: What is a token? What is the context window?**
> A token is the atomic unit an LLM processes — roughly 3/4 of a word on average (e.g., "unbelievable" → 3 tokens). The context window is the maximum number of tokens the model can process in a single call — it's the model's working memory. Everything the model "sees" must fit in this window. Longer context = slower inference and higher cost.

**Q: What is temperature and when would you set it to 0?**
> Temperature controls the randomness of the model's output. At temperature 0, the model always picks the most probable next token — deterministic, consistent output. At temperature 1, outputs are more varied and creative. Set temperature to 0 for: code generation, data extraction, agent reasoning (consistency matters). Set higher for: creative writing, brainstorming, varied suggestions.

**Q: What is hallucination and how do you mitigate it?**
> Hallucination is when an LLM generates factually incorrect information with apparent confidence. Mitigations: (1) RAG — ground the model in real documents. (2) Prompt the model to say "I don't know" when uncertain. (3) Chain-of-thought — ask the model to show reasoning, making errors easier to catch. (4) Output validation — verify facts programmatically or with another LLM. (5) Reduce temperature for factual tasks.

**Q: What's the difference between fine-tuning and RAG?**
> Fine-tuning modifies the model's weights by training further on your data — it's expensive, can cause catastrophic forgetting, and requires retraining for updates. RAG keeps the model unchanged but augments its input with retrieved relevant documents at inference time — it's cheap, instantly updatable, and citable. Use RAG for most use cases; fine-tune when you need to change the model's behavior or writing style, not just its knowledge.

**Q: What is RLHF?**
> Reinforcement Learning from Human Feedback is a training technique where human raters evaluate model outputs, and the model is trained via reinforcement learning to maximize these ratings. RLHF is how base language models are turned into helpful assistants — it teaches the model to be helpful, harmless, and honest based on human preferences.

---

## Category 2: AI Agents

**Q: What is an AI agent?**
> An agent is an LLM system that uses tools and runs in a loop until a task is complete. Unlike a one-shot chatbot, an agent can plan multi-step tasks, call external tools (search, code execution, APIs), observe results, reason about what to do next, and iterate until it reaches a final answer or completes an action.

**Q: Explain the ReAct pattern.**
> ReAct (Reasoning + Acting) interleaves verbal reasoning with tool calls in a loop: Thought (plan what to do) → Action (call a tool) → Observation (process the result) → repeat. This explicit Thought step before each Action makes the reasoning transparent, helps the agent stay on track across many steps, and makes debugging possible by inspecting the full trace.

**Q: What are the components of an agent system?**
> Four components: (1) LLM — the reasoning engine that decides what to do. (2) Tools — functions the agent can call (search, code, DB, APIs). (3) Memory — short-term (context window) and long-term (external storage, vector DB). (4) Orchestrator — the loop logic, state management, and error handling code.

**Q: What is function calling / tool use?**
> Function calling is an LLM API feature where you define functions as JSON schemas, and the model outputs a structured call to invoke one — you execute the function and pass the result back. The model never runs code itself; your application does. This is more reliable than text-based tool invocation because the model outputs structured JSON rather than freeform text.

**Q: How do you prevent an agent from running forever?**
> Set a maximum step count and terminate if exceeded. Use loop detection — if the agent takes the same action with the same input twice, it's stuck. Set per-tool timeouts. Add budget limits (max API calls or max cost per session). Return a partial result with "I was unable to complete this task" rather than crashing.

**Q: What makes agents unreliable in production?**
> (1) Non-determinism — same input can produce different tool choices. (2) Error accumulation — early mistakes compound across steps. (3) Context management — long tasks can overflow the context window, losing earlier information. (4) Tool failures — agents may not recover gracefully from tool errors. (5) Prompt sensitivity — small prompt changes can dramatically affect behavior.

---

## Category 3: RAG

**Q: What is RAG and why is it used?**
> Retrieval-Augmented Generation retrieves relevant documents from a knowledge base and injects them into the LLM's prompt before generating a response. It's used because LLMs have training cutoffs, cannot access private data, and can hallucinate. RAG grounds responses in real documents, enables answers about private/recent data, and makes the knowledge base updatable without retraining.

**Q: Walk me through building a RAG pipeline.**
> (1) Load documents (PDF, Word, HTML). (2) Chunk: split into ~500-token pieces with 100-token overlap. (3) Embed: convert each chunk to a vector using an embedding model (OpenAI, sentence-transformers). (4) Store in a vector database (Chroma, Pinecone). At query time: (5) Embed the query. (6) Search for top-K similar chunks. (7) Format chunks into a prompt with "answer based only on this context." (8) Generate with LLM. (9) Return answer with source citations.

**Q: What is an embedding?**
> An embedding is a fixed-length vector of floating-point numbers representing the semantic meaning of text. Texts with similar meanings have similar (close) vectors. This allows semantic search: find documents by meaning rather than exact keyword matching, so "dog" and "canine" are close, even though the words are different.

**Q: What is chunking and what are the trade-offs?**
> Chunking splits documents into smaller pieces for embedding. Smaller chunks: more precise retrieval, but lose context around the answer. Larger chunks: preserve context, but may include irrelevant content. Overlap between chunks prevents losing information at boundaries. The right size depends on document structure — short Q&A sections need small chunks; long narrative text needs larger ones.

**Q: How does a vector database work?**
> A vector database stores embeddings and enables fast approximate nearest neighbor (ANN) search. The HNSW algorithm (used by most vector DBs) builds a multi-layer graph of vectors that enables O(log n) search. Given a query vector, it finds the k vectors with highest cosine similarity — these correspond to the most semantically relevant documents.

**Q: What advanced RAG techniques do you know?**
> (1) Hybrid search — combine dense (semantic) + sparse (BM25 keyword) search with RRF fusion. (2) Re-ranking — use a cross-encoder to re-rank top-20 candidates to get the true top-5. (3) HyDE — generate a hypothetical answer, embed it, use it for retrieval. (4) Query rewriting — use LLM to rewrite ambiguous queries. (5) Parent document retrieval — retrieve small chunks for precision, return parent documents for context. (6) Contextual compression — extract only the relevant sentences from each retrieved chunk.

---

## Category 4: LangGraph

**Q: What is LangGraph and why use it over a simple loop?**
> LangGraph is a framework for building stateful agent graphs. Agents are defined as nodes (steps) and edges (transitions) with a shared typed state. Unlike a plain while-loop, it provides: conditional branching, cycles, human-in-the-loop interrupts, built-in checkpointing for persistence across sessions, and native parallel execution. It makes complex agent logic maintainable and debuggable.

**Q: What is the "state" in LangGraph?**
> State is a TypedDict shared across all graph nodes. Each node reads from it and returns a partial update. Reducers (like operator.add) control how updates are merged. The orchestrator handles merging — you never overwrite state directly. This separation keeps nodes focused and testable.

**Q: How does human-in-the-loop work in LangGraph?**
> Use `interrupt_before=["node_name"]` when compiling the graph and a checkpointer (like MemorySaver). The graph pauses before that node, saves state to the checkpointer. Your application presents the current state to a human for review or modification. The human approves, and you resume with `app.invoke(None, config)` using the same thread_id — the graph picks up from where it paused.

---

## Category 5: MCP

**Q: What is MCP?**
> MCP (Model Context Protocol) is an open standard by Anthropic for connecting AI models to external tools and data sources. It solves the M×N integration problem — instead of each AI app building custom integrations for every tool, MCP defines a universal protocol. Any MCP server (tools provider) can plug into any MCP-compatible client, like USB for AI.

**Q: When would you build a custom MCP server vs. use function calling?**
> Build an MCP server when: (1) the tool should be reusable across multiple apps or team members, (2) you're exposing company infrastructure to Claude Desktop without embedding credentials in app code, (3) the server has complex stateful logic. Use function calling for app-specific, tightly coupled logic that doesn't need to be shared.

---

## Category 6: System Design

**Q: Design a customer support AI agent for an e-commerce platform.**

Good answer structure:
1. **Components**: Claude as LLM, order DB tool, product catalog search (RAG), ticket creation tool, human escalation tool
2. **Architecture**: User → API Gateway → Agent → Tools (order lookup, product search, ticket system, escalation)
3. **RAG**: Embed product docs, FAQs, return policies; retrieval at query time
4. **Guardrails**: Don't process refunds > $500 without human approval; max 5 agent steps; fallback to human if confidence low
5. **Evaluation**: RAGAS on FAQ Q&A, task completion rate for order lookups, escalation rate as health metric

**Q: How would you scale a RAG system to 10 million documents?**
> (1) Managed vector DB (Pinecone, Weaviate) with distributed ANN indexing. (2) Async batch ingestion pipeline (Kafka + workers) for indexing. (3) Re-ranking to keep retrieval quality despite scale. (4) Sharding by category/date for filtered search. (5) Caching popular queries. (6) CDN for embedding model inference. (7) Monitor recall quality at scale — approximate search degrades.

---

## Category 7: Trade-offs

**Q: RAG vs fine-tuning vs prompt engineering — when to use each?**
> Prompt engineering first — it's free and often sufficient for behavior changes. RAG for knowledge gaps (private data, recent events, large knowledge bases). Fine-tuning only for: style/format changes the model won't learn from prompts, strong domain-specific reasoning, or latency reduction (smaller fine-tuned model can outperform larger base model). Never fine-tune as a first resort.

**Q: When is an agent overkill?**
> When a simpler approach works. Use a single LLM call for: straightforward Q&A, classification, summarization, generation. Agents add latency, cost, and complexity. Ask: does this task genuinely require multiple steps, tool access, or iterative reasoning? If yes, consider an agent. If no, use the simplest approach that works.

---

## Final Tips

1. **STAR format**: For behavioral/design questions, use Situation → Task → Action → Result
2. **Think out loud**: Interviewers want to see your reasoning process, not just the answer
3. **Acknowledge trade-offs**: Every architectural decision has trade-offs; name them proactively
4. **Ask clarifying questions**: For system design, ask about scale, latency requirements, and budget before designing
5. **Show enthusiasm**: This field moves fast; mention papers or tools you've been following
