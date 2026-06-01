# Module 5 — Lesson 2: Agent Memory Systems

## The Memory Problem

LLMs are stateless — every API call starts fresh. For a conversation that spans 10 messages, you send all 10 messages every time. For a task that spans 100 steps, the context fills up.

Beyond the technical limit, there's a cognitive limit: humans don't remember everything in perfect detail. They remember *important* things, *recent* things, and *relevant* things.

Good agent memory systems mimic this.

---

## Four Types of Memory

### 1. Short-Term Memory (Working Memory)
**What**: The current context window — everything in the active conversation
**Capacity**: Limited by context window (100k-200k tokens)
**Persistence**: Gone when the conversation ends
**Access**: Instant — it's already in the context
**Use for**: Current task state, recent conversation history, tool results

### 2. Long-Term Memory (Semantic Memory)
**What**: Persistent facts, preferences, and knowledge stored externally
**Capacity**: Unlimited (database-backed)
**Persistence**: Permanent until deleted
**Access**: Must be retrieved (vector search or key lookup)
**Use for**: User preferences, learned facts, historical decisions

### 3. Episodic Memory (Episodic Memory)
**What**: Records of past interactions and their outcomes
**Capacity**: Unlimited (database-backed)
**Persistence**: Permanent, often time-stamped
**Access**: Retrieved by similarity or time
**Use for**: "Last time you asked about X, we decided Y", lessons learned

### 4. Procedural Memory
**What**: Stored workflows, prompts, and patterns that worked
**Capacity**: Fixed set of strategies
**Persistence**: Until updated
**Access**: Retrieved based on task type
**Use for**: "For customer support queries, always do X first"

---

## Short-Term Memory Strategies

### Problem: Context Overflow
After many turns, the conversation history grows too long.

### Solution 1: Rolling Window
Keep only the last N messages:
```python
def truncate_messages(messages: list, max_messages: int = 20) -> list:
    if len(messages) <= max_messages:
        return messages
    # Always keep the first message (system context)
    # Keep the last max_messages-1 messages
    return [messages[0]] + messages[-(max_messages-1):]
```

**Problem**: Loses older context that might still be relevant.

### Solution 2: Summarization
Summarize older messages and replace them:
```python
import anthropic

client = anthropic.Anthropic()

def summarize_history(messages: list, threshold: int = 10) -> list:
    """When history exceeds threshold, summarize the oldest half."""
    if len(messages) <= threshold:
        return messages

    # Split: old messages to summarize + recent messages to keep
    midpoint = len(messages) // 2
    old_messages = messages[:midpoint]
    recent_messages = messages[midpoint:]

    # Summarize old messages
    summary_prompt = "Summarize this conversation in 3-5 bullet points:\n\n"
    for msg in old_messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")[:500]  # truncate very long messages
        summary_prompt += f"{role}: {content}\n"

    summary_response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=256,
        messages=[{"role": "user", "content": summary_prompt}]
    )
    summary_text = summary_response.content[0].text

    # Replace old messages with summary
    summary_message = {
        "role": "user",
        "content": f"[Conversation summary so far]\n{summary_text}\n[End summary]"
    }

    return [summary_message] + recent_messages
```

### Solution 3: Semantic Compression
Use embeddings to find which past messages are most relevant to the current query, keep only those:
```python
def retrieve_relevant_history(
    current_query: str,
    full_history: list,
    embedding_model,
    top_k: int = 5
) -> list:
    """Return only the most relevant past messages for the current query."""
    if len(full_history) <= top_k:
        return full_history

    query_embedding = embedding_model.encode(current_query)
    scored = []
    for i, msg in enumerate(full_history):
        content = msg.get("content", "")
        msg_embedding = embedding_model.encode(content)
        score = cosine_similarity(query_embedding, msg_embedding)
        scored.append((score, i, msg))

    # Always keep the most recent 2 messages regardless
    recent = full_history[-2:]
    relevant = [msg for _, _, msg in sorted(scored, reverse=True)[:top_k-2]
                if msg not in recent]

    return relevant + recent
```

---

## Long-Term Memory with a Vector Database

```python
import chromadb
from sentence_transformers import SentenceTransformer
from datetime import datetime
import uuid

class AgentLongTermMemory:
    """Persistent memory that survives across sessions."""

    def __init__(self, agent_id: str):
        self.agent_id = agent_id
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path=f"./memory/{agent_id}")
        self.collection = self.client.get_or_create_collection(
            name="memories",
            metadata={"hnsw:space": "cosine"}
        )

    def remember(self, content: str, memory_type: str = "fact", importance: int = 1):
        """Store a new memory."""
        memory_id = str(uuid.uuid4())
        embedding = self.embedding_model.encode(content).tolist()

        self.collection.upsert(
            ids=[memory_id],
            embeddings=[embedding],
            documents=[content],
            metadatas=[{
                "type": memory_type,           # fact, preference, episode, procedure
                "importance": importance,      # 1-5 scale
                "created": datetime.now().isoformat(),
                "access_count": 0,
            }]
        )
        return memory_id

    def recall(self, query: str, n: int = 5, memory_type: str = None) -> list[dict]:
        """Retrieve memories most relevant to the query."""
        query_embedding = self.embedding_model.encode(query).tolist()

        where = {"type": memory_type} if memory_type else None
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(n, self.collection.count()),
            where=where
        )

        memories = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            memories.append({
                "content": doc,
                "type": meta["type"],
                "importance": meta["importance"],
                "relevance": 1 - dist,
                "created": meta["created"],
            })

        return memories

    def forget(self, memory_id: str):
        """Remove a specific memory."""
        self.collection.delete(ids=[memory_id])

    def format_for_context(self, memories: list[dict]) -> str:
        """Format retrieved memories for injection into the LLM context."""
        if not memories:
            return ""
        lines = ["[Relevant memories from past interactions:]"]
        for mem in memories:
            lines.append(f"- [{mem['type']}] {mem['content']}")
        return "\n".join(lines)
```

---

## Using Memory in an Agent

```python
class MemoryAwareAgent:
    def __init__(self, agent_id: str):
        self.memory = AgentLongTermMemory(agent_id)
        self.client = anthropic.Anthropic()
        self.conversation_history = []

    def chat(self, user_message: str) -> str:
        # 1. Retrieve relevant long-term memories
        relevant_memories = self.memory.recall(user_message, n=5)
        memory_context = self.memory.format_for_context(relevant_memories)

        # 2. Build context-aware system prompt
        system = f"""You are a helpful personal assistant with memory.
{memory_context}

Use relevant memories when they help answer the user's question.
After responding, explicitly note any new important information you should remember."""

        # 3. Add to short-term history
        self.conversation_history.append({"role": "user", "content": user_message})

        # 4. Manage context window
        managed_history = summarize_history(self.conversation_history, threshold=20)

        # 5. Generate response
        response = self.client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=system,
            messages=managed_history,
        )
        reply = response.content[0].text

        # 6. Update short-term history
        self.conversation_history.append({"role": "assistant", "content": reply})

        # 7. Extract and store new memories (simplified)
        self._extract_and_store_memories(user_message, reply)

        return reply

    def _extract_and_store_memories(self, user_msg: str, assistant_reply: str):
        """Extract important information to remember for future sessions."""
        extraction_prompt = f"""Extract important facts or preferences from this exchange to remember.
Return a JSON list of strings, each one fact to remember.
Only include genuinely important information (name, preferences, decisions, key facts).
Return [] if nothing important to remember.

User: {user_msg}
Assistant: {assistant_reply}

Important memories (JSON array):"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{"role": "user", "content": extraction_prompt}]
        )

        try:
            import json
            memories = json.loads(response.content[0].text)
            for memory in memories:
                if memory and len(memory) > 10:  # filter trivial entries
                    self.memory.remember(memory, memory_type="fact", importance=2)
        except (json.JSONDecodeError, KeyError):
            pass  # don't crash if extraction fails
```

---

## Memory Architecture Decision Guide

| Use case | Memory type | Storage |
|---|---|---|
| Active conversation | Short-term | Context window |
| User preferences ("I prefer Python") | Long-term semantic | Vector DB |
| Past decisions ("We decided X in March") | Episodic | Vector DB + timestamp |
| Successful strategies | Procedural | Config + vector DB |
| Session state (current task progress) | Working | Redis or in-memory |

---

## Interview Tips

**Q: What are the different types of memory in an AI agent?**
> Four types: (1) Short-term/working memory — the current context window, fast but limited capacity. (2) Long-term/semantic memory — persistent facts stored externally, retrieved via vector search. (3) Episodic memory — records of past interactions and outcomes, useful for learning from experience. (4) Procedural memory — stored workflows and strategies that worked for specific task types.

**Q: How do you handle context window overflow in a long agent conversation?**
> Three approaches: (1) Rolling window — keep only the last N messages. (2) Summarization — periodically summarize old history into a compact summary using the LLM, replace old messages with summary. (3) Semantic compression — embed all messages and retrieve only the most relevant ones for the current query. The right approach depends on whether sequential context or semantic relevance matters more for your task.

**Q: How do you implement persistent memory for an AI agent?**
> Store important information in a vector database (like ChromaDB or Pinecone). At the start of each session, embed the user's query and retrieve the most relevant past memories. Inject these into the system prompt. After each response, use an LLM extraction step to identify new important facts and store them. Tag memories by type, importance, and timestamp for better retrieval.
