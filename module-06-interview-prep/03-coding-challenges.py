"""
Module 6 — Coding Challenges for AI Engineer Interviews

These are the most common coding tasks asked in AI engineering interviews.
Practice implementing each one from scratch.

Difficulty levels:
  ★☆☆ — Common warmup
  ★★☆ — Core competency
  ★★★ — Senior level
"""

import anthropic
import json
from typing import Any
import math

client = anthropic.Anthropic()


# ═════════════════════════════════════════════════════════════
# CHALLENGE 1 ★☆☆
# Implement a simple chatbot with conversation memory
# ═════════════════════════════════════════════════════════════

def chatbot_with_memory():
    """
    Task: Build a chatbot that remembers the conversation history.

    Key concepts tested:
    - Stateless API → stateful UX by passing full history
    - Message format (role: user/assistant)
    - System prompts
    """
    history = []

    def chat(user_message: str) -> str:
        history.append({"role": "user", "content": user_message})

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            system="You are a helpful assistant. Be concise.",
            messages=history,
        )

        reply = response.content[0].text
        history.append({"role": "assistant", "content": reply})
        return reply

    return chat


# ═════════════════════════════════════════════════════════════
# CHALLENGE 2 ★★☆
# Implement a tool-using agent from scratch (no frameworks)
# ═════════════════════════════════════════════════════════════

def build_tool_agent():
    """
    Task: Build an agent that can use tools, from scratch.
    No LangChain, no LangGraph — just the raw Anthropic API.

    Key concepts tested:
    - Function calling / tool use
    - Agent loop
    - Handling stop_reason
    """
    tools = [
        {
            "name": "add",
            "description": "Add two numbers",
            "input_schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        },
        {
            "name": "multiply",
            "description": "Multiply two numbers",
            "input_schema": {
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"}
                },
                "required": ["a", "b"]
            }
        }
    ]

    tool_functions = {
        "add": lambda a, b: a + b,
        "multiply": lambda a, b: a * b,
    }

    def run(question: str) -> str:
        messages = [{"role": "user", "content": question}]

        while True:
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=512,
                tools=tools,
                messages=messages,
            )

            if response.stop_reason == "end_turn":
                return next(
                    (b.text for b in response.content if hasattr(b, "text")),
                    "No response"
                )

            if response.stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": response.content})
                results = []
                for block in response.content:
                    if block.type == "tool_use":
                        fn = tool_functions[block.name]
                        result = fn(**block.input)
                        results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": str(result)
                        })
                messages.append({"role": "user", "content": results})

    return run


# ═════════════════════════════════════════════════════════════
# CHALLENGE 3 ★★☆
# Implement a basic RAG system
# ═════════════════════════════════════════════════════════════

def build_simple_rag():
    """
    Task: Build a RAG system without any frameworks.
    Just the embedding model + a list as vector store + LLM.

    Key concepts tested:
    - Embedding and cosine similarity
    - Retrieval logic
    - Prompt construction for RAG
    """
    from sentence_transformers import SentenceTransformer
    import numpy as np

    embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
    documents = []  # List of {"text": str, "embedding": np.array}

    def cosine_similarity(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def add_document(text: str):
        embedding = embedding_model.encode(text)
        documents.append({"text": text, "embedding": embedding})

    def retrieve(query: str, top_k: int = 3) -> list[str]:
        if not documents:
            return []
        query_emb = embedding_model.encode(query)
        scored = [
            (cosine_similarity(query_emb, d["embedding"]), d["text"])
            for d in documents
        ]
        scored.sort(reverse=True)
        return [text for _, text in scored[:top_k]]

    def ask(question: str) -> str:
        context_chunks = retrieve(question)
        context = "\n\n".join(context_chunks)

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            messages=[{
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}\nAnswer based only on context:"
            }]
        )
        return response.content[0].text

    return add_document, ask


# ═════════════════════════════════════════════════════════════
# CHALLENGE 4 ★★☆
# Implement text chunking with overlap
# ═════════════════════════════════════════════════════════════

def chunk_text(text: str, chunk_size: int = 200, overlap: int = 50) -> list[str]:
    """
    Task: Split text into overlapping chunks for RAG.

    Key concepts tested:
    - Understanding why overlap matters
    - Handling edge cases (text shorter than chunk_size)
    - Sentence-aware vs character-based splitting

    Interview follow-ups:
    - How would you make this sentence-aware?
    - What's the right chunk_size for different document types?
    - How does overlap affect retrieval quality?
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:].strip())
            break

        # Try to break on a sentence boundary
        boundary = text.rfind(". ", start, end)
        if boundary != -1 and boundary > start + chunk_size // 2:
            end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap  # create overlap

    return chunks


# ═════════════════════════════════════════════════════════════
# CHALLENGE 5 ★★★
# Implement an agent with reflection (write → critique → improve)
# ═════════════════════════════════════════════════════════════

def reflection_agent(task: str, max_iterations: int = 3) -> str:
    """
    Task: Build an agent that generates, critiques, and improves its output.

    Key concepts tested:
    - Reflection / self-critique pattern
    - When to stop iterating
    - Prompt design for different roles (generator vs critic)
    """
    def generate(task: str, previous_output: str = "", critique: str = "") -> str:
        if not previous_output:
            prompt = f"Complete this task:\n{task}\n\nProvide your best output:"
        else:
            prompt = f"""Task: {task}

Previous output:
{previous_output}

Critique of previous output:
{critique}

Improved output (address all critique points):"""

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}]
        )
        return response.content[0].text

    def critique(task: str, output: str) -> dict:
        prompt = f"""Critique this output for the following task.

Task: {task}

Output:
{output}

Evaluate:
1. Does it fully address the task?
2. What's missing or weak?
3. What specific improvements are needed?

Return JSON:
{{"approved": true/false, "issues": ["issue1", "issue2"], "suggestions": ["suggestion1"]}}"""

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}]
        )
        try:
            return json.loads(response.content[0].text)
        except json.JSONDecodeError:
            return {"approved": True, "issues": [], "suggestions": []}

    # Run the loop
    output = ""
    review = {}

    for i in range(max_iterations):
        critique_text = "\n".join(review.get("issues", []) + review.get("suggestions", []))
        output = generate(task, previous_output=output, critique=critique_text)
        review = critique(task, output)

        print(f"Iteration {i+1}: approved={review.get('approved')}, issues={len(review.get('issues', []))}")

        if review.get("approved"):
            break

    return output


# ═════════════════════════════════════════════════════════════
# CHALLENGE 6 ★★★
# Implement structured data extraction from unstructured text
# ═════════════════════════════════════════════════════════════

from pydantic import BaseModel, Field
from typing import Optional

class JobPosting(BaseModel):
    title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    location: str = Field(description="Location (city, state or remote)")
    salary_min: Optional[int] = Field(None, description="Minimum salary in USD")
    salary_max: Optional[int] = Field(None, description="Maximum salary in USD")
    required_skills: list[str] = Field(description="Required technical skills")
    years_experience: Optional[int] = Field(None, description="Years of experience required")
    remote: bool = Field(description="Is this a remote position?")

def extract_job_posting(text: str) -> JobPosting:
    """
    Task: Extract structured data from a job posting using an LLM.

    Key concepts tested:
    - Structured output with Pydantic
    - Prompt design for data extraction
    - Schema definition

    Interview follow-up: How would you handle extraction failures?
    """
    schema = JobPosting.model_json_schema()

    response = client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=512,
        system="You are a data extraction assistant. Always respond with valid JSON only.",
        messages=[{
            "role": "user",
            "content": f"""Extract job posting details from the text below.
Return a JSON object matching this schema:
{json.dumps(schema, indent=2)}

Text:
{text}

JSON:"""
        }]
    )

    data = json.loads(response.content[0].text)
    return JobPosting(**data)


# ═════════════════════════════════════════════════════════════
# CHALLENGE 7 ★★★
# Build a conversation summarizer that manages context window
# ═════════════════════════════════════════════════════════════

class ContextManagedConversation:
    """
    Task: Build a conversation that summarizes old history to manage context window.

    Key concepts tested:
    - Context window management
    - Progressive summarization
    - Trade-off between recency and completeness
    """

    def __init__(self, max_history: int = 10):
        self.max_history = max_history
        self.recent_messages = []
        self.summary = ""

    def _summarize(self, messages: list[dict]) -> str:
        content = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=256,
            messages=[{
                "role": "user",
                "content": f"Summarize this conversation in 3-5 key bullet points:\n\n{content}"
            }]
        )
        return response.content[0].text

    def chat(self, user_message: str) -> str:
        self.recent_messages.append({"role": "user", "content": user_message})

        # If history exceeds limit, compress old messages
        if len(self.recent_messages) > self.max_history:
            to_summarize = self.recent_messages[:self.max_history // 2]
            self.recent_messages = self.recent_messages[self.max_history // 2:]

            new_summary = self._summarize(to_summarize)
            if self.summary:
                self.summary = f"{self.summary}\n\nLater: {new_summary}"
            else:
                self.summary = new_summary

        # Build context with summary + recent history
        context_msg = f"[Earlier conversation summary]\n{self.summary}\n" if self.summary else ""

        system = f"You are a helpful assistant.{chr(10) + context_msg if context_msg else ''}"

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=512,
            system=system,
            messages=self.recent_messages,
        )

        reply = response.content[0].text
        self.recent_messages.append({"role": "assistant", "content": reply})
        return reply


# ═════════════════════════════════════════════════════════════
# PRACTICE DRIVER
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Test Challenge 1
    print("=== Challenge 1: Chatbot with Memory ===")
    chat = chatbot_with_memory()
    print(chat("My name is Alice and I like Python."))
    print(chat("What's my name and what do I like?"))

    # Test Challenge 2
    print("\n=== Challenge 2: Tool-Using Agent ===")
    agent = build_tool_agent()
    print(agent("What is (15 + 7) multiplied by 3?"))

    # Test Challenge 4
    print("\n=== Challenge 4: Text Chunking ===")
    text = "The quick brown fox jumps over the lazy dog. " * 20
    chunks = chunk_text(text, chunk_size=100, overlap=20)
    print(f"Split into {len(chunks)} chunks")
    print(f"First chunk: {chunks[0][:80]}...")

    # Test Challenge 6
    print("\n=== Challenge 6: Structured Extraction ===")
    job_text = """
    Senior AI Engineer at TechCorp
    Location: San Francisco, CA (Remote OK)
    Salary: $180,000 - $240,000

    We're looking for an experienced AI engineer with 5+ years of experience.
    Required skills: Python, PyTorch, LangChain, RAG, vector databases, LLMs.
    """
    job = extract_job_posting(job_text)
    print(f"Title: {job.title}")
    print(f"Company: {job.company}")
    print(f"Salary: ${job.salary_min:,} - ${job.salary_max:,}")
    print(f"Remote: {job.remote}")
    print(f"Skills: {job.required_skills}")
