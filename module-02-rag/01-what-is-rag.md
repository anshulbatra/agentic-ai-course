# Module 2 — Lesson 1: What is RAG?

## The Problem RAG Solves

LLMs have a knowledge cutoff — they only know what was in their training data. They also can't access your private documents, your company's internal database, or anything that happened after training.

Two naive solutions, and why they fail:

**Option 1: Fine-tune the model on your data**
- Expensive (thousands of dollars, weeks of work)
- Model "forgets" existing knowledge (catastrophic forgetting)
- Data becomes stale — re-training required for updates
- ❌ Not practical for most use cases

**Option 2: Put all your documents in the context window**
- A 10,000-document knowledge base would need millions of tokens
- Context windows are finite (and LLMs perform worse on very long contexts)
- Expensive — paying for all those tokens every query
- ❌ Doesn't scale

**The solution: RAG**

---

## RAG — Retrieval-Augmented Generation

**RAG** = retrieve relevant documents → augment the prompt → generate the answer

Instead of giving the model ALL your documents, you:
1. **Retrieve** only the *most relevant* chunks for this specific query
2. **Augment** the prompt with those chunks
3. **Generate** an answer grounded in those chunks

```
User Query: "What is our refund policy?"
    ↓
Retrieval: Find the 3 most relevant chunks from your docs
    ↓
Augmented Prompt: "Context: [refund policy text from docs]
                  Question: What is our refund policy?"
    ↓
LLM generates: "Based on our policy, refunds are..."
```

The model answers *from the retrieved context*, not from its training data. This means:
- Answers are based on YOUR documents
- No hallucination about your private data (it can only say what's in the docs)
- Easily updated — add new docs, no re-training needed
- Citable — you know exactly which documents the answer came from

---

## The RAG Pipeline — Overview

```
INDEXING PHASE (one-time, runs when you add/update documents)
─────────────────────────────────────────────────────────────
Documents → Chunking → Embedding → Vector Database

RETRIEVAL PHASE (runs on every user query)
─────────────────────────────────────────────────────────────
Query → Embed Query → Similarity Search → Top-K Chunks → LLM → Answer
```

Let's break down each step.

---

## Step 1: Document Loading

Documents come in many forms: PDF, Word, HTML, Markdown, CSV, plain text.

You need to extract raw text from these files. Libraries:
- `pypdf` / `pdfplumber` — PDFs
- `python-docx` — Word docs
- `beautifulsoup4` — HTML
- LangChain's `DocumentLoader` classes — handles all of the above

```python
from pypdf import PdfReader

reader = PdfReader("company_handbook.pdf")
text = ""
for page in reader.pages:
    text += page.extract_text()
```

---

## Step 2: Chunking

You can't embed an entire 100-page document as one unit — you need to split it into smaller pieces called **chunks**.

Why? Because:
1. Embedding models have token limits (typically 512–8192 tokens)
2. Smaller, focused chunks retrieve more precisely
3. The LLM's context window can only hold a few large documents

### Chunking Strategies

**Fixed-size chunking (naive)**
Split every N characters or tokens:
```
[chunk 1: chars 0-500][chunk 2: chars 500-1000]...
```
Simple but can split sentences mid-thought.

**Recursive character splitting (better)**
Split on paragraphs first, then sentences, then words — respecting text structure.

**Semantic chunking (best for accuracy)**
Use an embedding model to detect when the topic changes and split there.

**Overlap**
Include 50-100 tokens of overlap between adjacent chunks so context isn't lost at boundaries:
```
[chunk 1: chars 0-500]
[chunk 2: chars 400-900]  ← 100 chars of overlap with chunk 1
[chunk 3: chars 800-1300] ← 100 chars of overlap with chunk 2
```

### Key Chunking Parameters
- **chunk_size**: How many tokens per chunk (typical: 256–1024)
- **chunk_overlap**: How many tokens to overlap (typical: 50–200)
- The right values depend on your documents and use case

---

## Step 3: Embedding

An **embedding** is a numerical representation of text — a list of numbers (a vector) that captures the *semantic meaning* of the text.

```
"The dog ran fast"  →  [0.23, -0.45, 0.12, ..., 0.67]  (1536 numbers)
"The puppy sprinted" → [0.24, -0.43, 0.14, ..., 0.65]  (1536 numbers)
"The stock market fell" → [0.78, 0.12, -0.34, ..., 0.02]  (1536 numbers)
```

Texts with similar meaning have vectors that are *close together* in this high-dimensional space.

This is the magic: **semantic similarity becomes geometric distance**.

### Popular Embedding Models

| Model | Dimensions | Context | Cost |
|---|---|---|---|
| OpenAI `text-embedding-3-small` | 1536 | 8191 tokens | $0.02/M tokens |
| OpenAI `text-embedding-3-large` | 3072 | 8191 tokens | $0.13/M tokens |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | 256 tokens | Free (local) |
| `BAAI/bge-large-en` | 1024 | 512 tokens | Free (local) |

For production: OpenAI embeddings are easiest. For local/private: `sentence-transformers`.

---

## Step 4: Vector Database

A **vector database** stores embeddings and lets you find the most similar ones to a query vector very fast.

```
Query: "What is our vacation policy?"
Query embedding: [0.12, -0.34, ...]

Vector DB finds: top 5 chunks whose embeddings are closest to this vector
Returns: the 5 most semantically relevant text chunks
```

This search is called **Approximate Nearest Neighbor (ANN)** search.

### Popular Vector Databases

| Database | Type | Best for |
|---|---|---|
| **ChromaDB** | Open-source, embedded | Development, small projects |
| **Pinecone** | Managed cloud | Production, easy to set up |
| **Weaviate** | Open-source / cloud | Enterprise, complex queries |
| **Qdrant** | Open-source / cloud | Production, self-hosted |
| **FAISS** | Facebook, library | Research, no persistence |
| **pgvector** | Postgres extension | If you already use Postgres |

For beginners: **ChromaDB** (local) or **Pinecone** (managed).

---

## Step 5: Retrieval and Generation

At query time:
1. Embed the user's query with the **same model** used for indexing
2. Query the vector DB for top-K most similar chunks (K=3 to 10)
3. Format those chunks into a prompt
4. Send to LLM → get grounded answer

```python
# Prompt template for RAG
prompt = f"""Answer the user's question based ONLY on the provided context.
If the context doesn't contain the answer, say "I don't have that information."

Context:
{retrieved_chunks}

Question: {user_question}
Answer:"""
```

---

## RAG vs Fine-tuning — When to Use Which

| RAG | Fine-tuning |
|---|---|
| Data changes frequently | Data is stable |
| Need to cite sources | Don't need citations |
| Quick to implement | Takes weeks + expertise |
| Good for Q&A over docs | Good for style/format changes |
| Works with any base model | Modifies the model |
| Cheap to update | Expensive to update |
| **Use for most use cases** | Use sparingly |

---

## Interview Tips

**Q: What is RAG and why is it used?**
> RAG (Retrieval-Augmented Generation) is a technique where relevant documents are retrieved from a knowledge base and injected into the LLM's prompt before generating a response. It's used because LLMs have training cutoffs, can't access private data, and can hallucinate. RAG grounds the model's responses in real documents, enables answers based on proprietary data, and makes the system updatable without retraining.

**Q: What is chunking and what are the trade-offs?**
> Chunking splits documents into smaller pieces before embedding. Smaller chunks retrieve more precisely but lose context; larger chunks preserve context but may retrieve irrelevant material. Chunk overlap prevents important context from being lost at boundaries. The right chunk size depends on the document structure and how specific queries tend to be.

**Q: What's the difference between keyword search and semantic search?**
> Keyword search matches exact words. Semantic search uses embeddings to find documents by meaning — so "dog" and "canine" would match, even though the words are different. RAG uses semantic search, which is better for natural language queries where users don't know the exact terminology in the documents.

**Q: What are the failure modes of a RAG system?**
> (1) Retrieval failure — relevant chunks aren't found (wrong embedding model, bad chunking, too few results). (2) Context poisoning — irrelevant chunks are retrieved and confuse the model. (3) Hallucination — model goes beyond the retrieved context. (4) Chunk boundary issues — relevant info split across two chunks, neither retrieved fully. (5) Embedding model mismatch — using a different model for indexing vs retrieval.
