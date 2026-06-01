# Module 2 — Lesson 4: Advanced RAG Techniques

## Why Basic RAG Isn't Enough

Basic RAG (embed → retrieve top-K → generate) works well for simple Q&A, but fails in real-world scenarios:

| Problem | Example | Basic RAG fails because... |
|---|---|---|
| Multi-hop reasoning | "Who was the CEO when the product launched?" | Needs two separate retrievals chained together |
| Ambiguous queries | "What's the policy?" | Which policy? Doesn't know to ask |
| Low similarity scores | Technical query, casual document writing | Different vocabulary, poor embedding match |
| Long document answers | "Summarize our entire refund process" | Multiple chunks needed, ordering matters |
| Recent vs old docs | "What changed in Q4?" | No temporal awareness |

Advanced RAG addresses all of these.

---

## Technique 1: Hybrid Search

**Problem**: Pure semantic search misses exact keyword matches. Pure keyword search misses semantic synonyms.

**Solution**: Combine both.

```
Query: "JWT token authentication"

Keyword search (BM25): finds exact "JWT" + "token" matches ✓
Semantic search:       finds documents about "authorization" + "API keys" ✓

Hybrid: both results combined + re-ranked
```

### Reciprocal Rank Fusion (RRF)

The standard way to merge keyword and semantic results:

```python
def reciprocal_rank_fusion(
    keyword_results: list,
    semantic_results: list,
    k: int = 60
) -> list:
    """
    Merge two ranked lists using RRF.
    k=60 is the standard value from the original RRF paper.
    """
    scores = {}

    for rank, doc_id in enumerate(keyword_results):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

    for rank, doc_id in enumerate(semantic_results):
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

    # Sort by combined score
    return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
```

**BM25 libraries**: `rank_bm25` (Python), Elasticsearch, OpenSearch
**In vector DBs**: Weaviate and Qdrant have native hybrid search support.

---

## Technique 2: Query Rewriting

**Problem**: Users write vague or poorly-phrased queries that don't match document vocabulary.

**Solution**: Use the LLM to rewrite the query before retrieving.

```python
def rewrite_query(original_query: str, llm_client) -> str:
    """Rewrite a user query to be better suited for retrieval."""
    prompt = f"""Rewrite the following user question to be more specific and 
use technical terms that would appear in a policy or FAQ document.
Return only the rewritten query, nothing else.

Original question: {original_query}
Rewritten query:"""

    response = llm_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=100,
        messages=[{"role": "user", "content": prompt}]
    )
    return response.content[0].text.strip()

# Example:
# Input:  "can i get my money back?"
# Output: "refund policy return procedure customer purchase"
```

### Multi-Query Retrieval

Generate 3-5 different phrasings of the same question, retrieve for each, combine results:

```python
def multi_query_retrieve(query: str, vector_db, llm_client, n_queries: int = 3) -> list:
    """Generate multiple query variants and combine their retrieved results."""
    prompt = f"""Generate {n_queries} different search queries for this question.
Each query should approach the topic from a different angle.
Return one query per line, nothing else.

Question: {query}"""

    response = llm_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )

    queries = [q.strip() for q in response.content[0].text.strip().split("\n") if q.strip()]
    queries.append(query)  # include original

    # Retrieve for each query
    all_chunks = {}
    for q in queries:
        results = vector_db.retrieve(q, n_results=3)
        for chunk in results:
            chunk_id = chunk["metadata"].get("id", chunk["text"][:50])
            if chunk_id not in all_chunks:
                all_chunks[chunk_id] = chunk

    return list(all_chunks.values())[:10]  # deduplicate + limit
```

---

## Technique 3: Re-ranking

**Problem**: The top-K results from vector search are "approximately" relevant but not ranked by true relevance.

**Solution**: Use a **cross-encoder re-ranker** to score each retrieved chunk against the query more accurately.

### Bi-encoder vs Cross-encoder

```
Bi-encoder (what vector search uses):
  embed(query) → vector₁
  embed(doc)   → vector₂
  score = cosine(vector₁, vector₂)
  ✓ Fast: pre-compute doc vectors, query independently
  ✗ Less accurate: query and doc never "see" each other

Cross-encoder (re-ranker):
  score = model(query + doc combined)
  ✗ Slow: must process each (query, doc) pair fresh
  ✓ More accurate: full attention between query and document
```

**Strategy**: Use bi-encoder for fast initial retrieval (top 20), then cross-encoder to re-rank and keep top 5.

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Re-rank retrieved chunks using a cross-encoder."""
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = reranker.predict(pairs)

    # Sort chunks by cross-encoder score (descending)
    scored = sorted(zip(scores, chunks), key=lambda x: x[0], reverse=True)
    return [chunk for _, chunk in scored[:top_k]]

# Typical pipeline:
# 1. Semantic search → top 20 candidates
# 2. Reranker → top 5 truly relevant chunks
# 3. LLM → generates answer from top 5
```

### Managed Re-ranking APIs
- **Cohere Rerank**: Excellent quality, easy API
- **Jina Reranker**: Good open-source alternative
- **Voyage AI Reranker**: High quality

---

## Technique 4: Parent Document Retrieval

**Problem**: Small chunks retrieve precisely but lose context. Large chunks preserve context but retrieve imprecisely.

**Solution**: Store small chunks for retrieval, return their parent (larger) chunk for generation.

```
Storage structure:
  Parent (1000 tokens): "Full section on refund policy..."
    ├── Child chunk 1 (100 tokens): "Returns within 30 days..."
    ├── Child chunk 2 (100 tokens): "Digital products non-refundable..."
    └── Child chunk 3 (100 tokens): "Refunds processed in 5-7 days..."

Retrieval:
  Query → finds child chunk 2 (precise match)
  System → returns parent document (full context)
```

```python
def index_with_parents(documents: list[dict], collection, parent_store: dict):
    """Index child chunks but store parent documents separately."""
    for doc in documents:
        parent_id = doc["id"]
        parent_store[parent_id] = doc["text"]  # store full text

        # Create small child chunks
        child_chunks = chunk_text(doc["text"], chunk_size=150, overlap=20)

        for i, chunk in enumerate(child_chunks):
            collection.add(
                ids=[f"{parent_id}_child_{i}"],
                documents=[chunk],
                metadatas=[{**doc["metadata"], "parent_id": parent_id}]
            )

def retrieve_with_parents(query: str, collection, parent_store: dict) -> list[str]:
    """Retrieve child chunks, return their parent documents."""
    child_results = collection.query(query_texts=[query], n_results=3)
    parent_texts = set()
    for meta in child_results["metadatas"][0]:
        parent_id = meta["parent_id"]
        parent_texts.add(parent_store[parent_id])
    return list(parent_texts)
```

---

## Technique 5: HyDE — Hypothetical Document Embedding

**Problem**: Queries and documents have different distributions — a question looks nothing like an answer paragraph.

**Solution**: Generate a hypothetical answer, embed that, search for real documents similar to the hypothetical.

```python
def hyde_retrieve(query: str, vector_db, llm_client) -> list[dict]:
    """
    HyDE: Generate a hypothetical answer, use its embedding to search.
    """
    # Step 1: Generate hypothetical answer (may be wrong, that's ok)
    hypothesis_prompt = f"""Write a brief, factual paragraph that would answer:
"{query}"

Write as if you're certain of the answer. Keep it under 150 words."""

    hyp_response = llm_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": hypothesis_prompt}]
    )
    hypothetical_answer = hyp_response.content[0].text

    # Step 2: Search using the hypothetical answer (not the query)
    # The hypothetical answer's vocabulary matches real document vocabulary better
    results = vector_db.retrieve(hypothetical_answer, n_results=5)
    return results
```

---

## Technique 6: Contextual Compression

**Problem**: Retrieved chunks contain a lot of irrelevant text alongside the answer.

**Solution**: Use the LLM to extract only the relevant part of each chunk.

```python
def compress_chunk(query: str, chunk_text: str, llm_client) -> str:
    """Extract only the parts of a chunk relevant to the query."""
    prompt = f"""Extract ONLY the sentences from the following text that are 
relevant to answering: "{query}"

If nothing is relevant, return "NOT_RELEVANT".
Return only the extracted sentences, no explanation.

Text:
{chunk_text}"""

    response = llm_client.messages.create(
        model="claude-haiku-4-5-20251001",
        max_tokens=200,
        messages=[{"role": "user", "content": prompt}]
    )
    result = response.content[0].text.strip()
    return None if result == "NOT_RELEVANT" else result
```

---

## Putting It All Together: Advanced RAG Pipeline

```
User Query
    │
    ▼
Query Analysis
(Is this ambiguous? Multi-part? Needs clarification?)
    │
    ▼
Query Rewriting / Expansion
(Rewrite + generate 3 variants)
    │
    ▼
Hybrid Retrieval
(BM25 keyword + semantic vector search → RRF merge)
    │
    ▼
Re-ranking
(Cross-encoder re-ranks top 20 → top 5)
    │
    ▼
Contextual Compression
(Extract relevant sentences from each chunk)
    │
    ▼
Generation with Citations
(LLM answers using compressed chunks + cites sources)
    │
    ▼
Answer + Confidence Score + Sources
```

---

## Evaluation: RAGAS

Always measure your RAG system's quality. The industry standard is **RAGAS**:

```python
# pip install ragas
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from ragas import evaluate

# Test dataset: questions with known answers
test_cases = [
    {
        "question": "What is the refund period?",
        "answer": rag.ask("What is the refund period?")["answer"],
        "contexts": [chunk["text"] for chunk in retrieved_chunks],
        "ground_truth": "30 days"
    }
]

results = evaluate(dataset=test_cases, metrics=[faithfulness, answer_relevancy])
```

Key RAGAS metrics:
- **Faithfulness**: Is the answer supported by the retrieved context? (0–1)
- **Answer Relevancy**: Does the answer address the question? (0–1)
- **Context Recall**: Were the right documents retrieved? (0–1)
- **Context Precision**: Are retrieved docs actually relevant? (0–1)

---

## Interview Tips

**Q: What is re-ranking and why is it needed in RAG?**
> Vector search bi-encoders embed query and documents independently — they're fast but approximate. Re-rankers (cross-encoders) process the query and each document together, giving a more accurate relevance score. The typical pattern is: retrieve top-20 with fast vector search, then re-rank to get the true top-5. This improves answer quality without sacrificing retrieval speed.

**Q: What is HyDE and when would you use it?**
> HyDE (Hypothetical Document Embedding) generates a hypothetical answer to the query, then uses that answer's embedding to search the vector DB. It works because answers and stored documents share vocabulary better than questions and documents. Use it when standard retrieval misses relevant documents due to vocabulary mismatch between how users phrase questions and how documents are written.

**Q: How do you evaluate a RAG system?**
> Use RAGAS, which measures: faithfulness (is the answer grounded in retrieved docs?), answer relevancy (does the answer address the question?), context recall (were the right chunks retrieved?), and context precision (are all retrieved chunks relevant?). Build a test set of questions with known correct answers and ground-truth relevant documents, then automate RAGAS evaluation in CI.

**Q: What is hybrid search?**
> Hybrid search combines dense (vector/semantic) search with sparse (BM25/keyword) search. Dense search finds semantically similar documents even with different vocabulary. Sparse search finds exact keyword matches. Combining both with Reciprocal Rank Fusion consistently outperforms either alone, especially for technical or product-name queries where exact matches matter.
