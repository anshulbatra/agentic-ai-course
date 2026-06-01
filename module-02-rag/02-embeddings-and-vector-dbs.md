# Module 2 — Lesson 2: Embeddings and Vector Databases

## Deep Dive: Embeddings

### What Exactly is an Embedding?

An embedding is a fixed-length vector of floating-point numbers that represents the *semantic content* of text.

```
Text: "I love programming in Python"
Embedding: [-0.023, 0.087, 0.341, ..., -0.156]
            ─────── 1536 numbers ───────────────
```

The key property: **similar meanings → close vectors**.

### How Similarity is Measured

The standard metric is **cosine similarity** — it measures the angle between two vectors:

```
cosine_similarity(A, B) = (A · B) / (|A| × |B|)
```

- Range: -1 to 1
- 1.0 = identical meaning
- 0.0 = unrelated
- -1.0 = opposite meaning

```python
import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# Example
vec_dog   = [0.23, -0.45, 0.12]
vec_puppy = [0.24, -0.43, 0.14]
vec_stock = [0.78,  0.12, -0.34]

print(cosine_similarity(vec_dog, vec_puppy))  # → ~0.99 (very similar)
print(cosine_similarity(vec_dog, vec_stock))  # → ~0.15 (very different)
```

### Creating Embeddings

**Using OpenAI:**
```python
from openai import OpenAI
client = OpenAI()

response = client.embeddings.create(
    input="The quick brown fox jumps over the lazy dog",
    model="text-embedding-3-small"
)
embedding = response.data[0].embedding  # list of 1536 floats
```

**Using Sentence Transformers (free, local):**
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
embedding = model.encode("The quick brown fox jumps over the lazy dog")
# → numpy array of 384 floats
```

### Embedding Models Comparison

| Property | OpenAI small | OpenAI large | MiniLM-L6 | BGE-large |
|---|---|---|---|---|
| Dimensions | 1536 | 3072 | 384 | 1024 |
| Quality | Good | Best | Decent | Good |
| Speed | Fast (API) | Fast (API) | Fast (local) | Slower (local) |
| Cost | $0.02/M tok | $0.13/M tok | Free | Free |
| Privacy | Cloud | Cloud | Local | Local |

Rule of thumb:
- **Development/testing**: MiniLM (free, fast)
- **Production, privacy matters**: BGE-large or local model
- **Production, quality matters**: OpenAI text-embedding-3-large

---

## Deep Dive: Vector Databases

### How Vector Search Works Under the Hood

Naive approach: compare query vector to EVERY stored vector.
- Works for 10,000 vectors
- Completely unusable for 10 million vectors (too slow)

Real vector DBs use **Approximate Nearest Neighbor (ANN)** algorithms:

**HNSW (Hierarchical Navigable Small World)**
- Builds a multi-layer graph of vectors
- Navigation through the graph finds approximate nearest neighbors
- Very fast (~milliseconds for millions of vectors)
- Used by: Chroma, Qdrant, Weaviate

**IVF (Inverted File Index)**
- Clusters vectors, then only searches relevant clusters
- Used by: FAISS, Pinecone

The "approximate" means you might miss the exact closest vector 1-5% of the time — an acceptable trade-off for speed.

---

## ChromaDB — Hands-On (Best for Beginners)

ChromaDB runs locally with no server needed. Perfect for learning.

```python
# pip install chromadb
import chromadb
from chromadb.utils import embedding_functions

# Create an in-memory database (data lost on restart)
client = chromadb.Client()

# Or persist to disk:
client = chromadb.PersistentClient(path="./my_vector_db")

# Create a collection (like a table)
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)
collection = client.create_collection(
    name="company_docs",
    embedding_function=ef,
    metadata={"hnsw:space": "cosine"}  # use cosine similarity
)

# Add documents — ChromaDB handles embedding automatically
collection.add(
    documents=[
        "Our refund policy allows returns within 30 days of purchase.",
        "Customer support is available Monday to Friday, 9am to 6pm.",
        "We offer free shipping on orders over $50.",
        "Premium members get 20% off all purchases.",
        "The product warranty covers manufacturing defects for 1 year.",
    ],
    ids=["doc1", "doc2", "doc3", "doc4", "doc5"],
    metadatas=[
        {"category": "policy", "page": 5},
        {"category": "support", "page": 12},
        {"category": "shipping", "page": 8},
        {"category": "membership", "page": 3},
        {"category": "warranty", "page": 15},
    ]
)

# Query — find top 3 most relevant chunks
results = collection.query(
    query_texts=["Can I return something I bought?"],
    n_results=3
)

print(results["documents"])   # The matched text chunks
print(results["metadatas"])   # Associated metadata
print(results["distances"])   # Similarity scores
```

### ChromaDB Metadata Filtering

You can combine semantic search with metadata filters:
```python
# Only search warranty-related docs
results = collection.query(
    query_texts=["product coverage"],
    n_results=2,
    where={"category": "warranty"}
)

# Filter by multiple conditions
results = collection.query(
    query_texts=["customer help"],
    n_results=2,
    where={"$and": [
        {"category": {"$in": ["support", "policy"]}},
        {"page": {"$gt": 5}}
    ]}
)
```

---

## Pinecone — Production Vector DB

Pinecone is fully managed — no infrastructure to worry about. Great for production.

```python
# pip install pinecone
from pinecone import Pinecone, ServerlessSpec

pc = Pinecone(api_key="YOUR_PINECONE_API_KEY")

# Create an index
pc.create_index(
    name="company-docs",
    dimension=1536,          # must match your embedding model's output size
    metric="cosine",
    spec=ServerlessSpec(cloud="aws", region="us-east-1")
)

index = pc.Index("company-docs")

# Upsert vectors (insert or update)
vectors = [
    {
        "id": "doc1",
        "values": [0.23, -0.45, ...],  # pre-computed embedding
        "metadata": {"text": "Refund policy...", "category": "policy"}
    },
]
index.upsert(vectors=vectors)

# Query
results = index.query(
    vector=[0.12, -0.34, ...],   # query embedding
    top_k=5,
    include_metadata=True,
    filter={"category": {"$eq": "policy"}}
)
```

---

## What to Store as Metadata

Metadata is crucial for filtering and for returning context to the LLM:

```python
metadata = {
    # Source information (for citations)
    "source": "employee_handbook.pdf",
    "page_number": 42,
    "section": "Benefits",

    # For filtering
    "category": "hr",
    "department": "engineering",
    "last_updated": "2024-01-15",

    # The actual text (for retrieval without extra DB lookup)
    "text": "the actual chunk content...",
}
```

Always store the original text in metadata. That way when you retrieve a vector, you immediately have the text without another database lookup.

---

## Chunking Code — LangChain

```python
# pip install langchain langchain-community pypdf
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Load document
loader = PyPDFLoader("company_handbook.pdf")
pages = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,          # characters per chunk
    chunk_overlap=100,       # overlap between adjacent chunks
    length_function=len,
    separators=["\n\n", "\n", " ", ""]  # tries these in order
)
chunks = splitter.split_documents(pages)

print(f"Split {len(pages)} pages into {len(chunks)} chunks")
print(f"Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} chars")

# Each chunk has: chunk.page_content (text) + chunk.metadata (source, page, etc.)
```

---

## Interview Tips

**Q: How does a vector database find similar documents quickly?**
> Vector databases use Approximate Nearest Neighbor (ANN) algorithms like HNSW (Hierarchical Navigable Small World). HNSW builds a multi-layer graph of vectors that allows fast traversal to find approximate nearest neighbors. This reduces search from O(n) linear scan to roughly O(log n), enabling millisecond searches across millions of vectors.

**Q: What is cosine similarity and why is it used for embeddings?**
> Cosine similarity measures the angle between two vectors, ranging from -1 (opposite) to 1 (identical). It's preferred over Euclidean distance for embeddings because embedding models often produce vectors of varying magnitude — cosine similarity is magnitude-independent, measuring only the direction (semantic content) of the vector.

**Q: What metadata should you store with embedded chunks?**
> At minimum: the original text (so you don't need a second lookup), the source file name, and page/section number for citations. For production: add filterable fields like category, date, department, language. This enables hybrid search: semantic similarity + metadata filtering.

**Q: How do you keep a vector database in sync with your documents?**
> Use a pipeline that detects document changes (hash comparison, webhooks, or scheduled scans), re-embeds changed documents, and upserts (insert-or-update) in the vector DB using stable IDs. For deleted documents, delete the corresponding vectors. Never let the vector DB become stale — users trust the answers to reflect current docs.
