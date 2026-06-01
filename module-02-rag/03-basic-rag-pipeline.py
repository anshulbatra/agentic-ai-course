"""
Module 2 — Lesson 3: Building a Complete RAG Pipeline

A fully functional RAG system from scratch:
- Document ingestion
- Chunking
- Embedding (local with sentence-transformers)
- Vector storage (ChromaDB)
- Retrieval + Generation (Claude)

Prerequisites:
    pip install anthropic chromadb sentence-transformers

No API key required for the embedding step (local model).
ANTHROPIC_API_KEY required for the generation step.
"""

import anthropic
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from typing import Optional
import re


# ─────────────────────────────────────────────────────────────
# STEP 1: Sample Documents
# In production, load these from files, databases, or websites.
# ─────────────────────────────────────────────────────────────

SAMPLE_DOCUMENTS = [
    {
        "id": "policy_refund",
        "text": """Refund Policy: Customers may return any product within 30 days of purchase
for a full refund. Items must be in their original condition and packaging.
To initiate a return, contact our support team at support@company.com with your
order number. Refunds are processed within 5-7 business days. Digital products
and personalized items are non-refundable. Shipping costs are refunded only if
the return is due to our error.""",
        "metadata": {"category": "policy", "section": "returns", "page": 5}
    },
    {
        "id": "policy_shipping",
        "text": """Shipping Policy: We offer free standard shipping on all orders over $50.
Standard shipping takes 5-7 business days. Express shipping (2-3 days) is available
for $12.99. Overnight shipping is available for $24.99. We ship to all 50 US states
and 30 international countries. International orders may incur customs fees.
Orders placed before 2pm EST are processed the same day.""",
        "metadata": {"category": "policy", "section": "shipping", "page": 8}
    },
    {
        "id": "support_hours",
        "text": """Customer Support: Our support team is available Monday through Friday,
9am to 6pm Eastern Time. Weekend support is available for premium members only,
Saturday and Sunday 10am to 4pm EST. You can reach us via live chat on our website,
email at support@company.com, or phone at 1-800-555-0123. Average response time
for email is under 4 hours during business hours. Live chat wait time is typically
under 2 minutes.""",
        "metadata": {"category": "support", "section": "contact", "page": 12}
    },
    {
        "id": "membership_benefits",
        "text": """Premium Membership Benefits: Premium members receive 20% discount on all purchases,
free express shipping on every order, priority customer support with weekend availability,
early access to new products (48 hours before public launch), and monthly surprise gift.
Premium membership costs $99/year or $9.99/month. Cancel anytime with no penalty.
Premium status activates immediately after payment.""",
        "metadata": {"category": "membership", "section": "premium", "page": 3}
    },
    {
        "id": "warranty",
        "text": """Product Warranty: All products come with a 1-year manufacturer's warranty
covering defects in materials and workmanship. The warranty does not cover:
accidental damage, water damage, normal wear and tear, or modifications by the user.
To make a warranty claim, contact support with proof of purchase and photos of the defect.
We will repair or replace the item at our discretion. Extended 3-year warranty available
for $29.99 per product.""",
        "metadata": {"category": "warranty", "section": "coverage", "page": 15}
    },
    {
        "id": "privacy",
        "text": """Privacy Policy: We collect only the information necessary to process your order:
name, email, shipping address, and payment information. We never sell your data to
third parties. Your payment information is encrypted and stored by our payment processor
(Stripe) — we never see your full card number. We use cookies for analytics and
improving user experience. You can opt out of marketing emails at any time.
We comply with GDPR for European customers and CCPA for California residents.""",
        "metadata": {"category": "privacy", "section": "data_collection", "page": 20}
    },
]


# ─────────────────────────────────────────────────────────────
# STEP 2: Chunking
# For these short docs, each is one chunk.
# In production you'd split longer documents.
# ─────────────────────────────────────────────────────────────

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """
    Simple recursive character chunker.
    Tries to split on paragraph breaks, then sentences, then words.
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        if end >= len(text):
            chunks.append(text[start:])
            break

        # Try to break on a paragraph boundary
        para_break = text.rfind("\n\n", start, end)
        if para_break != -1 and para_break > start + chunk_size // 2:
            end = para_break
        else:
            # Try sentence boundary
            sent_break = text.rfind(". ", start, end)
            if sent_break != -1 and sent_break > start + chunk_size // 2:
                end = sent_break + 1  # include the period
            else:
                # Fall back to word boundary
                word_break = text.rfind(" ", start, end)
                if word_break != -1:
                    end = word_break

        chunks.append(text[start:end].strip())
        start = end - overlap  # overlap with previous chunk

    return [c for c in chunks if len(c.strip()) > 20]  # filter out tiny fragments


# ─────────────────────────────────────────────────────────────
# STEP 3: RAG System Class
# ─────────────────────────────────────────────────────────────

class RAGSystem:
    def __init__(self, collection_name: str = "company_docs"):
        # Embedding model (local, no API key required)
        self.embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )

        # Vector database (in-memory for this demo)
        self.chroma_client = chromadb.Client()

        # Create or get collection
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"}
        )

        # LLM client for generation
        self.llm = anthropic.Anthropic()

        print(f"RAG system initialized. Collection has {self.collection.count()} documents.")

    def index_documents(self, documents: list[dict]) -> None:
        """
        Chunk, embed, and store all documents.
        Call this once to build the knowledge base.
        """
        all_ids = []
        all_texts = []
        all_metadatas = []

        for doc in documents:
            chunks = chunk_text(doc["text"])
            for i, chunk in enumerate(chunks):
                chunk_id = f"{doc['id']}_chunk{i}"
                all_ids.append(chunk_id)
                all_texts.append(chunk)
                # Store original text in metadata for retrieval
                meta = {**doc["metadata"], "original_text": chunk, "doc_id": doc["id"]}
                all_metadatas.append(meta)

        # Upsert to Chroma (embedding happens automatically)
        self.collection.upsert(
            ids=all_ids,
            documents=all_texts,
            metadatas=all_metadatas,
        )
        print(f"Indexed {len(all_ids)} chunks from {len(documents)} documents.")

    def retrieve(self, query: str, n_results: int = 3, where: Optional[dict] = None) -> list[dict]:
        """
        Retrieve the most relevant chunks for a query.
        Returns list of dicts with 'text', 'score', and 'metadata'.
        """
        kwargs = {
            "query_texts": [query],
            "n_results": min(n_results, self.collection.count()),
            "include": ["documents", "metadatas", "distances"]
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        retrieved = []
        for text, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            retrieved.append({
                "text": text,
                "metadata": meta,
                "similarity_score": 1 - dist,  # convert distance to similarity
            })

        return retrieved

    def generate(self, query: str, context_chunks: list[dict]) -> str:
        """
        Generate an answer using the LLM and retrieved context.
        """
        # Format context with source citations
        context_text = ""
        for i, chunk in enumerate(context_chunks, 1):
            source = chunk["metadata"].get("section", "unknown")
            score = chunk["similarity_score"]
            context_text += f"[Source {i}: {source} (relevance: {score:.2f})]\n"
            context_text += chunk["text"] + "\n\n"

        prompt = f"""You are a helpful customer service assistant. Answer the user's question
based ONLY on the provided context. If the context doesn't contain the answer,
say "I don't have that information in my knowledge base."

Do NOT make up information. Do NOT use your training knowledge — only use the context.
Always mention which source your answer comes from.

Context:
{context_text}
---
User Question: {query}

Answer:"""

        response = self.llm.messages.create(
            model="claude-haiku-4-5-20251001",  # use fast/cheap model for RAG
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.content[0].text

    def ask(self, query: str, n_results: int = 3, category_filter: Optional[str] = None) -> dict:
        """
        Full RAG pipeline: retrieve → generate → return.
        """
        print(f"\n{'─'*50}")
        print(f"Query: {query}")

        # Retrieve relevant chunks
        where = {"category": category_filter} if category_filter else None
        chunks = self.retrieve(query, n_results=n_results, where=where)

        print(f"Retrieved {len(chunks)} chunks:")
        for i, c in enumerate(chunks, 1):
            print(f"  [{i}] score={c['similarity_score']:.3f} | {c['text'][:80]}...")

        # Generate answer
        answer = self.generate(query, chunks)

        return {
            "query": query,
            "answer": answer,
            "sources": [c["metadata"] for c in chunks],
            "chunks": chunks,
        }


# ─────────────────────────────────────────────────────────────
# STEP 4: Run it
# ─────────────────────────────────────────────────────────────

def main():
    # Build the knowledge base
    rag = RAGSystem()
    rag.index_documents(SAMPLE_DOCUMENTS)

    # Ask questions
    test_questions = [
        "How do I return a product I bought?",
        "What are the shipping options and costs?",
        "When can I contact customer support?",
        "What does premium membership include?",
        "Is my payment information secure?",
        "How long is the product warranty?",
        "Do you offer same-day delivery?",  # not in docs — should say "I don't know"
    ]

    for question in test_questions:
        result = rag.ask(question)
        print(f"\nANSWER: {result['answer']}")
        print("─" * 50)


# ─────────────────────────────────────────────────────────────
# BONUS: Evaluating retrieval quality
# ─────────────────────────────────────────────────────────────

def evaluate_retrieval(rag: RAGSystem):
    """
    Quick sanity check: does retrieval return expected documents?
    In production, use a proper eval framework (RAGAS, TruLens).
    """
    test_cases = [
        ("refund policy", "policy_refund_chunk0"),
        ("shipping cost", "policy_shipping_chunk0"),
        ("customer support hours", "support_hours_chunk0"),
    ]

    correct = 0
    for query, expected_id in test_cases:
        results = rag.retrieve(query, n_results=1)
        if results:
            retrieved_id = results[0]["metadata"].get("doc_id", "")
            expected_doc = expected_id.split("_chunk")[0]
            if retrieved_id == expected_doc:
                correct += 1
                print(f"✓ '{query}' → correctly retrieved '{retrieved_id}'")
            else:
                print(f"✗ '{query}' → expected '{expected_doc}', got '{retrieved_id}'")

    print(f"\nRetrieval accuracy: {correct}/{len(test_cases)}")


if __name__ == "__main__":
    main()
