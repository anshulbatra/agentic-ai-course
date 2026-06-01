# Module 6 — System Design for Agentic AI

## How to Approach System Design Questions

The standard framework for AI system design interviews:

1. **Clarify requirements** (2-3 min)
   - Scale: how many users? queries per day?
   - Latency: real-time or async?
   - Budget: cost constraints?
   - Data: public, private, or both?

2. **High-level architecture** (5 min)
   - Draw the main components
   - Identify which use LLM, which don't

3. **Component deep-dive** (15 min)
   - Pick the 2-3 most interesting/complex components
   - Discuss trade-offs

4. **Scaling and production concerns** (5 min)
   - Latency bottlenecks
   - Cost at scale
   - Failure modes

---

## Design Problem 1: Customer Support Bot

**Problem**: Design an AI customer support system for an e-commerce company with 50k daily users.

### Requirements Clarification
- 50k users/day → ~2,000 queries/hour → ~0.5 QPS (manageable)
- Latency: < 5 seconds for first response
- Data: Product catalog (100k items), policies (private), order DB (real-time)
- Escalation: ~15% of queries should go to human agents

### Architecture

```
User
  │
  ▼
API Gateway + Rate Limiting
  │
  ▼
┌─────────────────────────────────────────────────────────────┐
│                    Intent Router                             │
│  (cheap LLM call to classify: order_query / product_q /    │
│   complaint / general)                                       │
└─────────────────────────────────────────────────────────────┘
  │
  ├── Order Query ──────► Order DB Tool (SQL lookup)
  │
  ├── Product Question ──► Product RAG
  │                       (ChromaDB + product docs)
  │
  ├── Policy Question ──► Policy RAG
  │                       (company policies, FAQs)
  │
  └── All branches ──────► Customer Support Agent
                            │
                            ├── Tools: DB, RAG, ticket_create, escalate_to_human
                            ├── Max 5 steps
                            └── Confidence threshold: escalate if < 0.7
```

### Key Design Decisions

**Intent routing first**: A cheap Haiku call classifies the query type, then routes to specialized retrieval or tools. This improves relevance and reduces unnecessary tool calls.

**Dual RAG indexes**: Separate indexes for products (structured, SKUs, specs) and policies (unstructured, prose). Different chunking strategies for each.

**Escalation logic**:
```python
def should_escalate(answer: str, tool_calls: list, step_count: int) -> bool:
    if step_count >= 5: return True          # hit step limit
    if "refund" in answer and any("$" in str(t) for t in tool_calls): return True  # financial
    if "legal" in answer.lower(): return True  # legal risk
    # Ask model to self-assess confidence
    confidence = get_confidence_score(answer)
    return confidence < 0.7
```

**Session persistence**: Use LangGraph checkpointing so customers can continue a conversation across multiple browser sessions.

### Metrics
- Resolution rate: % of queries handled without human escalation (target: 85%)
- CSAT: post-chat rating (target: > 4.0/5)
- First Response Latency P95: < 5 seconds
- Escalation accuracy: of escalations, % that needed human (target: > 90%)

---

## Design Problem 2: Internal Research Assistant

**Problem**: Build a RAG-based research assistant for a law firm's internal knowledge base (50k legal documents, updated daily).

### Architecture

```
INDEXING PIPELINE (runs nightly)
─────────────────────────────────────────────────────────────
New/modified docs ──► Document Processor
                           │
                    ┌──────┴─────────────────────────────────┐
                    │ 1. Extract text (PDF, DOCX)            │
                    │ 2. Metadata enrichment (date, type,    │
                    │    practice area, jurisdiction)        │
                    │ 3. Recursive chunking (512 tokens,     │
                    │    100 overlap)                        │
                    │ 4. Embed (OpenAI text-embedding-3-large│
                    │    — quality matters for legal text)   │
                    │ 5. Upsert to Pinecone                  │
                    └────────────────────────────────────────┘

QUERY PIPELINE (real-time)
─────────────────────────────────────────────────────────────
Attorney query
    │
    ├── Query Classification
    │   (case law / statute / internal memo / contract)
    │
    ├── Metadata Filtering
    │   (jurisdiction, practice area, date range)
    │
    ├── Hybrid Retrieval
    │   (BM25 for legal citations + semantic for concepts)
    │
    ├── Re-ranking (Cohere Rerank)
    │
    ├── Contextual Compression
    │   (extract relevant clauses, not full documents)
    │
    └── Generation
        (Claude Sonnet with citation requirements)
```

### Key Design Decisions

**Why OpenAI large embeddings**: Legal text has precise terminology. Larger embedding model = better representation of domain-specific language.

**Jurisdiction + date filtering**: Legal research always needs to be jurisdiction-specific and time-bounded. Metadata filtering before semantic search prevents incorrect cross-jurisdiction results.

**Citation requirements in prompt**:
```
"Every statement must be followed by [Document: filename, Page: N]. 
Never state anything without a citation."
```

**Chunking strategy**: Legal documents have structure (sections, clauses, subsections). Use hierarchical chunking: preserve section context, not arbitrary 512-token cuts.

**Audit trail**: Every query, every retrieved chunk, every response stored with timestamp and user ID. Required for legal liability.

---

## Design Problem 3: Code Review Agent

**Problem**: Build an agent that automatically reviews pull requests and posts inline comments.

### Architecture

```
GitHub Webhook ──► PR Review Agent
                        │
                ┌───────┴──────────────────────────────────────────┐
                │                                                    │
                ▼                                                    ▼
        Orchestrator Agent                                  Code Analysis Tools
        ├── Plan: what to review?              ├── get_pr_diff(pr_url)
        ├── Delegate to specialists            ├── get_file_content(path, ref)
        └── Synthesize findings               ├── search_codebase(pattern)
                                              ├── run_linter(files)
                                              └── check_test_coverage(files)
                │
        Specialist Subagents
        ├── Security Reviewer
        │   (OWASP top 10, injection, auth)
        ├── Performance Reviewer  
        │   (N+1 queries, inefficient loops)
        ├── Logic Reviewer
        │   (correctness, edge cases)
        └── Style Reviewer
            (naming, documentation)
                │
                ▼
        Comment Aggregator
        ├── Deduplicate similar comments
        ├── Group by severity (blocking / suggestion / nit)
        └── Post via GitHub API
```

### Key Design Decisions

**Multi-agent by specialization**: A security reviewer and performance reviewer have different expertise. Separate agents with specialized system prompts outperform a single generalist agent.

**Parallel review**: All four specialist agents can run simultaneously on the same PR diff. 4x speedup vs sequential.

**Severity system**:
- BLOCKING: must fix before merge (security issues, obvious bugs)
- SUGGESTION: should fix (performance, code quality)
- NIT: optional (style, minor improvements)

Only post BLOCKING comments automatically. Queue others for human review to avoid noise.

**Rate limiting**: GitHub API has rate limits. Queue comment posting; batch where possible.

---

## Design Problem 4: AI-Powered Data Pipeline

**Problem**: Build a pipeline that reads messy CSV files, uses an LLM to understand and clean the data, and loads it into a database.

### Architecture

```
Raw CSV Files
    │
    ▼
Schema Detective Agent
├── Reads first 20 rows of CSV
├── Uses LLM to infer column meanings
│   ("this looks like a date in MM/DD/YY format")
├── Identifies data quality issues
│   (nulls, outliers, format inconsistencies)
└── Outputs: column_mapping + cleaning_rules
    │
    ▼
Data Cleaning Agent
├── Applies cleaning rules row-by-row
├── Handles ambiguous cases with LLM
│   (only for rows that don't match rules)
├── Flags rows it can't confidently clean
└── Produces: cleaned DataFrame + exceptions report
    │
    ▼
Validation Agent
├── Checks referential integrity
├── Statistical validation (outlier detection)
├── Human review for flagged rows
└── Approves or rejects the cleaned data
    │
    ▼
Database Loader (standard ETL, no LLM)
```

### Key Design Decisions

**LLM for schema inference, not row-by-row processing**: Inferring column meanings is hard to script but trivial for an LLM. But cleaning 1M rows with LLM calls = very slow and expensive. Use LLM to generate rules, then apply rules programmatically.

**Exceptions handling**: Flag ambiguous rows for human review rather than silently making a bad decision.

**Cost estimate**:
- Schema detection: 1 LLM call per file (~$0.01)
- Rule generation: 1 call per file (~$0.02)
- Row-by-row exceptions: ~5% of rows × $0.0001/row = cheap
- Total: ~$0.05 per CSV file regardless of size

---

## Common Trade-off Questions

**Q: Single large agent vs multiple small agents?**
> Single agent: simpler, less latency, easier to debug, cheaper. Use for tasks that fit in one context window and don't require specialization. Multi-agent: better for complex tasks requiring specialization, tasks exceeding context window, parallel workloads, or tasks where quality of output from multiple reviewers matters. Start with single agent; add complexity only when needed.

**Q: Self-hosted vs managed LLM API?**
> Managed API (Anthropic, OpenAI): fast to start, no infrastructure, latest models, automatic scaling. Expensive at high volume, data leaves your infrastructure, dependent on provider uptime. Self-hosted (Llama, Mistral): cheaper at scale, full data control, customizable. Requires ML infrastructure expertise, maintenance overhead, usually lower model quality. Rule of thumb: start with managed API, consider self-hosting when monthly bill exceeds $10k.

**Q: When do you need a vector database vs regular search?**
> Use vector DB when: queries are natural language (not exact keyword), the vocabulary between queries and documents may differ, or semantic similarity matters more than exact match. Use regular search (Elasticsearch, Postgres full-text) when: queries are keyword-based, you need exact match, or you already have a search infrastructure. Hybrid (both) is often best for production.
