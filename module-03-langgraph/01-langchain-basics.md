# Module 3 — Lesson 1: LangChain Basics

## What is LangChain?

LangChain is a framework for building LLM-powered applications. It provides:
- Standardized interfaces for LLM providers (OpenAI, Anthropic, Cohere, etc.)
- Document loaders, text splitters, and embedding utilities
- A composable "chain" abstraction for multi-step pipelines
- Integrations with dozens of vector databases, tools, and APIs

Think of LangChain as the **plumbing** that connects your LLM to the rest of your application.

> **Honest note**: LangChain is widely used in industry and you'll see it in many codebases. However, it's also known for over-abstraction and can hide what's actually happening. Learn the *concepts* well — don't just memorize LangChain syntax.

---

## Core LangChain Abstractions

### 1. LLMs and Chat Models

```python
# pip install langchain langchain-anthropic langchain-openai
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

# Both have the same interface
claude = ChatAnthropic(model="claude-sonnet-4-6")
gpt4 = ChatOpenAI(model="gpt-4o")

# Invoke with a string
response = claude.invoke("What is 2 + 2?")
print(response.content)  # → "4"

# Or with messages
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="You are a pirate."),
    HumanMessage(content="What is machine learning?"),
]
response = claude.invoke(messages)
print(response.content)
```

### 2. Prompt Templates

```python
from langchain_core.prompts import ChatPromptTemplate

# Define a reusable template with variables
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert in {domain}. Be concise."),
    ("human", "Explain {concept} to a {audience}."),
])

# Fill in the variables
filled_prompt = prompt.format_messages(
    domain="machine learning",
    concept="gradient descent",
    audience="10-year-old"
)

# Use it
response = claude.invoke(filled_prompt)
```

### 3. Output Parsers

Transform raw LLM output into structured Python objects:

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.pydantic_v1 import BaseModel, Field

# Simple string parser (strips metadata)
parser = StrOutputParser()

# JSON parser with schema
class PersonInfo(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age")
    city: str = Field(description="City of residence")

json_parser = JsonOutputParser(pydantic_object=PersonInfo)

# The parser adds format instructions to your prompt automatically
prompt = ChatPromptTemplate.from_messages([
    ("human", "Extract person info from: {text}\n{format_instructions}")
])

chain = prompt | claude | json_parser
result = chain.invoke({
    "text": "Alice is 28 and lives in Boston.",
    "format_instructions": json_parser.get_format_instructions()
})
print(result)  # PersonInfo(name='Alice', age=28, city='Boston')
```

---

## The LCEL Pipe Operator (`|`)

LangChain Expression Language (LCEL) uses `|` to chain components, similar to Unix pipes.

```python
# Each step passes its output to the next step
chain = prompt | llm | output_parser

# Execute the chain
result = chain.invoke({"input_variable": "value"})

# Behind the scenes, LCEL handles:
# - Type conversions between steps
# - Async support
# - Streaming
# - Batching
# - Retry logic
```

### Building Chains

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
parser = StrOutputParser()

# Translation chain
translate_prompt = ChatPromptTemplate.from_template(
    "Translate this to {language}: {text}"
)
translate_chain = translate_prompt | llm | parser

# Summarize chain
summarize_prompt = ChatPromptTemplate.from_template(
    "Summarize in one sentence: {text}"
)
summarize_chain = summarize_prompt | llm | parser

# Combine: first summarize, then translate
def summarize_then_translate(text: str, language: str) -> str:
    summary = summarize_chain.invoke({"text": text})
    translation = translate_chain.invoke({"text": summary, "language": language})
    return translation

result = summarize_then_translate(
    "The Eiffel Tower was built between 1887 and 1889 as the entrance arch for the 1889 World's Fair...",
    "Spanish"
)
```

---

## LangChain RAG Stack

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# 1. Load and split documents
loader = PyPDFLoader("document.pdf")
docs = loader.load()
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
chunks = splitter.split_documents(docs)

# 2. Embed and store
embeddings = OpenAIEmbeddings()
vectorstore = Chroma.from_documents(chunks, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 3. RAG chain
rag_prompt = ChatPromptTemplate.from_template("""
Answer based only on the context below. If unsure, say so.

Context: {context}
Question: {question}
""")

llm = ChatAnthropic(model="claude-haiku-4-5-20251001")

rag_chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | rag_prompt
    | llm
    | StrOutputParser()
)

answer = rag_chain.invoke("What is the refund policy?")
```

---

## LangChain Memory

Conversation memory maintains history across turns:

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
conversation = ConversationChain(
    llm=ChatAnthropic(model="claude-sonnet-4-6"),
    memory=memory,
    verbose=True
)

conversation.predict(input="My name is Alice.")
conversation.predict(input="What's my name?")  # remembers "Alice"
```

Types of memory:
- `ConversationBufferMemory` — stores all messages (can overflow context)
- `ConversationBufferWindowMemory` — stores last K messages
- `ConversationSummaryMemory` — summarizes old history with LLM
- `VectorStoreRetrieverMemory` — stores memories in vector DB, retrieves relevant ones

---

## When NOT to Use LangChain

LangChain is powerful but adds complexity. Don't use it when:
- You're making a simple one-shot LLM call
- You need full control over every API parameter
- You're debugging — LangChain's abstractions can hide what's happening
- The task can be done in 20 lines without a framework

Use LangChain when:
- You need to chain multiple steps together
- You're building a RAG pipeline
- You want to swap out components easily (change LLM provider, vector DB)
- Your team is already familiar with LangChain

---

## Interview Tips

**Q: What is LangChain and why would you use it?**
> LangChain is a framework for composing LLM-powered pipelines. It provides standardized interfaces for LLMs, prompt templates, document loaders, vector store integrations, and chain composition via LCEL. Use it to avoid reinventing boilerplate for common patterns (RAG, memory, tool use) and to easily swap out components.

**Q: What is LCEL?**
> LCEL (LangChain Expression Language) is a composable, pipe-based syntax for building chains. The `|` operator passes output from one component as input to the next. LCEL provides built-in streaming, async support, batching, and retry logic. It's like Unix pipes for LLM components.

**Q: How does LangChain handle conversation memory?**
> LangChain provides memory classes that maintain conversation history. The simplest is `ConversationBufferMemory` which stores all messages. For longer conversations, `ConversationSummaryMemory` uses the LLM to summarize old history, keeping the context window manageable. `VectorStoreRetrieverMemory` stores memories in a vector DB and retrieves the most relevant ones per turn.
