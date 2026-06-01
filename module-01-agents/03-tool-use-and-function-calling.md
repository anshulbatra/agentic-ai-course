# Module 1 — Lesson 3: Tool Use and Function Calling

## What is Function Calling?

**Function calling** (also called "tool use") is a feature where the LLM outputs a *structured request to invoke a function* rather than freeform text.

The flow:
```
1. You tell the model what functions exist (name, description, parameters)
2. User sends a message
3. Model decides to call a function → outputs structured JSON
4. YOUR code executes the actual function
5. You pass the result back to the model
6. Model uses the result to answer
```

The model **never actually runs code** — it just decides what to call. You run it. This separation is critical for security.

---

## Why Function Calling > Text Parsing

Old approach (error-prone):
```
Model outputs: "I'll call search with query='population of France'"
You: try to parse this freeform text... sometimes fails
```

Function calling (reliable):
```
Model outputs structured JSON:
{
  "name": "search",
  "input": {"query": "population of France"}
}
You: json.loads(output) → execute search("population of France")
```

---

## Defining Tools — The Schema

Every tool must have a **JSON Schema** describing:
- `name`: the function name
- `description`: when and how to use it (LLMs read this!)
- `input_schema`: the parameters and their types

```python
tools = [
    {
        "name": "get_weather",
        "description": "Get the current weather for a city. Use this when the user asks about weather or temperature.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city name, e.g. 'London' or 'New York'"
                },
                "unit": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "search_web",
        "description": "Search the internet for current information. Use when you need facts you might not know.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query"
                }
            },
            "required": ["query"]
        }
    }
]
```

> The `description` field is the most important part. The model reads it to decide whether to call this tool. Write it like you're explaining to a smart intern when to use this function.

---

## Full Tool Use Loop (Claude API)

```python
import anthropic

client = anthropic.Anthropic()

# ── Step 1: Define your real functions ─────────────────────────
def get_weather(city: str, unit: str = "celsius") -> dict:
    # In reality: call a weather API
    return {"city": city, "temperature": 22, "unit": unit, "condition": "Sunny"}

def search_web(query: str) -> str:
    # In reality: call a search API (SerpAPI, Tavily, etc.)
    return f"Search results for '{query}': [relevant information here]"

# Map tool names → actual functions
TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "search_web": search_web,
}

# ── Step 2: Run the agent loop ──────────────────────────────────
def run_agent(user_message: str) -> str:
    messages = [{"role": "user", "content": user_message}]

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            tools=tools,  # defined above
            messages=messages,
        )

        # ── Case 1: Model wants to call a tool ──────────────────
        if response.stop_reason == "tool_use":
            # Add model's response to history
            messages.append({"role": "assistant", "content": response.content})

            # Process all tool calls in this response
            tool_results = []
            for block in response.content:
                if block.type == "tool_use":
                    tool_name = block.name
                    tool_input = block.input

                    # Execute the actual function
                    fn = TOOL_FUNCTIONS.get(tool_name)
                    if fn:
                        result = fn(**tool_input)
                    else:
                        result = {"error": f"Unknown tool: {tool_name}"}

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,  # must match the request ID
                        "content": str(result),
                    })

            # Feed all results back
            messages.append({"role": "user", "content": tool_results})

        # ── Case 2: Model is done ────────────────────────────────
        elif response.stop_reason == "end_turn":
            # Extract the final text response
            for block in response.content:
                if hasattr(block, "text"):
                    return block.text
            return "No response generated."

        else:
            return f"Unexpected stop reason: {response.stop_reason}"
```

---

## Parallel Tool Calls

Modern LLMs can call **multiple tools in a single response**. This is a major performance win:

```
User: "What's the weather in Tokyo AND what's 2^10?"

Without parallel:  weather → 2s → calculate → 1s → answer (3s total)
With parallel:     [weather + calculate] simultaneously → answer (2s total)
```

Claude handles this automatically — it may return multiple `tool_use` blocks in one response. Your loop handles them all before the next LLM call.

---

## Tool Design Best Practices

### 1. One Tool, One Purpose
Bad:  `do_stuff(action, data)` — ambiguous
Good: `search_web(query)`, `create_file(path, content)`, `read_file(path)` — clear

### 2. Rich Descriptions
The description tells the model WHEN to use the tool. Be specific:
```
# Bad:
"description": "Gets weather"

# Good:
"description": "Get current weather conditions for a city. 
Use when the user asks about temperature, rain, forecast, 
or weather conditions. Do NOT use for historical weather data."
```

### 3. Validate Inputs
Don't trust the model's tool inputs blindly:
```python
def read_file(path: str) -> str:
    # Prevent path traversal attacks
    safe_path = os.path.realpath(path)
    if not safe_path.startswith(ALLOWED_DIR):
        return "Error: Access denied"
    with open(safe_path) as f:
        return f.read()
```

### 4. Return Rich Error Messages
```python
def search_web(query: str) -> str:
    try:
        results = actual_search_api(query)
        return results
    except RateLimitError:
        return "Search rate limit hit. Please try again in 60 seconds."
    except Exception as e:
        return f"Search failed: {str(e)}. Try rephrasing the query."
```

Good error messages help the agent self-correct.

### 5. Make Tools Idempotent When Possible
If a tool can be called multiple times safely (same result), that's ideal. Write operations need careful thought — use confirmation steps for destructive actions.

---

## Common Tool Categories in Agentic Systems

### Information Retrieval
- Web search (Tavily, SerpAPI, Bing)
- Database queries (SQL, NoSQL)
- Document search (RAG — Module 2)
- API calls (weather, stocks, news)

### Computation
- Code execution (Python sandbox)
- Calculator / math
- Data analysis

### Memory & Storage
- Read/write files
- Vector database operations
- Key-value store

### Communication & Action
- Send email / Slack
- Create calendar events
- Browser automation (Playwright)
- Call external APIs

---

## Security Considerations

Tools give agents **real power** — which means real risk:

| Risk | Mitigation |
|---|---|
| Path traversal (reading unauthorized files) | Whitelist allowed directories |
| Code injection | Sandbox code execution (Docker, subprocess with limits) |
| Prompt injection via tool results | Validate/sanitize tool outputs |
| Unintended data modification | Require confirmation for write/delete operations |
| Excessive API costs | Rate limit tool calls, budget limits |

**Principle of least privilege**: Give the agent only the tools it actually needs for the task.

---

## Interview Tips

**Q: How does function calling work in LLM APIs?**
> You define tools as JSON schemas with name, description, and parameter types. The model reads the descriptions and decides which tool to call, outputting a structured JSON object with the function name and arguments. Your code executes the actual function and returns the result to the model. The model never runs code itself — you do.

**Q: What should a good tool description include?**
> The description should explain: what the tool does, when to use it (and when NOT to), what the parameters mean, and what the output looks like. LLMs use descriptions as their only guide for tool selection — a vague description leads to wrong tool choices.

**Q: How do you handle tool failures in an agent?**
> Return informative error messages from tools (not exceptions). The agent can read these and decide to retry with different parameters, use a different tool, or tell the user the task failed. Always handle failures gracefully — never let an unhandled exception kill the loop.

**Q: What are the security risks of giving an agent tools?**
> (1) Path traversal — agent reads files it shouldn't. (2) Code injection — agent executes malicious code. (3) Prompt injection — malicious content in tool results hijacks the agent. (4) Unintended destructive actions — deleting files, sending emails. Mitigations: input validation, sandboxing, allowlists, confirmation for destructive operations.
