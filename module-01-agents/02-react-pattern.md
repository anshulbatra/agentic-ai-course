# Module 1 — Lesson 2: The ReAct Pattern

## What is ReAct?

**ReAct** = **Re**asoning + **Act**ing

It's a prompting pattern introduced in a 2022 paper (Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models") that teaches LLMs to interleave verbal reasoning with action-taking.

Before ReAct, people tried either pure reasoning (chain-of-thought) or pure acting (just calling tools). ReAct showed that **combining both** dramatically improves agent performance on complex tasks.

---

## The ReAct Format

The agent always produces output in this format:

```
Thought: [The agent's reasoning about what to do next]
Action: [The tool to call and its arguments]
Observation: [The result returned by the tool]
Thought: [Agent's reasoning about what the observation means]
Action: [Next tool call]
...
Thought: [I now have enough information to answer]
Final Answer: [The answer to the user's question]
```

This format makes the agent's reasoning **transparent and debuggable** — you can see exactly why it made each decision.

---

## ReAct in Action — Worked Example

**User**: "What is the population of the capital of Australia, and how does it compare to Sydney?"

```
Thought: I need to find Australia's capital first. I know it's Canberra but
         let me verify, then get its population.

Action: search(query="capital of Australia")
Observation: "Canberra is the capital city of Australia."

Thought: Now I need Canberra's population.
Action: search(query="Canberra population 2024")
Observation: "Canberra has a population of approximately 472,000 (2024)."

Thought: Now I need Sydney's population to compare.
Action: search(query="Sydney population 2024")
Observation: "Sydney has a population of approximately 5.3 million (2024)."

Thought: I have both numbers. Sydney is about 11 times larger than Canberra.
Final Answer: Canberra, Australia's capital, has a population of ~472,000.
             Sydney, by contrast, has ~5.3 million people — making Sydney
             roughly 11 times larger. Interestingly, Canberra was chosen as
             the capital as a compromise between Sydney and Melbourne.
```

---

## Why ReAct Works

The **Thought** step before each **Action** is the key insight. It forces the model to:

1. **Decompose** the task into sub-problems
2. **Plan** the next action explicitly before taking it
3. **Integrate** new information from observations into its reasoning
4. **Self-correct** if a tool returns unexpected results

Without the Thought step, agents often call the wrong tool or give up too early.

---

## Implementing ReAct from Scratch

Here's a minimal ReAct implementation to understand the pattern (before using frameworks):

```python
import anthropic
import json

client = anthropic.Anthropic()

# Define tools the agent can use
TOOLS = {
    "search": lambda query: f"[Search results for '{query}': some relevant information...]",
    "calculator": lambda expr: str(eval(expr)),  # NOTE: never use eval in production!
    "get_date": lambda: "2024-12-01",
}

SYSTEM_PROMPT = """You are a helpful assistant with access to these tools:
- search(query: str) → Returns web search results
- calculator(expr: str) → Evaluates a math expression  
- get_date() → Returns today's date

To use a tool, write:
Thought: [your reasoning]
Action: tool_name
Action Input: {"param": "value"}

After seeing the Observation, continue with more Thought/Action pairs.
When done, write:
Final Answer: [your answer]

Always start with a Thought."""

def run_react_agent(user_query: str, max_steps: int = 10) -> str:
    messages = [{"role": "user", "content": user_query}]
    
    for step in range(max_steps):
        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
            stop_sequences=["Observation:"],  # Stop when it expects a tool result
        )
        
        output = response.content[0].text
        messages.append({"role": "assistant", "content": output})
        
        # Check if we're done
        if "Final Answer:" in output:
            return output.split("Final Answer:")[-1].strip()
        
        # Parse the action
        if "Action:" in output and "Action Input:" in output:
            action_line = [l for l in output.split("\n") if l.startswith("Action:")][0]
            input_line = [l for l in output.split("\n") if l.startswith("Action Input:")][0]
            
            tool_name = action_line.replace("Action:", "").strip()
            tool_input = json.loads(input_line.replace("Action Input:", "").strip())
            
            # Execute the tool
            if tool_name in TOOLS:
                result = TOOLS[tool_name](**tool_input)
            else:
                result = f"Error: Unknown tool '{tool_name}'"
            
            # Feed observation back
            observation = f"\nObservation: {result}\n"
            messages.append({"role": "user", "content": observation})
        else:
            # Agent didn't call a tool — might be stuck
            break
    
    return "Agent did not complete the task within the step limit."
```

---

## Modern Approach: Native Function Calling

The text-based ReAct format above is the *original* approach. Modern LLMs now support **native function calling** (also called "tool use"), where:

1. You declare tools as JSON schemas
2. The model outputs a structured tool call (not freeform text)
3. You execute the function and return the result
4. Repeat

This is more reliable than parsing text. Here's the modern approach with Claude:

```python
tools = [
    {
        "name": "search",
        "description": "Search the web for information",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search query"}
            },
            "required": ["query"]
        }
    }
]

response = client.messages.create(
    model="claude-sonnet-4-6",
    max_tokens=1024,
    tools=tools,
    messages=[{"role": "user", "content": "Who won the 2024 US election?"}]
)

# Response might be a tool call:
# response.stop_reason == "tool_use"
# response.content[0].type == "tool_use"
# response.content[0].name == "search"
# response.content[0].input == {"query": "2024 US election winner"}
```

The native approach is covered in depth in Lesson 3 (Tool Use).

---

## ReAct vs Chain-of-Thought — Key Difference

| Chain-of-Thought | ReAct |
|---|---|
| Thinks, then answers | Thinks, acts, observes, thinks, acts... |
| Uses only model's internal knowledge | Uses external tools for fresh information |
| Single LLM call | Multiple LLM + tool calls |
| Can't look things up | Can search, compute, query |
| Good for math/reasoning | Good for tasks needing real-world data |

---

## Common Failure Modes

1. **Looping**: Agent keeps searching for something it can't find
2. **Hallucinating tool calls**: Calling tools that don't exist
3. **Ignoring observations**: Not integrating tool results properly
4. **Premature termination**: Giving a final answer before having enough info
5. **Overthinking**: Too many steps for a simple task

**Mitigations**: Max step limits, loop detection, better system prompts, structured tool calling.

---

## Interview Tips

**Q: Explain the ReAct pattern.**
> ReAct interleaves Thought (reasoning) and Action (tool calls) in a loop. The model thinks about what to do, calls a tool, receives an observation, then thinks again — repeating until it can give a Final Answer. The explicit Thought step makes the reasoning transparent and helps the model stay on track across multiple steps.

**Q: Why is ReAct better than just using chain-of-thought?**
> Chain-of-thought is limited to the model's internal knowledge. ReAct adds tool use — the agent can search the web, execute code, query databases, etc. — giving it access to real-time, accurate information it couldn't have from training alone.

**Q: How do you debug an agent that's not working correctly?**
> Log every step: the Thought, Action, Action Input, and Observation. This makes it easy to see exactly where the agent went wrong — wrong tool choice, misinterpretation of a result, wrong reasoning. Structured logging of the full ReAct trace is essential in production.
