# Module 4 — Lesson 2: MCP Architecture

## Transport Mechanisms

MCP servers and clients communicate via two transport options:

### 1. stdio (Standard Input/Output)
The server runs as a subprocess. Messages flow through stdin/stdout.
- Best for: local tools (file system, local databases, shell commands)
- Security: processes are isolated by OS
- Startup: client spawns the server process

```
Client → [stdin]  → Server
Client ← [stdout] ← Server
```

### 2. HTTP + SSE (Server-Sent Events)
The server runs as a web service. Uses HTTP POST for requests and SSE for streaming.
- Best for: remote servers, shared team servers, cloud-deployed tools
- Security: network-based, needs auth (API keys, OAuth)
- Startup: client connects to running HTTP server

---

## The JSON-RPC Message Format

Every message in MCP is a JSON-RPC 2.0 object:

**Request** (client → server):
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "read_file",
    "arguments": {
      "path": "/documents/report.txt"
    }
  }
}
```

**Response** (server → client):
```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "content": [
      {
        "type": "text",
        "text": "Contents of report.txt: ..."
      }
    ]
  }
}
```

---

## MCP Lifecycle

```
1. INITIALIZATION
   Client → {initialize, protocol version, capabilities}
   Server → {capabilities: tools, resources, prompts}
   Client → {initialized}

2. DISCOVERY
   Client → {tools/list}
   Server → {tools: [{name, description, inputSchema}, ...]}

   Client → {resources/list}
   Server → {resources: [{uri, name, mimeType}, ...]}

3. EXECUTION (repeated as needed)
   LLM decides to call a tool
   Client → {tools/call, name, arguments}
   Server → {content: [{type: "text", text: "result"}]}
   Client passes result back to LLM

4. SHUTDOWN
   Client → {close connection}
   Server → {cleanup}
```

---

## Tool Schema in MCP

Each tool has a name, description, and JSON Schema for its input:

```json
{
  "name": "query_database",
  "description": "Execute a read-only SQL query against the company database. Returns results as JSON. Only SELECT statements are allowed.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "A valid SELECT SQL query"
      },
      "limit": {
        "type": "integer",
        "description": "Maximum number of rows to return (default: 100)",
        "default": 100
      }
    },
    "required": ["query"]
  }
}
```

---

## Security Architecture

MCP clients implement several security layers:

### Tool Approval
By default, Claude Desktop asks for user approval before running MCP tools. This can be configured to auto-approve trusted servers.

### Server Isolation
Each MCP server runs in its own process with its own permissions. A filesystem server only has access to the directories you configured — it can't read your entire disk.

### Principle of Least Privilege
Configure each server with only the access it needs:
```json
{
  "filesystem": {
    "args": ["/Users/me/work"]  // only access the 'work' directory
  }
}
```

### Network Servers Need Auth
For HTTP-based servers, implement:
- API key validation on every request
- OAuth 2.0 for user-specific access
- Rate limiting
- Audit logging of all tool calls

---

## MCP Sampling (Advanced)

MCP supports a unique feature: **sampling** — where an MCP server can ask the LLM client to make an LLM call on its behalf.

This enables:
- Agentic servers that can reason and plan
- Multi-step server logic that uses the LLM
- Servers that can generate content using the host's LLM

```
Client (Claude) ← MCP Server sends sampling request
                → Client asks Claude to generate text
Client          → Returns generated text to server
MCP Server uses the generated text in its logic
```

This is a building block for complex multi-agent architectures where tools themselves can use AI.

---

## MCP for AI Engineers — What to Know

As an AI engineer, you need to know:

1. **How to use existing MCP servers** (via Claude Desktop config or SDK)
2. **How to build MCP servers** (covered in Lesson 3)
3. **Security best practices** for production MCP deployments
4. **When to use MCP vs function calling** (MCP for reusable servers, function calling for app-specific tools)

---

## Popular Official MCP Servers

| Server | What it does | Install |
|---|---|---|
| `@modelcontextprotocol/server-filesystem` | Read/write local files | `npx -y @mcp...` |
| `@modelcontextprotocol/server-github` | GitHub repos, issues, PRs | Needs GITHUB_TOKEN |
| `@modelcontextprotocol/server-postgres` | Query PostgreSQL | Needs connection string |
| `@modelcontextprotocol/server-slack` | Slack messages, channels | Needs Slack OAuth |
| `@modelcontextprotocol/server-brave-search` | Web search via Brave | Needs API key |
| `@modelcontextprotocol/server-puppeteer` | Browser automation | Headless Chrome |
| `mcp-server-sqlite` | SQLite database queries | Local file |

---

## Interview Tips

**Q: How does MCP handle security?**
> MCP has several security layers: (1) stdio-based servers run as isolated subprocesses with OS-level process isolation, (2) servers are configured with minimal permissions (e.g., filesystem server only accesses specified directories), (3) Claude Desktop prompts users to approve tool calls, (4) HTTP-based servers need explicit auth (API keys, OAuth). The principle of least privilege is fundamental — each server gets only the access it needs.

**Q: What's the difference between MCP Resources and MCP Tools?**
> Tools are callable functions with side effects (or queries) — they're like API endpoints. Resources are data sources the AI can read, addressed by URI — they're more like files or database views. A resource might be `db://mydb/users` (a read of the users table) while a tool would be `insert_user(name, email)` (a mutation). Resources are typically read-only; tools can have side effects.

**Q: When would you build a custom MCP server instead of using function calling?**
> Build an MCP server when: (1) you want the tool to be reusable across multiple AI apps or team members, (2) the tool involves complex server-side logic or state, (3) you need the tool to be deployable independently, (4) you want to expose company data sources to Claude Desktop without embedding credentials in application code. Use function calling for app-specific, tightly coupled logic.
