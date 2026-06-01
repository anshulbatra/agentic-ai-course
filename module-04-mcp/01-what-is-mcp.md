# Module 4 — Lesson 1: What is MCP (Model Context Protocol)?

## The Problem Before MCP

Before MCP, every AI application had to build its own custom integrations:
- Want your agent to read files? Write custom file-reading code.
- Want it to query a database? Write a custom DB connector.
- Want it to call a REST API? Write a custom HTTP client.

And each integration was specific to one application. A file tool built for one agent couldn't be shared with another.

**Result**: Thousands of developers reinventing the same integrations, inconsistently.

---

## What is MCP?

**MCP (Model Context Protocol)** is an open standard created by Anthropic that defines a universal protocol for connecting AI models to external tools, data sources, and services.

Think of it like **USB for AI**: a standard connector that lets any MCP-compatible tool plug into any MCP-compatible AI host.

```
Before MCP:                        After MCP:
─────────────                      ────────────────────────────────
Claude → custom file code          Claude ─── [MCP protocol] ─── File Server
Claude → custom DB code                  │─── [MCP protocol] ─── DB Server
Claude → custom API code                 │─── [MCP protocol] ─── GitHub Server
GPT-4 → different custom code            └─── [MCP protocol] ─── Slack Server

(4 custom integrations per app)    (1 MCP client + many shared MCP servers)
```

---

## Key Concepts

### MCP Server
A process that exposes capabilities to AI models. It can provide:
- **Tools**: Functions the AI can call (like search, read_file, query_db)
- **Resources**: Data the AI can read (files, database records, API responses)
- **Prompts**: Pre-built prompt templates for common tasks

### MCP Client
An application that connects to MCP servers and makes them available to an AI model. Examples:
- Claude Desktop (Anthropic's desktop app)
- Claude Code (CLI)
- Custom applications you build using the MCP SDK

### MCP Host
The AI application itself — the thing that runs the LLM and coordinates between the LLM and MCP clients.

```
┌─────────────────────────────────────────────────────────┐
│                    MCP Host (your app)                   │
│                                                          │
│  ┌──────────────┐      ┌───────────────────────────┐    │
│  │   LLM        │◄────►│   MCP Client              │    │
│  │   (Claude)   │      │   (manages connections)   │    │
│  └──────────────┘      └──────────┬────────────────┘    │
│                                    │ MCP Protocol        │
└────────────────────────────────────│────────────────────┘
                                     │
               ┌─────────────────────┼───────────────────┐
               │                     │                   │
         ┌─────▼────┐         ┌──────▼───┐        ┌─────▼────┐
         │ File MCP │         │ DB MCP   │        │GitHub MCP│
         │ Server   │         │ Server   │        │ Server   │
         └──────────┘         └──────────┘        └──────────┘
```

---

## What MCP Provides

### Tools (Most Important)
Functions that the LLM can call — the same concept as function calling, but standardized and exposed by a separate server process.

Examples of popular MCP tools:
```
filesystem server:  read_file, write_file, list_directory, search_files
github server:      get_repo, create_issue, list_prs, get_file_contents
postgres server:    query, list_tables, describe_table
brave-search:       web_search
puppeteer:          browser navigation, screenshots, form filling
slack:              post_message, list_channels, search_messages
```

### Resources
Static or dynamic data that the AI can access. Unlike tools (which are function calls), resources are more like "files" or "documents":
- `file:///path/to/document.txt`
- `db://mydb/users/table_schema`
- `api://weather/current?city=London`

### Prompts
Pre-built prompt templates stored in the server:
- `github://prompts/code-review` — standard PR review prompt
- `docs://prompts/summarize` — document summarization template

---

## The MCP Protocol

MCP uses **JSON-RPC 2.0** over stdio (standard input/output) or HTTP+SSE.

When you install an MCP server, your MCP client:
1. Starts the server as a subprocess (for stdio)
2. Sends a JSON-RPC `initialize` request
3. Server responds with its capabilities (what tools/resources it offers)
4. LLM can now use those tools in its responses

The protocol is stateful — it maintains a session.

---

## MCP in Claude Desktop

Claude Desktop has built-in MCP client support. You configure servers in `~/.claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "/Users/you/documents"]
    },
    "github": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-github"],
      "env": {
        "GITHUB_PERSONAL_ACCESS_TOKEN": "your-token"
      }
    },
    "postgres": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-postgres"],
      "env": {
        "POSTGRES_CONNECTION_STRING": "postgresql://user:pass@localhost/mydb"
      }
    }
  }
}
```

After adding this config, Claude Desktop can now:
- Read and write your documents
- Create GitHub issues
- Query your PostgreSQL database

All through natural language — no code required.

---

## MCP Server Registry

There's a growing ecosystem of pre-built MCP servers:
- **Official Anthropic servers**: filesystem, github, postgres, slack, puppeteer
- **Community servers**: thousands on GitHub tagged `mcp-server`
- **Commercial integrations**: Linear, Notion, Jira, Salesforce, etc.

Browse at: https://github.com/modelcontextprotocol/servers

---

## MCP vs Function Calling — What's the Difference?

| Function Calling | MCP Tools |
|---|---|
| Tools defined in your application code | Tools defined in a separate server process |
| Tightly coupled to your app | Decoupled, reusable across apps |
| Not standardized | Standardized protocol |
| Direct function execution | Remote procedure call |
| No auth/security layer | Can include auth, rate limiting |
| Single app only | Can be shared across teams |

MCP tools ultimately use function calling under the hood — MCP just adds the standardization and decoupling layer.

---

## Interview Tips

**Q: What is MCP and why was it created?**
> MCP (Model Context Protocol) is an open standard by Anthropic for connecting AI models to external tools and data sources. It was created to solve the "M × N integration problem" — before MCP, each AI app had to build custom integrations for every tool it needed. MCP defines a universal protocol so any MCP server (tools provider) can plug into any MCP client (AI app), like USB for AI.

**Q: What are MCP Tools, Resources, and Prompts?**
> Tools are callable functions the AI can invoke (like search or read_file). Resources are data the AI can read (files, DB records, API responses) — more like documents than functions. Prompts are pre-built prompt templates stored on the server. Most MCP usage focuses on Tools.

**Q: How does MCP relate to function calling?**
> Function calling is the mechanism LLMs use to invoke external functions. MCP standardizes how those functions are packaged and exposed — an MCP server declares its functions using the protocol, and any MCP-compatible client can discover and use them. MCP tools are ultimately executed via function calling, but the tool definitions come from the remote server rather than your application code.
