"""
Module 4 — Lesson 3: Building Your Own MCP Server

Creates a fully functional MCP server with 4 tools:
- get_weather: simulated weather lookup
- calculate: safe math evaluation
- save_note / list_notes: persistent note storage

To install and test with Claude Desktop:
1. pip install mcp
2. python this_file.py  (to verify it runs)
3. Add to Claude Desktop config:
   {
     "mcpServers": {
       "my-tools": {
         "command": "python",
         "args": ["/path/to/this/file.py"]
       }
     }
   }

Prerequisites:
    pip install mcp
"""

import asyncio
import json
import math
import os
from pathlib import Path
from mcp.server import Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp import types

# ─────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────

NOTES_FILE = Path("./mcp_notes.json")

def load_notes() -> dict:
    if NOTES_FILE.exists():
        with open(NOTES_FILE) as f:
            return json.load(f)
    return {}

def save_notes(notes: dict) -> None:
    with open(NOTES_FILE, "w") as f:
        json.dump(notes, f, indent=2)

# ─────────────────────────────────────────────────────────────
# Create the MCP server
# ─────────────────────────────────────────────────────────────

server = Server("my-tools-server")

# ─────────────────────────────────────────────────────────────
# Declare tools (what the server offers)
# ─────────────────────────────────────────────────────────────

@server.list_tools()
async def list_tools() -> list[types.Tool]:
    """Tell MCP clients what tools this server provides."""
    return [
        types.Tool(
            name="get_weather",
            description=(
                "Get the current weather for a city. "
                "Returns temperature, conditions, and humidity. "
                "Use when the user asks about weather or temperature."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'London' or 'New York'"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit (default: celsius)",
                        "default": "celsius"
                    }
                },
                "required": ["city"]
            }
        ),
        types.Tool(
            name="calculate",
            description=(
                "Evaluate a mathematical expression. "
                "Use for arithmetic, percentages, and mathematical operations. "
                "Supports: +, -, *, /, %, (), sqrt, sin, cos, log, pi, e."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Math expression, e.g. '(5 + 3) * 2' or 'sqrt(144)'"
                    }
                },
                "required": ["expression"]
            }
        ),
        types.Tool(
            name="save_note",
            description=(
                "Save a note with a title and content. "
                "Use when the user wants to remember something or create a note."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {
                        "type": "string",
                        "description": "Short title for the note"
                    },
                    "content": {
                        "type": "string",
                        "description": "The content to save"
                    }
                },
                "required": ["title", "content"]
            }
        ),
        types.Tool(
            name="list_notes",
            description=(
                "List all saved notes, optionally filtered by a search term."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "search": {
                        "type": "string",
                        "description": "Optional search term to filter notes by title or content"
                    }
                },
                "required": []
            }
        ),
    ]


# ─────────────────────────────────────────────────────────────
# Implement tools (handle actual calls)
# ─────────────────────────────────────────────────────────────

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    """Execute the requested tool and return its result."""

    if name == "get_weather":
        return await handle_get_weather(**arguments)
    elif name == "calculate":
        return await handle_calculate(**arguments)
    elif name == "save_note":
        return await handle_save_note(**arguments)
    elif name == "list_notes":
        return await handle_list_notes(**arguments)
    else:
        raise ValueError(f"Unknown tool: {name}")


async def handle_get_weather(city: str, unit: str = "celsius") -> list[types.TextContent]:
    """Simulate a weather API call. Replace with real API in production."""
    # In production: use OpenWeatherMap, WeatherAPI, etc.
    weather_data = {
        "london": {"temp_c": 12, "condition": "Cloudy", "humidity": 78},
        "new york": {"temp_c": 18, "condition": "Sunny", "humidity": 55},
        "tokyo": {"temp_c": 22, "condition": "Partly Cloudy", "humidity": 65},
        "sydney": {"temp_c": 26, "condition": "Clear", "humidity": 45},
    }

    city_lower = city.lower()
    data = weather_data.get(city_lower, {
        "temp_c": 20, "condition": "Unknown", "humidity": 60
    })

    temp = data["temp_c"]
    if unit == "fahrenheit":
        temp = temp * 9 / 5 + 32
        unit_symbol = "°F"
    else:
        unit_symbol = "°C"

    result = (
        f"Weather in {city}:\n"
        f"  Temperature: {temp:.1f}{unit_symbol}\n"
        f"  Condition: {data['condition']}\n"
        f"  Humidity: {data['humidity']}%"
    )

    return [types.TextContent(type="text", text=result)]


async def handle_calculate(expression: str) -> list[types.TextContent]:
    """Safe math evaluation."""
    try:
        # Whitelist of safe names
        safe_names = {
            k: v for k, v in math.__dict__.items()
            if not k.startswith("_")
        }
        safe_names.update({
            "abs": abs, "round": round, "min": min, "max": max,
            "sum": sum, "pow": pow,
        })

        result = eval(expression, {"__builtins__": {}}, safe_names)
        return [types.TextContent(type="text", text=f"{expression} = {result}")]
    except ZeroDivisionError:
        return [types.TextContent(type="text", text="Error: Division by zero")]
    except Exception as e:
        return [types.TextContent(type="text", text=f"Error: {str(e)}")]


async def handle_save_note(title: str, content: str) -> list[types.TextContent]:
    """Save a note to persistent storage."""
    notes = load_notes()

    from datetime import datetime
    timestamp = datetime.now().isoformat()
    notes[title] = {
        "content": content,
        "created": timestamp,
        "updated": timestamp,
    }
    save_notes(notes)

    return [types.TextContent(
        type="text",
        text=f"Note '{title}' saved successfully at {timestamp}."
    )]


async def handle_list_notes(search: str = "") -> list[types.TextContent]:
    """List saved notes, optionally filtered."""
    notes = load_notes()

    if not notes:
        return [types.TextContent(type="text", text="No notes saved yet.")]

    if search:
        search_lower = search.lower()
        filtered = {
            title: data for title, data in notes.items()
            if search_lower in title.lower() or search_lower in data["content"].lower()
        }
    else:
        filtered = notes

    if not filtered:
        return [types.TextContent(type="text", text=f"No notes found matching '{search}'.")]

    lines = [f"Found {len(filtered)} note(s):\n"]
    for title, data in filtered.items():
        lines.append(f"📝 {title}")
        lines.append(f"   Created: {data['created'][:10]}")
        lines.append(f"   Content: {data['content'][:100]}{'...' if len(data['content']) > 100 else ''}")
        lines.append("")

    return [types.TextContent(type="text", text="\n".join(lines))]


# ─────────────────────────────────────────────────────────────
# Resources (optional — data the AI can read)
# ─────────────────────────────────────────────────────────────

@server.list_resources()
async def list_resources() -> list[types.Resource]:
    """Expose the notes file as a readable resource."""
    return [
        types.Resource(
            uri="notes://all",
            name="All Saved Notes",
            description="Complete list of all saved notes",
            mimeType="application/json"
        )
    ]

@server.read_resource()
async def read_resource(uri: str) -> str:
    """Return resource content when requested."""
    if uri == "notes://all":
        notes = load_notes()
        return json.dumps(notes, indent=2)
    raise ValueError(f"Unknown resource: {uri}")


# ─────────────────────────────────────────────────────────────
# Run the server
# ─────────────────────────────────────────────────────────────

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="my-tools-server",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=None,
                    experimental_capabilities={}
                )
            )
        )

if __name__ == "__main__":
    asyncio.run(main())
