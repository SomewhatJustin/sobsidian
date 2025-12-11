# sobsidian

Semantic search for Obsidian vaults using local LLMs with tool calling.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.ai) with models:
  - `nomic-embed-text` (embeddings)
  - `mistral:7b` or similar (LLM with tool support)

## Setup

```bash
python -m venv venv
source venv/bin/activate
pip install ollama

ollama pull nomic-embed-text
ollama pull mistral:7b
```

## Configuration

Set environment variables or use defaults:

| Variable | Default | Description |
|----------|---------|-------------|
| `SOBSIDIAN_VAULT` | `~/Documents/obsidian` | Path to vault |
| `SOBSIDIAN_DB` | `~/.sobsidian.db` | Database location |
| `SOBSIDIAN_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `SOBSIDIAN_LLM_MODEL` | `mistral:7b` | LLM for queries |

## Commands

```bash
# Index vault
python sobsidian.py index
python sobsidian.py index --force  # re-index all

# Query
python sobsidian.py query "your question here"
python sobsidian.py query "..." -v  # verbose (show tool calls)

# Interactive mode
python sobsidian.py chat

# Stats
python sobsidian.py stats
```

## Example

```
$ python sobsidian.py query "what did I write about habits?"

Searching: what did I write about habits?

Here are some relevant notes about habits:

1. **Atomic Habits Notes** – Key ideas: systems over goals, habit stacking, 1% improvements
2. **Morning Routine** – Your daily habits for starting the day
3. **2024 Goals** – Section on habits you wanted to build this year

$ python sobsidian.py query "find notes from last week about python"

Searching: find notes from last week about python

Found 2 recent notes mentioning Python:

- **Python Async Deep Dive** (Dec 5) – Notes on asyncio and concurrency
- **Project Ideas** (Dec 3) – Has a section on Python CLI tools
```

## How it works

1. **Index**: Embeds all markdown files using `nomic-embed-text`
2. **Query**: LLM interprets your question and calls tools (semantic search, keyword search, date filters)
3. **Respond**: LLM synthesizes results into a natural answer
