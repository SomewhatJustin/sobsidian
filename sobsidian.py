#!/usr/bin/env python3
"""
sobsidian - Semantic search for Obsidian vaults using local LLMs
"""

import sqlite3
import json
import os
import sys
import argparse
from pathlib import Path
from datetime import datetime, timedelta
import ollama

# Configuration (override with environment variables)
VAULT_PATH = Path(os.environ.get("SOBSIDIAN_VAULT", Path.home() / "Documents" / "obsidian"))
DB_PATH = Path(os.environ.get("SOBSIDIAN_DB", Path.home() / ".sobsidian.db"))
EMBED_MODEL = os.environ.get("SOBSIDIAN_EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.environ.get("SOBSIDIAN_LLM_MODEL", "mistral:7b")

# --- Database Setup ---

def init_db():
    """Initialize SQLite database with schema."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY,
            path TEXT UNIQUE,
            title TEXT,
            content TEXT,
            modified REAL,
            embedding BLOB
        )
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_modified ON notes(modified)")
    conn.commit()
    return conn

def get_db():
    return sqlite3.connect(DB_PATH)

# --- Embedding ---

def get_embedding(text: str) -> list[float]:
    """Get embedding vector for text using Ollama."""
    # Truncate to avoid token limits, skip empty text
    text = text.strip()[:8000]
    if not text:
        text = "empty note"
    response = ollama.embed(model=EMBED_MODEL, input=text)
    return response.embeddings[0]

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(x * x for x in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)

# --- Indexing ---

def index_vault(force: bool = False):
    """Index all markdown files in the vault."""
    conn = init_db()
    cursor = conn.cursor()

    md_files = list(VAULT_PATH.rglob("*.md"))
    # Skip hidden directories
    md_files = [f for f in md_files if not any(p.startswith('.') for p in f.parts)]

    print(f"Found {len(md_files)} markdown files")

    indexed = 0
    skipped = 0

    for i, filepath in enumerate(md_files):
        rel_path = str(filepath.relative_to(VAULT_PATH))
        modified = filepath.stat().st_mtime

        # Check if already indexed and up-to-date
        if not force:
            cursor.execute("SELECT modified FROM notes WHERE path = ?", (rel_path,))
            row = cursor.fetchone()
            if row and row[0] >= modified:
                skipped += 1
                continue

        # Read content
        try:
            content = filepath.read_text(encoding='utf-8')
        except Exception as e:
            print(f"  Error reading {rel_path}: {e}")
            continue

        # Get title (first heading or filename)
        title = filepath.stem
        for line in content.split('\n'):
            if line.startswith('# '):
                title = line[2:].strip()
                break

        # Generate embedding
        print(f"  [{i+1}/{len(md_files)}] Indexing: {rel_path[:60]}...")
        try:
            embedding = get_embedding(content)
            embedding_blob = json.dumps(embedding).encode('utf-8')
        except Exception as e:
            print(f"    Error embedding: {e}")
            continue

        # Upsert
        cursor.execute("""
            INSERT INTO notes (path, title, content, modified, embedding)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                title = excluded.title,
                content = excluded.content,
                modified = excluded.modified,
                embedding = excluded.embedding
        """, (rel_path, title, content, modified, embedding_blob))

        indexed += 1

        # Commit every 10 files
        if indexed % 10 == 0:
            conn.commit()

    conn.commit()
    conn.close()
    print(f"\nDone! Indexed: {indexed}, Skipped (up-to-date): {skipped}")

# --- Tools ---

def tool_semantic_search(query: str, limit: int = 5) -> list[dict]:
    """Search notes by semantic similarity."""
    conn = get_db()
    cursor = conn.cursor()

    query_embedding = get_embedding(query)

    cursor.execute("SELECT path, title, content, modified, embedding FROM notes")
    rows = cursor.fetchall()
    conn.close()

    results = []
    for path, title, content, modified, embedding_blob in rows:
        embedding = json.loads(embedding_blob.decode('utf-8'))
        score = cosine_similarity(query_embedding, embedding)
        results.append({
            'path': path,
            'title': title,
            'snippet': content[:300].replace('\n', ' '),
            'modified': datetime.fromtimestamp(modified).isoformat(),
            'score': round(score, 4)
        })

    results.sort(key=lambda x: x['score'], reverse=True)
    return results[:limit]

def tool_filter_by_date(days_ago: int = 7) -> list[dict]:
    """Get notes modified within the last N days."""
    conn = get_db()
    cursor = conn.cursor()

    cutoff = (datetime.now() - timedelta(days=days_ago)).timestamp()
    cursor.execute("""
        SELECT path, title, modified FROM notes
        WHERE modified >= ?
        ORDER BY modified DESC
    """, (cutoff,))
    rows = cursor.fetchall()
    conn.close()

    return [
        {'path': r[0], 'title': r[1], 'modified': datetime.fromtimestamp(r[2]).isoformat()}
        for r in rows
    ]

def tool_get_note(path: str) -> dict:
    """Get full content of a note by path."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT path, title, content, modified FROM notes WHERE path = ?", (path,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return {'error': f'Note not found: {path}'}

    return {
        'path': row[0],
        'title': row[1],
        'content': row[2],
        'modified': datetime.fromtimestamp(row[3]).isoformat()
    }

def tool_list_recent(limit: int = 10) -> list[dict]:
    """List most recently modified notes."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT path, title, modified FROM notes
        ORDER BY modified DESC LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()

    return [
        {'path': r[0], 'title': r[1], 'modified': datetime.fromtimestamp(r[2]).isoformat()}
        for r in rows
    ]

def tool_keyword_search(keyword: str, limit: int = 10) -> list[dict]:
    """Search notes by exact keyword match."""
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute("SELECT path, title, content, modified FROM notes")
    rows = cursor.fetchall()
    conn.close()

    results = []
    keyword_lower = keyword.lower()
    for path, title, content, modified in rows:
        if keyword_lower in content.lower() or keyword_lower in title.lower():
            # Find snippet around keyword
            idx = content.lower().find(keyword_lower)
            if idx >= 0:
                start = max(0, idx - 50)
                end = min(len(content), idx + len(keyword) + 50)
                snippet = '...' + content[start:end].replace('\n', ' ') + '...'
            else:
                snippet = content[:100].replace('\n', ' ')

            results.append({
                'path': path,
                'title': title,
                'snippet': snippet,
                'modified': datetime.fromtimestamp(modified).isoformat()
            })

    return results[:limit]

# Tool definitions for Ollama
TOOLS = [
    {
        'type': 'function',
        'function': {
            'name': 'semantic_search',
            'description': 'Search notes by meaning/topic. Use for finding notes about a subject or concept.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'query': {
                        'type': 'string',
                        'description': 'What to search for (describe the topic or concept)'
                    },
                    'limit': {
                        'type': 'integer',
                        'description': 'Max results to return (default 5)'
                    }
                },
                'required': ['query']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'filter_by_date',
            'description': 'Get notes modified within the last N days. Use when user mentions time like "recently", "last week", "few days ago".',
            'parameters': {
                'type': 'object',
                'properties': {
                    'days_ago': {
                        'type': 'integer',
                        'description': 'Number of days to look back (default 7)'
                    }
                },
                'required': []
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'get_note',
            'description': 'Get the full content of a specific note. Use after finding a note to read its details.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'path': {
                        'type': 'string',
                        'description': 'The path to the note file'
                    }
                },
                'required': ['path']
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'list_recent',
            'description': 'List the most recently modified notes.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'limit': {
                        'type': 'integer',
                        'description': 'How many notes to list (default 10)'
                    }
                },
                'required': []
            }
        }
    },
    {
        'type': 'function',
        'function': {
            'name': 'keyword_search',
            'description': 'Search for exact keyword/phrase matches. Use when user wants to find specific words or quotes.',
            'parameters': {
                'type': 'object',
                'properties': {
                    'keyword': {
                        'type': 'string',
                        'description': 'The exact keyword or phrase to search for'
                    },
                    'limit': {
                        'type': 'integer',
                        'description': 'Max results (default 10)'
                    }
                },
                'required': ['keyword']
            }
        }
    }
]

# Map tool names to functions
TOOL_FUNCTIONS = {
    'semantic_search': tool_semantic_search,
    'filter_by_date': tool_filter_by_date,
    'get_note': tool_get_note,
    'list_recent': tool_list_recent,
    'keyword_search': tool_keyword_search,
}

# --- Agent ---

def run_agent(user_query: str, verbose: bool = False) -> str:
    """Run the agent loop with tool calling."""

    messages = [
        {
            'role': 'system',
            'content': f"""You are a helpful assistant that searches through the user's personal notes (Obsidian vault).
Today is {datetime.now().strftime('%Y-%m-%d')}.

Your job:
1. Understand what the user is looking for
2. Use the available tools to search their notes
3. Provide a helpful, concise answer based on what you find

Always search before answering. If you can't find relevant notes, say so.
Be concise in your final answer. Reference specific notes when relevant."""
        },
        {'role': 'user', 'content': user_query}
    ]

    # Agent loop - max 5 iterations
    for i in range(5):
        if verbose:
            print(f"\n[Agent iteration {i+1}]")

        response = ollama.chat(
            model=LLM_MODEL,
            messages=messages,
            tools=TOOLS
        )

        assistant_message = response['message']

        # Check for tool calls
        if 'tool_calls' in assistant_message and assistant_message['tool_calls']:
            messages.append(assistant_message)

            for tool_call in assistant_message['tool_calls']:
                tool_name = tool_call['function']['name']
                tool_args = tool_call['function']['arguments']

                if verbose:
                    print(f"  Calling: {tool_name}({tool_args})")

                # Execute tool
                if tool_name in TOOL_FUNCTIONS:
                    try:
                        result = TOOL_FUNCTIONS[tool_name](**tool_args)
                        result_str = json.dumps(result, indent=2)
                        # Truncate if too long
                        if len(result_str) > 4000:
                            result_str = result_str[:4000] + "\n... (truncated)"
                    except Exception as e:
                        result_str = json.dumps({'error': str(e)})
                else:
                    result_str = json.dumps({'error': f'Unknown tool: {tool_name}'})

                if verbose:
                    print(f"  Result: {result_str[:200]}...")

                messages.append({
                    'role': 'tool',
                    'content': result_str
                })
        else:
            # No tool calls - we have the final answer
            return assistant_message.get('content', 'No response generated.')

    return "I couldn't complete the search after several attempts."

# --- CLI ---

def main():
    parser = argparse.ArgumentParser(description='Semantic search for your Obsidian vault')
    subparsers = parser.add_subparsers(dest='command', help='Commands')

    # Index command
    index_parser = subparsers.add_parser('index', help='Index the vault')
    index_parser.add_argument('--force', '-f', action='store_true', help='Re-index all files')

    # Query command
    query_parser = subparsers.add_parser('query', help='Search your notes')
    query_parser.add_argument('question', nargs='*', help='Your question')
    query_parser.add_argument('--verbose', '-v', action='store_true', help='Show agent thinking')

    # Interactive mode
    subparsers.add_parser('chat', help='Interactive chat mode')

    # Stats
    subparsers.add_parser('stats', help='Show index statistics')

    args = parser.parse_args()

    if args.command == 'index':
        index_vault(force=args.force)

    elif args.command == 'query':
        if not args.question:
            print("Usage: sobsidian query <your question>")
            sys.exit(1)
        question = ' '.join(args.question)
        print(f"\nSearching: {question}\n")
        answer = run_agent(question, verbose=args.verbose)
        print(f"\n{answer}")

    elif args.command == 'chat':
        print("sobsidian - Interactive mode (type 'quit' to exit)\n")
        while True:
            try:
                question = input("\nYou: ").strip()
                if question.lower() in ('quit', 'exit', 'q'):
                    break
                if not question:
                    continue
                answer = run_agent(question)
                print(f"\nAssistant: {answer}")
            except KeyboardInterrupt:
                print("\nBye!")
                break

    elif args.command == 'stats':
        if not DB_PATH.exists():
            print("No index found. Run 'sobsidian index' first.")
            sys.exit(1)
        conn = get_db()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM notes")
        count = cursor.fetchone()[0]
        cursor.execute("SELECT MIN(modified), MAX(modified) FROM notes")
        min_mod, max_mod = cursor.fetchone()
        conn.close()
        print(f"Indexed notes: {count}")
        if min_mod:
            print(f"Oldest: {datetime.fromtimestamp(min_mod).strftime('%Y-%m-%d')}")
            print(f"Newest: {datetime.fromtimestamp(max_mod).strftime('%Y-%m-%d')}")

    else:
        parser.print_help()

if __name__ == '__main__':
    main()
