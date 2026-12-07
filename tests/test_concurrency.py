"""Concurrent MCP calls must not share sqlite state (#11).

The server used to hand one connection to every worker thread. Two searches
running at once then shared pysqlite's cached statements, and one would read
the other's reset cursor: `fetchone()` returned None mid-search.
"""
import asyncio
import json
import os
import tempfile

import pytest
from fastmcp import Client

from deja.db import init_db
from deja.indexer import get_embedding_model, index_file

TOPICS = [
    ("How do I renew the TLS certificate?", "Run certbot renew and reload nginx"),
    ("Why is the docker build slow?", "The layer cache is invalidated by COPY . ."),
    ("Where are the postgres backups?", "pg_dump runs nightly into the backup bucket"),
    ("How do I rotate the API key?", "Generate a new key and update the secret store"),
]


def _build_index(tmp: str) -> str:
    db_path = os.path.join(tmp, "index.db")
    conn = init_db(db_path)
    model = get_embedding_model()
    for n in range(12):
        question, answer = TOPICS[n % len(TOPICS)]
        path = os.path.join(tmp, f"sess-{n:03d}.jsonl")
        kind = "subagent" if n % 3 else "main"
        lines = [
            {"type": "user", "message": {"content": [{"type": "text", "text": f"{question} ({n})"}]},
             "timestamp": "2026-03-30T10:00:00Z", "uuid": "1"},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": answer}]},
             "timestamp": "2026-03-30T10:00:05Z", "uuid": "2"},
            {"type": "user", "message": {"content": [{"type": "text", "text": "thanks"}]},
             "timestamp": "2026-03-30T10:01:00Z", "uuid": "3"},
            {"type": "assistant", "message": {"content": [{"type": "text", "text": "done"}]},
             "timestamp": "2026-03-30T10:01:05Z", "uuid": "4"},
        ]
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        index_file(conn, model, path, "proj", kind=kind)
    conn.close()
    return db_path


def _ids(result) -> list[int]:
    payload = result.structured_content or {}
    rows = payload.get("result", payload)
    return [row["id"] for row in rows]


@pytest.mark.asyncio
async def test_concurrent_searches_through_the_server_all_succeed(monkeypatch):
    from deja.server import mcp

    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setenv("DEJA_INDEX_PATH", _build_index(tmp))
        queries = [q for q, _ in TOPICS]

        async with Client(mcp) as client:
            expected = {
                q: _ids(await client.call_tool("search", {"query": q, "limit": 5}))
                for q in queries
            }
            calls = [
                client.call_tool("search", {"query": q, "limit": 5})
                for _ in range(8) for q in queries
            ]
            results = await asyncio.gather(*calls, return_exceptions=True)

        failures = [r for r in results if isinstance(r, BaseException)]
        assert not failures, f"{len(failures)} of {len(results)} concurrent searches failed: {failures[0]!r}"
        for n, result in enumerate(results):
            query = queries[n % len(queries)]
            assert _ids(result) == expected[query], f"concurrent result drifted for {query!r}"
