import asyncio
import os
import sqlite3
import sys
import threading
from contextlib import asynccontextmanager

from fastmcp import FastMCP, Context
from fastmcp.exceptions import ToolError

from deja.db import open_db_readonly, get_meta, SCHEMA_VERSION
from deja.indexer import get_embedding_model
from deja.search import hybrid_search
from deja.config import get_index_path


def _schema_problem(conn) -> str | None:
    """Describe a schema mismatch, or None when the index is usable."""
    try:
        meta = get_meta(conn)
    except sqlite3.OperationalError:
        # An index file can exist without a schema: zero-byte, half-copied,
        # or an interrupted first run. Reads as version 0, same as the CLI.
        meta = {}
    db_version = int(meta.get("schema_version", "0"))
    if db_version == SCHEMA_VERSION:
        return None
    return (
        f"Index schema v{db_version}, expected v{SCHEMA_VERSION}. "
        "Run 'deja index' to upgrade it."
    )


class _LazyModel:
    def __init__(self):
        self._model = None
        self._lock = threading.Lock()

    def get(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    print("[deja] loading model...", file=sys.stderr)
                    self._model = get_embedding_model()
                    print("[deja] model ready", file=sys.stderr)
        return self._model


@asynccontextmanager
async def lifespan(server):
    index_path = get_index_path()
    if not os.path.exists(index_path):
        print(f"[deja] index not found at {index_path}, search will fail", file=sys.stderr)
        yield {"model": None, "index_path": None}
        return

    try:
        conn = open_db_readonly(index_path)
        try:
            problem = _schema_problem(conn)
        finally:
            conn.close()
    except sqlite3.DatabaseError as e:
        print(f"[deja] cannot open index at {index_path}: {e}", file=sys.stderr)
        yield {
            "model": None, "index_path": None,
            "unavailable": f"Index at {index_path} is unreadable ({e}). "
                           "Run 'deja index' to rebuild it.",
        }
        return

    if problem:
        # Failing here would kill the server at startup, and an MCP client
        # only reports that the connection closed. Stay up and let each tool
        # answer with something the user can act on.
        print(f"[deja] {problem}", file=sys.stderr)
        yield {"model": None, "index_path": None, "unavailable": problem}
        return

    print("[deja] ready", file=sys.stderr)
    yield {"model": _LazyModel(), "index_path": index_path, "unavailable": None}


def _index_path(ctx: Context) -> str:
    lc = ctx.lifespan_context
    if lc.get("index_path") is None:
        raise ToolError(lc.get("unavailable") or "Index not loaded. Run 'deja index' first.")
    return lc["index_path"]


async def _run(index_path: str, fn, *args):
    """Run fn(conn, *args) in a worker thread on a connection of its own.

    Tool calls run concurrently. A sqlite connection shared between them also
    shares pysqlite's statement cache, so two identical queries step the same
    statement and one of them reads the other's reset cursor (#11). Opening
    per call costs well under a millisecond next to the search itself.
    """
    def call():
        conn = open_db_readonly(index_path)
        try:
            return fn(conn, *args)
        finally:
            conn.close()

    return await asyncio.to_thread(call)


mcp = FastMCP("deja", lifespan=lifespan)


def _do_search(conn, model, query, limit=10, project=None, source=None,
               git_branch=None, git_branch_prefix=None,
               date_from=None, date_to=None, include_subagents=False):
    return hybrid_search(conn, model, query, limit=limit,
                         project=project, source=source,
                         git_branch=git_branch, git_branch_prefix=git_branch_prefix,
                         date_from=date_from, date_to=date_to,
                         include_subagents=include_subagents)


def _do_get_session(conn, session_id):
    # tool_result_text comes along because search already returns it for the
    # same chunk: without it, reading a session back is strictly poorer than
    # the search hit that pointed at it, and the tool output that carries the
    # actual answer to "what did that command say" is simply gone.
    rows = conn.execute(
        """SELECT chunk_text, tool_result_text, message_index, timestamp,
                  project_path, kind
        FROM chunks WHERE session_id = ? ORDER BY message_index, split_index""",
        (session_id,),
    ).fetchall()
    return [
        {
            "chunk_text": r[0],
            "tool_result_text": r[1] or "",
            "message_index": r[2],
            "timestamp": r[3],
            "project_path": r[4],
            "kind": r[5],
        }
        for r in rows
    ]


def _do_list_subagents(conn, session_id):
    rows = conn.execute(
        """SELECT session_id, started_at, ended_at, turn_count
           FROM sessions WHERE parent_session_id = ?
           ORDER BY started_at""",
        (session_id,),
    ).fetchall()
    return [
        {"session_id": r[0], "started_at": r[1], "ended_at": r[2], "turn_count": r[3]}
        for r in rows
    ]


def _do_get_context(conn, chunk_id, window):
    anchor = conn.execute(
        "SELECT session_id, message_index FROM chunks WHERE id = ?",
        (chunk_id,),
    ).fetchone()
    if not anchor:
        return None, []

    session_id, msg_idx = anchor
    lo = msg_idx - window
    hi = msg_idx + window

    rows = conn.execute(
        """SELECT id, chunk_text, message_index, split_index, timestamp, project_path
        FROM chunks
        WHERE session_id = ? AND message_index BETWEEN ? AND ?
        ORDER BY message_index, split_index""",
        (session_id, lo, hi),
    ).fetchall()

    return chunk_id, [
        {
            "id": r[0], "chunk_text": r[1], "message_index": r[2],
            "split_index": r[3], "timestamp": r[4], "project_path": r[5],
            "is_anchor": r[0] == chunk_id,
        }
        for r in rows
    ]


@mcp.tool()
async def search(
    query: str,
    limit: int = 10,
    project: str = None,
    source: str = None,
    git_branch: str = None,
    git_branch_prefix: str = None,
    date_from: str = None,
    date_to: str = None,
    include_subagents: bool = False,
    ctx: Context = None,
) -> list[dict]:
    """Search past AI agent sessions by meaning. Returns relevant conversation chunks with context.

    query: a whole question works as well as keywords.
    limit: how many chunks to return. Each lane looks at as many candidates
      (at least 100, at most 400).
    source: optional filter, e.g. 'claude-code', 'codex' or 'agy'.
    git_branch: filter by exact git branch captured at message time (Claude Code only for now).
    git_branch_prefix: filter by branch prefix, e.g. 'feature/' matches feature/*.
    include_subagents: also search threads a session delegated to a sub-agent.
      Off by default; turn it on for full recall when the answer likely lives
      in delegated work (research, generated code, sub-agent-only tool calls).
    """
    index_path = _index_path(ctx)
    model = await asyncio.to_thread(ctx.lifespan_context["model"].get)
    return await _run(
        index_path, _do_search, model, query, limit, project, source,
        git_branch, git_branch_prefix, date_from, date_to, include_subagents,
    )


@mcp.tool()
async def get_context(chunk_id: int, window: int = 2, ctx: Context = None) -> dict:
    """Get a chunk with surrounding context. Returns the anchor chunk and neighboring turns (±window by message_index) from the same session."""
    anchor_id, chunks = await _run(_index_path(ctx), _do_get_context, chunk_id, window)
    if anchor_id is None:
        raise ToolError(f"Chunk {chunk_id} not found in index.")
    return {"anchor_id": anchor_id, "chunks": chunks}


@mcp.tool()
async def list_subagent_threads(session_id: str, ctx: Context = None) -> list[dict]:
    """List the sub-agent threads a session delegated work to.

    Pair with a `search` hit: a result whose kind is 'subagent' carries the
    parent in `parent_session_id`, and this walks the same link the other way.
    """
    return await _run(_index_path(ctx), _do_list_subagents, session_id)


@mcp.tool()
async def get_session_chunks(session_id: str, ctx: Context = None) -> list[dict]:
    """Get indexed chunks for a session by session_id. Returns chunk_text fragments, not original messages. Long turns may be split with overlap."""
    results = await _run(_index_path(ctx), _do_get_session, session_id)
    if not results:
        raise ToolError(f"Session '{session_id}' not found in index.")
    return results
