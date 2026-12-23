import json
import math
import sqlite3
from datetime import datetime, timezone

from deja.db import coarse_code_sql, serialize_f32

TIME_DECAY_ALPHA = 0.98

def fts5_escape(query: str) -> str:
    """Escape query for FTS5: token-wise AND, each token quoted."""
    tokens = query.split()
    if not tokens:
        return '""'
    escaped = ['"' + t.replace('"', '""') + '"' for t in tokens]
    return " AND ".join(escaped)

# multilingual-e5 is trained with "query: " / "passage: " in front of its
# input and loses accuracy without. The chunks in existing indexes were
# embedded without "passage: "; adding it means re-embedding all of them, so
# only the query side is prefixed here.
QUERY_PREFIX = "query: "


# Coarse-to-fine vector search (#11). A KNN over the float vectors reads
# every one of them — 3.8 GB on a 2.5M-chunk index, about a minute when the
# page cache cannot hold it. The coarse pass reads int8 codes instead (a
# quarter of the bytes) and filters on kind inside vec0, so it runs exactly
# once. Its pool is then rescored exactly against the stored floats, which
# keeps `distance` the same L2 value it always was.
#
# Measured on 2.5M production chunks with 60 real queries, recall@10 against
# the exact float search: int8 0.98 from a pool of 100. 1-bit codes are not
# an option for multilingual-e5-small, whose embeddings share one dominant
# direction (mean norm 0.93): 0.15 from a pool of 1000, 0.80 mean-centered.
RESCORE_FACTOR = 5
RESCORE_MIN = 100
# vec0 refuses k above 4096.
RESCORE_MAX = 4096

_COARSE_SQL = """
    SELECT rowid
    FROM chunks_coarse
    WHERE embedding MATCH {code} AND k = ? {kind_clause}
"""

# Driven from json_each so vec0 sees `rowid = ?` once per candidate, a point
# lookup. `rowid IN (...)` is not pushed into vec0: it walks every row and
# lets SQLite filter, half a second per query on the production index.
_RESCORE_SQL = """
    WITH exact AS (
        SELECT v.rowid AS id, vec_distance_l2(v.embedding, ?) AS distance
        FROM json_each(?) j
        JOIN chunks_vec v ON v.rowid = j.value
    )
    SELECT c.id, c.session_id, c.message_index, c.timestamp,
           c.project_path, c.chunk_text, c.tool_result_text,
           e.distance
    FROM exact e
    JOIN chunks c ON c.id = e.id
    ORDER BY e.distance
    LIMIT ?
"""


def _vector_search(
    conn, model, query: str, k: int = 20, exclude_kind: str = None
) -> list[dict]:
    query_embedding = list(model.embed([QUERY_PREFIX + query]))[0]
    blob = serialize_f32(query_embedding.tolist())
    pool = min(max(k * RESCORE_FACTOR, RESCORE_MIN), RESCORE_MAX)

    coarse_sql = _COARSE_SQL.format(
        code=coarse_code_sql("?"),
        kind_clause="AND kind != ?" if exclude_kind else "",
    )
    params = [blob, pool, exclude_kind] if exclude_kind else [blob, pool]
    candidates = [r[0] for r in conn.execute(coarse_sql, params).fetchall()]
    if not candidates:
        return []

    rows = conn.execute(_RESCORE_SQL, [blob, json.dumps(candidates), k]).fetchall()

    return [
        {
            "id": r[0], "session_id": r[1], "message_index": r[2],
            "timestamp": r[3], "project_path": r[4], "chunk_text": r[5],
            "tool_result_text": r[6], "distance": r[7],
        }
        for r in rows
    ]

def _fts_search(conn, query: str, k: int = 20, exclude_kind: str = None) -> list[dict]:
    escaped = fts5_escape(query)
    kind_clause = "AND c.kind != ?" if exclude_kind else ""
    params = [escaped, exclude_kind, k] if exclude_kind else [escaped, k]
    try:
        rows = conn.execute(
            f"""
            SELECT c.id, c.session_id, c.message_index, c.timestamp,
                   c.project_path, c.chunk_text, c.tool_result_text,
                   rank
            FROM chunks_fts f
            JOIN chunks c ON c.id = f.rowid
            WHERE chunks_fts MATCH ? {kind_clause}
            ORDER BY rank
            LIMIT ?
            """,
            params,
        ).fetchall()
    except sqlite3.OperationalError:
        return []

    return [
        {
            "id": r[0], "session_id": r[1], "message_index": r[2],
            "timestamp": r[3], "project_path": r[4], "chunk_text": r[5],
            "tool_result_text": r[6], "fts_rank": r[7],
        }
        for r in rows
    ]

def _rrf_merge(vec_results: list, fts_results: list, k: int = 60) -> list[dict]:
    scores = {}
    items = {}

    for rank, item in enumerate(vec_results):
        doc_id = item["id"]
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
        items[doc_id] = item

    for rank, item in enumerate(fts_results):
        doc_id = item["id"]
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
        if doc_id not in items:
            items[doc_id] = item

    sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
    results = []
    for doc_id in sorted_ids:
        item = items[doc_id]
        item["score"] = scores[doc_id]
        results.append(item)

    return results

def _apply_time_decay(results: list[dict], alpha: float = TIME_DECAY_ALPHA) -> list[dict]:
    now = datetime.now(timezone.utc)
    for r in results:
        ts = r.get("timestamp", "")
        if not ts:
            continue
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
            days_ago = max((now - dt).total_seconds() / 86400, 0)
            r["score"] *= alpha ** math.log1p(days_ago)
        except (ValueError, TypeError):
            pass
    results.sort(key=lambda r: r.get("score", 0), reverse=True)
    return results


def _annotate_metadata(conn, results: list[dict]) -> list[dict]:
    """Hydrate each result with source, kind, git_branch and parent session."""
    if not results:
        return results
    ids = [r["id"] for r in results]
    placeholders = ",".join("?" * len(ids))
    rows = conn.execute(
        f"""SELECT c.id, c.source, c.kind, c.git_branch, s.parent_session_id
            FROM chunks c
            LEFT JOIN sessions s ON s.session_id = c.session_id
            WHERE c.id IN ({placeholders})""",
        ids,
    ).fetchall()
    meta = {row[0]: (row[1], row[2], row[3], row[4]) for row in rows}
    for r in results:
        src, kind, branch, parent = meta.get(
            r["id"], ("claude-code", "main", None, None)
        )
        r["source"] = src
        r["kind"] = kind
        r["git_branch"] = branch
        r["parent_session_id"] = parent
    return results


# Backwards-compat alias for any external callers.
_annotate_source = _annotate_metadata


def hybrid_search(
    conn, model, query: str, limit: int = 10,
    project: str = None, date_from: str = None, date_to: str = None,
    source: str = None, git_branch: str = None, git_branch_prefix: str = None,
    time_decay: bool = False, include_subagents: bool = False,
) -> list[dict]:
    """Hybrid vector + FTS search over indexed turns.

    include_subagents: sub-agent threads are excluded by default so results
    stay on the user-facing conversation. The exclusion is pushed into both
    retrieval lanes rather than applied afterwards — sub-agent threads can
    outnumber main ones several times over, and a post-filter would let them
    consume every candidate slot before the merge.
    """
    has_filters = (
        project or date_from or date_to or source or git_branch or git_branch_prefix
    )
    k = 100 if has_filters else 20
    exclude_kind = None if include_subagents else "subagent"
    vec_results = _vector_search(conn, model, query, k=k, exclude_kind=exclude_kind)
    fts_results = _fts_search(conn, query, k=k, exclude_kind=exclude_kind)
    merged = _rrf_merge(vec_results, fts_results)
    merged = _annotate_metadata(conn, merged)

    if time_decay:
        merged = _apply_time_decay(merged)

    if project:
        merged = [r for r in merged if r.get("project_path") == project]
    if source:
        merged = [r for r in merged if r.get("source") == source]
    if git_branch:
        merged = [r for r in merged if r.get("git_branch") == git_branch]
    if git_branch_prefix:
        merged = [r for r in merged if (r.get("git_branch") or "").startswith(git_branch_prefix)]
    if date_from:
        merged = [r for r in merged if r.get("timestamp", "") >= date_from]
    if date_to:
        merged = [r for r in merged if r.get("timestamp", "") <= date_to]

    return merged[:limit]
