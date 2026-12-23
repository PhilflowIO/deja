import json
import math
import sqlite3
from contextlib import contextmanager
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

# How many candidates each lane contributes. The caller's limit decides, never
# less than CANDIDATES_MIN: with 20 per lane a caller asking for 100 results
# got 20-22, and most of what it was looking for sat just below the cut. The
# ceiling bounds the work one call can ask for.
CANDIDATES_MIN = 100
CANDIDATES_MAX = 400

# multilingual-e5 is trained with "query: " / "passage: " in front of its
# input and loses accuracy without. The chunks in existing indexes were
# embedded without "passage: "; adding it means re-embedding all of them, so
# only the query side is prefixed here.
QUERY_PREFIX = "query: "


def candidate_count(limit: int) -> int:
    return min(max(limit, CANDIDATES_MIN), CANDIDATES_MAX)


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
#
# Rescoring is the expensive half: vec0 stores vectors in blobs of 1.5 MB and
# walks the blob for every single lookup, close to a millisecond warm and up
# to 1.5 MB of reads cold. So the pool is the candidate count itself, not a
# multiple of it: beyond the first hundred, losing a neighbour at the very end
# of the list changes nothing, and a default search costs what it did before.
RESCORE_MIN = 100

_COARSE_SQL = """
    SELECT rowid
    FROM chunks_coarse
    WHERE embedding MATCH {code} AND k = ? {kind_clause} {id_clause}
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
    SELECT id, distance FROM exact ORDER BY distance LIMIT ?
"""


# Below this many chunks of other sources, a source filter names those to skip
# instead of listing nearly the whole index.
FEW_OTHERS = 100_000

# Every condition names its index. Left to choose, SQLite read the rows, with
# all their texts, as soon as a plan wanted sorted ids: over a minute on 3.7M
# chunks, and only in some versions of SQLite.
_BY_PROJECT_TIME = "SELECT id FROM chunks INDEXED BY idx_chunks_project_time WHERE "
_BY_SOURCE = "SELECT id FROM chunks INDEXED BY idx_chunks_source WHERE "
_BY_BRANCH = "SELECT id FROM chunks INDEXED BY idx_chunks_branch WHERE "


def _filter_sql(
    conn, project: str = None, source: str = None,
    git_branch: str = None, git_branch_prefix: str = None,
    date_from: str = None, date_to: str = None,
) -> tuple[str, list]:
    """A query for the chunk ids the filters allow, or "" if they allow all."""
    parts, params = [], []

    def add(select, group):
        clauses = [clause for clause, value in group if value]
        if clauses:
            sql = select + " AND ".join(clauses)
            parts.append(f" AND id IN ({sql})" if parts else sql)
            params.extend(value for clause, value in group if value for _ in range(clause.count("?")))

    add(_BY_PROJECT_TIME, [("project_path = ?", project), ("timestamp >= ?", date_from),
                           ("COALESCE(timestamp, '') <= ?", date_to)])
    add(_BY_BRANCH, [("git_branch = ?", git_branch),
                     ("substr(git_branch, 1, length(?)) = ?", git_branch_prefix)])
    if source:
        others = _BY_SOURCE + "(source < ? OR source > ?)"
        count = conn.execute(f"SELECT COUNT(*) FROM ({others} LIMIT ?)", (source, source, FEW_OTHERS + 1)).fetchone()[0]
        if count > FEW_OTHERS or (count and not parts):
            add(_BY_SOURCE, [("source = ?", source)])
        elif count:
            parts.append(f" AND id NOT IN ({others})")
            params += [source, source]
    return "".join(parts), params


@contextmanager
def _allowed_ids(conn, **filters):
    """The ids the filters allow, as a subquery for both lanes; "" for all.

    Both lanes search inside them. Filtering their results instead left almost
    nothing: of the 100 best chunks of all time, 0-2 fall on a given day. The
    list can hold millions of ids, so it is built once, in memory: a temporary
    table works on a read-only index and belongs to this connection alone.
    """
    sql, params = _filter_sql(conn, **filters)
    if not sql:
        yield ""
        return
    idle = not conn.in_transaction
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("DROP TABLE IF EXISTS temp.allowed")
    conn.execute("CREATE TEMP TABLE allowed (id INTEGER PRIMARY KEY)")
    try:
        conn.execute(f"INSERT INTO temp.allowed {sql}", params)
        if idle:
            conn.commit()
        yield "SELECT id FROM temp.allowed"
    finally:
        conn.execute("DROP TABLE IF EXISTS temp.allowed")


def _vector_search(
    conn, model, query: str, k: int = 20, exclude_kind: str = None,
    ids: str = "",
) -> list[dict]:
    query_embedding = list(model.embed([QUERY_PREFIX + query]))[0]
    blob = serialize_f32(query_embedding.tolist())
    pool = max(k, RESCORE_MIN)

    coarse_sql = _COARSE_SQL.format(
        code=coarse_code_sql("?"),
        kind_clause="AND kind != ?" if exclude_kind else "",
        # Unlike in a point lookup, vec0 does push `rowid IN` into a KNN.
        id_clause=f"AND rowid IN ({ids})" if ids else "",
    )
    params = [blob, pool, *([exclude_kind] if exclude_kind else [])]
    candidates = [r[0] for r in conn.execute(coarse_sql, params).fetchall()]
    if not candidates:
        return []

    rows = conn.execute(_RESCORE_SQL, [blob, json.dumps(candidates), k]).fetchall()

    return [{"id": r[0], "distance": r[1]} for r in rows]


def _fts_search(
    conn, query: str, k: int = 20, exclude_kind: str = None,
    ids: str = "",
) -> list[dict]:
    # Answered from the index alone. In the row itself `kind` sits behind both
    # texts, so reading it there means loading them for every matching row.
    kind_clause = """AND NOT EXISTS (
            SELECT 1 FROM chunks c INDEXED BY idx_chunks_kind
            WHERE c.kind = ? AND c.id = f.rowid)""" if exclude_kind else ""
    escaped = fts5_escape(query)
    # The plus keeps FTS5 from seeing the rowids: it would run the whole match
    # again for each of them.
    id_clause = f"AND +f.rowid IN ({ids})" if ids else ""
    params = [escaped, *([exclude_kind] if exclude_kind else []), k]
    try:
        rows = conn.execute(
            f"""
            SELECT f.rowid, rank
            FROM chunks_fts f
            WHERE chunks_fts MATCH ? {kind_clause} {id_clause}
            ORDER BY rank
            LIMIT ?
            """,
            params,
        ).fetchall()
    except sqlite3.OperationalError:
        return []

    return [{"id": r[0], "fts_rank": r[1]} for r in rows]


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
    """Add everything filters and callers need, except the texts."""
    if not results:
        return results
    rows = conn.execute(
        """SELECT c.id, c.session_id, c.message_index, c.timestamp, c.project_path,
                  c.source, c.kind, c.git_branch, s.parent_session_id
           FROM json_each(?) j
           JOIN chunks c ON c.id = j.value
           LEFT JOIN sessions s ON s.session_id = c.session_id""",
        (json.dumps([r["id"] for r in results]),),
    ).fetchall()
    keys = ("session_id", "message_index", "timestamp", "project_path",
            "source", "kind", "git_branch", "parent_session_id")
    meta = {row[0]: dict(zip(keys, row[1:])) for row in rows}
    return [{**r, **meta[r["id"]]} for r in results if r["id"] in meta]


def _add_texts(conn, results: list[dict]) -> list[dict]:
    """Read the texts of the results that are returned, and only those.

    Tool output can run to many kilobytes per chunk. Carrying it for every
    candidate would make memory grow with the candidate count.
    """
    for r in results:
        r["chunk_text"], r["tool_result_text"] = conn.execute(
            "SELECT chunk_text, tool_result_text FROM chunks WHERE id = ?", (r["id"],)
        ).fetchone() or ("", "")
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
    consume every candidate slot before the merge. The other filters work the
    same way, for the same reason.
    """
    k = candidate_count(limit)
    exclude_kind = None if include_subagents else "subagent"
    with _allowed_ids(
        conn, project=project, source=source, git_branch=git_branch,
        git_branch_prefix=git_branch_prefix, date_from=date_from, date_to=date_to,
    ) as ids:
        vec_results = _vector_search(conn, model, query, k=k, exclude_kind=exclude_kind, ids=ids)
        fts_results = _fts_search(conn, query, k=k, exclude_kind=exclude_kind, ids=ids)
    merged = _rrf_merge(vec_results, fts_results)
    merged = _annotate_metadata(conn, merged)

    if time_decay:
        merged = _apply_time_decay(merged)

    return _add_texts(conn, merged[:limit])
