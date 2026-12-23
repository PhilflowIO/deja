import json
import math
import re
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
    SELECT id, distance FROM exact ORDER BY distance LIMIT ?
"""


def _vector_search(
    conn, model, query: str, k: int = 20, exclude_kind: str = None
) -> list[dict]:
    query_embedding = list(model.embed([QUERY_PREFIX + query]))[0]
    blob = serialize_f32(query_embedding.tolist())
    pool = max(k, RESCORE_MIN)

    coarse_sql = _COARSE_SQL.format(
        code=coarse_code_sql("?"),
        kind_clause="AND kind != ?" if exclude_kind else "",
    )
    params = [blob, pool, exclude_kind] if exclude_kind else [blob, pool]
    candidates = [r[0] for r in conn.execute(coarse_sql, params).fetchall()]
    if not candidates:
        return []

    rows = conn.execute(_RESCORE_SQL, [blob, json.dumps(candidates), k]).fetchall()

    return [{"id": r[0], "distance": r[1]} for r in rows]


# Full-text lane. Chunks holding every word of the query come first, exactly
# as they always did. A whole question almost never has such a chunk, so the
# remaining places go to chunks holding its rare words, each weighted by the
# share of the query it covers.
#
# A word found in more than COMMON_SHARE of the chunks says nothing about what
# is being asked and is left out, whatever the language; counting stops at
# that many rows, so the check costs the same for "the" as for a rare word.
COMMON_SHARE = 0.02
COMMON_MIN = 1000
# Rows the partial match may rank per query, rarest words first.
MATCH_BUDGET = 100_000
MAX_TERMS = 8
# Partial matches are picked by bm25, then ordered by coverage.
PARTIAL_OVERSAMPLE = 3
# In the merge a partial match weighs from this up to 1, by coverage. Lower, and
# a chunk only this lane knows loses to every vector candidate; higher, and a
# single shared word pushes into a default search of ten.
PARTIAL_FLOOR = 0.5
# The tokenizer keeps these inside words, so "server." is not "server".
_EDGE_CHARS = "-._/:"
# Inflections tried for each word, German and English. A prefix match would
# need no list, but it reads every word sharing the prefix, a cost that grows
# with the index, and it takes "portfolio" for "port".
_ENDINGS = ("ern", "en", "er", "es", "em", "e", "n", "s")
_STEM_MIN_LENGTH = 4


def _query_words(query: str) -> list[str]:
    words = re.findall(r"[\w\-./:]+", query)
    words = [w.strip(_EDGE_CHARS) for w in words]
    return list(dict.fromkeys(w.lower() for w in words if any(c.isalnum() for c in w)))


def _word_match(word: str) -> str:
    """FTS5 expression for a word, its inflections and trailing punctuation."""
    forms = [word]
    if len(word) >= _STEM_MIN_LENGTH:
        ending = next((e for e in _ENDINGS if word.endswith(e) and len(word) - len(e) >= _STEM_MIN_LENGTH), "")
        stems = dict.fromkeys((word, word[:len(word) - len(ending)]))
        forms += [stem + e for stem in stems for e in ("", *_ENDINGS)]
    return "(" + " OR ".join(f'"{f}{mark}"' for f in dict.fromkeys(forms) for mark in ("", ".", ":")) + ")"


def _informative_words(conn, query: str) -> tuple[dict[str, float], float]:
    """Words worth matching on, with their weight (rarer is heavier), and the
    weight of the whole query.

    A word no chunk contains is not searched for: it cannot match, and a pasted
    log holds hundreds, each making the ranking slower. It counts in the weight
    of the query, which tells how much of the question is left unanswered.
    """
    total = conn.execute("SELECT MAX(rowid) FROM chunks").fetchone()[0] or 0
    ceiling = max(COMMON_MIN, int(total * COMMON_SHARE))
    counts = {}
    for word in _query_words(query):
        rows = conn.execute(
            "SELECT COUNT(*) FROM (SELECT 1 FROM chunks_fts"
            " WHERE chunks_fts MATCH ? LIMIT ?)",
            (_word_match(word), ceiling + 1),
        ).fetchone()[0]
        if rows <= ceiling:
            counts[word] = rows
    present = sorted((w for w in counts if counts[w]), key=counts.get)[:MAX_TERMS]
    while len(present) > 1 and sum(counts[w] for w in present) > MATCH_BUDGET:
        present.pop()
    if not present:
        return {}, 0.0
    weights = {w: math.log(1 + (total + 1) / (counts[w] + 1)) for w in present}
    absent = sum(1 for w in counts if not counts[w])
    return weights, sum(weights.values()) + absent * math.log(2 + total)


def _match_ids(conn, expression: str, k: int, exclude_kind: str = None) -> list[tuple]:
    # Answered from the index alone. In the row itself `kind` sits behind both
    # texts, so reading it there means loading them for every matching row.
    kind_clause = """AND NOT EXISTS (
            SELECT 1 FROM chunks c INDEXED BY idx_chunks_kind
            WHERE c.kind = ? AND c.id = f.rowid)""" if exclude_kind else ""
    params = [expression, exclude_kind, k] if exclude_kind else [expression, k]
    return conn.execute(
        f"""
        SELECT f.rowid, rank
        FROM chunks_fts f
        WHERE chunks_fts MATCH ? {kind_clause}
        ORDER BY rank
        LIMIT ?
        """,
        params,
    ).fetchall()


def _partial_matches(conn, query: str, k: int, exclude_kind: str = None) -> list[dict]:
    weights, total = _informative_words(conn, query)
    if not weights:
        return []
    expression = " OR ".join(_word_match(w) for w in weights)
    ranks = dict(_match_ids(conn, expression, k * PARTIAL_OVERSAMPLE, exclude_kind))
    covered = dict.fromkeys(ranks, 0.0)
    ids = json.dumps(list(ranks))
    for word, weight in weights.items():
        for (rowid,) in conn.execute(
            # The plus keeps SQLite from starting one full-text query per id.
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?"
            " AND +rowid IN (SELECT value FROM json_each(?))",
            (_word_match(word), ids),
        ):
            covered[rowid] += weight
    order = sorted(ranks, key=lambda rowid: (-covered[rowid], ranks[rowid]))
    return [
        {"id": i, "fts_rank": ranks[i], "coverage": covered[i] / total}
        for i in order[:k]
    ]


def _fts_search(conn, query: str, k: int = 20, exclude_kind: str = None) -> list[dict]:
    try:
        hits = [
            {"id": rowid, "fts_rank": rank, "coverage": 1.0}
            for rowid, rank in _match_ids(conn, fts5_escape(query), k, exclude_kind)
        ]
    except sqlite3.OperationalError:
        hits = []
    if len(hits) >= k:
        return hits
    seen = {h["id"] for h in hits}
    try:
        partial = _partial_matches(conn, query, k, exclude_kind)
    except sqlite3.OperationalError:
        partial = []
    return (hits + [h for h in partial if h["id"] not in seen])[:k]


def _rrf_merge(vec_results: list, fts_results: list, k: int = 60) -> list[dict]:
    scores = {}
    items = {}

    for rank, item in enumerate(vec_results):
        doc_id = item["id"]
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
        items[doc_id] = item

    for rank, item in enumerate(fts_results):
        doc_id = item["id"]
        weight = PARTIAL_FLOOR + (1 - PARTIAL_FLOOR) * item.get("coverage", 1.0)
        scores[doc_id] = scores.get(doc_id, 0) + weight / (k + rank + 1)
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
    consume every candidate slot before the merge.
    """
    k = candidate_count(limit)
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
        merged = [r for r in merged if (r.get("timestamp") or "") >= date_from]
    if date_to:
        merged = [r for r in merged if (r.get("timestamp") or "") <= date_to]

    return _add_texts(conn, merged[:limit])
