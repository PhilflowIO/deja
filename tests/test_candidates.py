"""How deep a search looks and what the full-text lane accepts.

A stub embeds the texts, so rank positions are exact and no model is loaded.
"""
import numpy as np
import pytest

from deja import search
from deja.db import EMBEDDING_DIM, coarse_code_sql, init_db, serialize_f32
from deja.search import hybrid_search


class StubModel:
    """Every query points along the first axis; a chunk's closeness is stored with it."""

    def __init__(self):
        self.seen = []

    def embed(self, texts):
        self.seen.extend(texts)
        return [vector(1.0) for _ in texts]


def vector(closeness: float) -> np.ndarray:
    v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
    v[0], v[1] = closeness, (1 - closeness**2) ** 0.5
    return v


@pytest.fixture
def conn(tmp_path):
    c = init_db(str(tmp_path / "t.db"))
    yield c
    c.close()


def add(conn, text, closeness=0.0, session="s", tool="", kind="main", ts="2026-01-01T00:00:00Z"):
    n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    rowid = conn.execute(
        "INSERT INTO chunks (session_id, message_index, chunk_text, tool_result_text, kind, timestamp)"
        " VALUES (?, ?, ?, ?, ?, ?)", (session, n, text, tool, kind, ts)).lastrowid
    blob = serialize_f32(vector(closeness).tolist())
    conn.execute("INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)", (rowid, blob))
    conn.execute(f"INSERT INTO chunks_coarse (rowid, embedding, kind) VALUES (?, {coarse_code_sql('?')}, ?)",
                 (rowid, blob, kind))
    conn.execute("INSERT INTO chunks_fts (rowid, chunk_text, tool_result_text) VALUES (?, ?, ?)", (rowid, text, tool))
    return rowid


def texts(hits):
    return [h["chunk_text"] for h in hits]


# --- candidate depth ---------------------------------------------------------

def test_a_caller_gets_as_many_results_as_it_asked_for(conn):
    for n in range(150):
        add(conn, f"filler {n}", 0.9 - n / 1000)
    assert len(hybrid_search(conn, StubModel(), "unrelated", limit=100)) == 100
    assert len(hybrid_search(conn, StubModel(), "unrelated", limit=130)) == 130


def test_a_hit_below_the_old_cut_is_a_candidate(conn):
    """Vector rank 60 alone never beats the top, but both lanes together do."""
    for n in range(60):
        add(conn, f"filler {n}", 0.9 - n / 1000)
    add(conn, "the zeppelin landed", 0.8)
    assert texts(hybrid_search(conn, StubModel(), "zeppelin", limit=3))[0] == "the zeppelin landed"


@pytest.mark.parametrize("limit,expected", [(1, 100), (100, 100), (250, 250), (10**6, 400)])
def test_candidates_follow_the_limit_up_to_a_ceiling(limit, expected):
    assert search.candidate_count(limit) == expected


def test_only_returned_results_have_their_texts_read(conn):
    """Memory must not grow with the candidate count: tool output can be large."""
    for n in range(120):
        add(conn, f"filler {n}", 0.9 - n / 1000, tool="x" * 1000)
    conn.commit()
    statements = []
    conn.set_trace_callback(statements.append)
    hits = hybrid_search(conn, StubModel(), "unrelated", limit=5)
    conn.set_trace_callback(None)
    reads = [s for s in statements if "tool_result_text" in s and "MATCH" not in s]
    assert len(reads) == len(hits) == 5
    assert all(h["tool_result_text"] == "x" * 1000 for h in hits)


def test_filters_still_apply(conn):
    for n in range(50):
        add(conn, f"old {n}", 0.9, ts="2025-01-01T00:00:00Z")
    add(conn, "new", 0.5, session="n", ts="2026-06-01T00:00:00Z")
    hits = hybrid_search(conn, StubModel(), "unrelated", limit=10, date_from="2026-01-01")
    assert texts(hits) == ["new"]
    assert {"session_id", "source", "kind", "git_branch", "parent_session_id", "score"} <= hits[0].keys()


# --- query prefix ------------------------------------------------------------

def test_the_query_carries_the_prefix_the_model_was_trained_with(conn):
    model = StubModel()
    hybrid_search(conn, model, "nginx proxy")
    assert model.seen == ["query: nginx proxy"]


# --- full-text lane ----------------------------------------------------------

def lane(conn, query, k=20, **kw):
    ids = [h["id"] for h in search._fts_search(conn, query, k=k, **kw)]
    return [conn.execute("SELECT chunk_text FROM chunks WHERE id = ?", (i,)).fetchone()[0] for i in ids]


@pytest.fixture
def chatter(conn, monkeypatch):
    """A corpus in which "the", "we" and "server" are everywhere."""
    monkeypatch.setattr(search, "COMMON_MIN", 20, raising=False)
    for n in range(200):
        add(conn, f"the server log says we did step {n}")
    return conn


def test_a_whole_question_finds_the_chunk_with_its_rare_words(chatter):
    add(chatter, "moved the invoices to the granite cellar")
    assert lane(chatter, "Where did we put the invoices, was it the granite place?")[0] == \
        "moved the invoices to the granite cellar"


def test_common_words_alone_match_nothing(chatter):
    assert lane(chatter, "did we ever ask the server why") == []


def test_two_rare_words_together_beat_one_repeated(chatter):
    add(chatter, "granite granite granite")
    add(chatter, "a long note about many unrelated things that mentions invoices and later, "
                 "after a good deal of other text, also granite")
    assert lane(chatter, "which granite did the invoices list for the server")[0].startswith("a long note")


def test_the_rarer_word_counts_more(chatter):
    for n in range(12):
        add(chatter, f"ticket {n} closed")
    add(chatter, "zeppelin hangar")
    assert lane(chatter, "did the ticket mention the zeppelin yesterday")[0] == "zeppelin hangar"


@pytest.mark.parametrize("query,text", [
    ("why did the Rechnung matter to us", "alle Rechnungen liegen im Keller"),
    ("why did the invoices. matter to us", "we lost the invoices."),
    ("what about tor? and the rest", "we chose tor."),
    ("where are the Rechnungen kept", "die Rechnung liegt im Keller"),
])
def test_inflection_and_punctuation_do_not_hide_a_word(chatter, query, text):
    add(chatter, text)
    assert text in lane(chatter, query)


@pytest.mark.parametrize("query", ["nginx", "nginx proxy", "nginx proxy_pass timeout"])
def test_short_queries_keep_their_full_matches_first(chatter, query):
    full = [f"nginx proxy_pass proxy timeout, case {n}" for n in range(5)]
    for text in full:
        add(chatter, text)
    for n in range(5):
        add(chatter, f"nginx nginx nginx {n}")
    old = [h[0] for h in search._match_ids(chatter, search.fts5_escape(query), 20)]
    assert [h["id"] for h in search._fts_search(chatter, query)][:len(old)] == old
    assert old


def test_a_partial_match_weighs_less_than_a_full_one(chatter):
    add(chatter, "nginx proxy")
    add(chatter, "nginx alone")
    full, partial = search._fts_search(chatter, "nginx proxy")
    assert full["coverage"] == 1.0 and 0 < partial["coverage"] < 1


def test_a_partial_match_only_the_text_lane_knows_reaches_the_caller(chatter):
    """The vector lane fills every place; the hit must still get one, but not the first ten."""
    for n in range(150):
        add(chatter, f"filler {n}", 0.9 - n / 1000)
    add(chatter, "granite is in the cellar")
    question = "where was all that granite put after winter storage rearranging"
    found = texts(hybrid_search(chatter, StubModel(), question, limit=100))
    assert "granite is in the cellar" in found[10:]


def test_partial_matches_leave_out_subagents(chatter):
    add(chatter, "granite in the main thread")
    add(chatter, "granite in a sub-agent", kind="subagent")
    assert lane(chatter, "where was all that granite put", exclude_kind="subagent") == ["granite in the main thread"]


@pytest.mark.parametrize("query", ["", "???", '"', "NEAR(", "AND OR NOT", "a* ^b col:x", "- . :"])
def test_odd_queries_do_not_fail(chatter, query):
    hybrid_search(chatter, StubModel(), query, limit=5)


def test_a_word_is_not_taken_for_a_longer_one(chatter):
    add(chatter, "portfolio review")
    assert lane(chatter, "port") == []


def test_words_no_chunk_contains_are_not_searched_for(chatter, monkeypatch):
    """A pasted log is full of them, and each costs time in the ranking. They still count as unanswered."""
    add(chatter, "granite in the cellar")
    ranked, match_ids = [], search._match_ids
    monkeypatch.setattr(search, "_match_ids", lambda conn, expression, *a: ranked.append(expression) or match_ids(conn, expression, *a))
    unknown = [f"id{n:04x}ff" for n in range(50)]
    hit, = search._partial_matches(chatter, " ".join(["granite", *unknown]), 20)
    assert "granite" in ranked[0] and not any(word in ranked[0] for word in unknown)
    assert hit["coverage"] < 0.1
