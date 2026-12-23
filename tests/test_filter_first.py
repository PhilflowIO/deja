"""Filters narrow the search itself, not its result.

A stub embeds the texts, so rank positions are exact and no model is loaded.
"""
import pytest

from deja.db import init_db
from deja.search import hybrid_search
from tests.test_candidates import StubModel, add, texts


@pytest.fixture
def conn(tmp_path):
    c = init_db(str(tmp_path / "t.db"))
    yield c
    c.close()


def crowd(conn, n=450):
    """More close chunks than any candidate count, all outside the filters."""
    for i in range(n):
        add(conn, f"loud zeppelin {i}", 0.95 - i / 10000, session="loud", ts="2026-03-01T00:00:00Z")


def quiet(conn, **columns):
    rowid = add(conn, "the quiet zeppelin answer", 0.3, session="quiet", ts="2026-01-05T12:00:00Z")
    for name, value in columns.items():
        conn.execute(f"UPDATE chunks SET {name} = ? WHERE id = ?", (value, rowid))


@pytest.mark.parametrize("query", ["something else", "zeppelin"])
@pytest.mark.parametrize("filters,columns", [
    ({"date_from": "2026-01-05T00:00:00Z", "date_to": "2026-01-05T23:59:59Z"}, {}),
    ({"date_to": "2026-02-01T00:00:00Z"}, {}),
    ({"project": "/p/quiet"}, {"project_path": "/p/quiet"}),
    ({"source": "codex"}, {"source": "codex"}),
    ({"git_branch": "fix/quiet"}, {"git_branch": "fix/quiet"}),
    ({"git_branch_prefix": "fix/"}, {"git_branch": "fix/quiet"}),
])
def test_a_filtered_search_finds_what_an_unfiltered_one_ranks_low(conn, filters, columns, query):
    crowd(conn)
    quiet(conn, **columns)
    assert texts(hybrid_search(conn, StubModel(), query, limit=5, **filters)) == ["the quiet zeppelin answer"]


def test_a_filter_still_fills_the_limit(conn):
    crowd(conn)
    for i in range(130):
        add(conn, f"day {i}", 0.2, session=f"d{i}", ts="2026-01-05T12:00:00Z")
    hits = hybrid_search(conn, StubModel(), "x", limit=100, date_from="2026-01-05", date_to="2026-01-06")
    assert len(hits) == 100
    assert {h["timestamp"][:10] for h in hits} == {"2026-01-05"}


def test_filters_combine_with_the_subagent_exclusion(conn):
    add(conn, "sub", 0.9, kind="subagent", ts="2026-01-05T12:00:00Z")
    quiet(conn)
    day = {"date_from": "2026-01-05", "date_to": "2026-01-06"}
    assert texts(hybrid_search(conn, StubModel(), "x", **day)) == ["the quiet zeppelin answer"]
    assert len(hybrid_search(conn, StubModel(), "x", include_subagents=True, **day)) == 2


def test_a_branch_prefix_is_text_not_a_pattern(conn):
    quiet(conn, git_branch="fix/quiet")
    assert hybrid_search(conn, StubModel(), "x", git_branch_prefix="f%") == []
    assert hybrid_search(conn, StubModel(), "x", git_branch_prefix="FIX/") == []


def test_a_missing_timestamp_is_older_than_any_date(conn):
    quiet(conn, timestamp=None)
    assert hybrid_search(conn, StubModel(), "x", date_from="2026-01-01") == []
    assert len(hybrid_search(conn, StubModel(), "x", date_to="2026-01-01")) == 1


@pytest.mark.parametrize("filters", [
    {"project": "/p"}, {"source": "codex"}, {"git_branch": "b"}, {"git_branch_prefix": "b"}, {"date_from": "2026"}, {"date_to": "2027"},
    {"source": "codex", "date_from": "2026"}, {"git_branch_prefix": "b", "date_from": "2026"}, {"project": "/p", "source": "codex"},
    {"project": "/p", "source": "codex", "git_branch": "b", "git_branch_prefix": "b", "date_from": "2026", "date_to": "2027"},
])
def test_a_filter_reads_neither_texts_nor_one_match_per_chunk(conn, filters):
    """On a large index either one turns milliseconds into minutes."""
    add(conn, "zeppelin", 0.9)
    seen = []
    conn.set_trace_callback(seen.append)
    hybrid_search(conn, StubModel(), "zeppelin", **filters)
    conn.set_trace_callback(None)
    lanes = [s for s in seen if "MATCH" in s and "SELECT id FROM chunks" in s]
    assert len(lanes) == 2
    for sql in lanes:
        for *_, step in conn.execute("EXPLAIN QUERY PLAN " + sql):
            # "32:=M2" is FTS5 being asked again for every single rowid.
            assert not (step.startswith("SCAN f ") and "=" in step), step
            if step.startswith(("SCAN chunks ", "SEARCH chunks ")) or step == "SCAN chunks":
                assert "COVERING INDEX" in step, step
