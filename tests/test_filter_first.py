"""Filters narrow the search itself, not its result.

A stub embeds the texts, so rank positions are exact and no model is loaded.
"""
import itertools
import re

import pytest

from deja import search
from deja.db import init_db, open_db_readonly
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


VALUES = {"project": "/p", "source": "codex", "git_branch": "fix/a", "git_branch_prefix": "fix/",
          "date_from": "2026-01-02", "date_to": "2026-01-04"}
COMBINATIONS = [dict(c) for n in range(1, 7) for c in itertools.combinations(VALUES.items(), n)]


def allowed(row, f):
    project, source, branch, ts = row
    return (("project" not in f or project == f["project"]) and ("source" not in f or source == f["source"])
            and ("git_branch" not in f or branch == f["git_branch"])
            and ("git_branch_prefix" not in f or (branch or "").startswith(f["git_branch_prefix"]))
            and ("date_from" not in f or (ts or "") >= f["date_from"]) and ("date_to" not in f or (ts or "") <= f["date_to"]))


@pytest.fixture(params=["few others", "many others"])
def mixed(conn, request, monkeypatch):
    """Rows with every mix of values; the filter on source is built two ways."""
    monkeypatch.setattr(search, "FEW_OTHERS", 10**6 if request.param == "few others" else 0)
    rows = {}
    mixes = itertools.product(("/p", "/q", None), ("codex", "claude-code"), ("fix/a", "fix/b", "FIX/a", None),
                              ("2026-01-01", "2026-01-03T10:00:00Z", "2026-01-05", None))
    for i, row in enumerate(mixes):
        rowid = add(conn, f"zeppelin {i}", 0.9 - i / 1000)
        conn.execute("UPDATE chunks SET project_path=?, source=?, git_branch=?, timestamp=? WHERE id=?", (*row, rowid))
        rows[rowid] = row
    return conn, rows


def test_every_combination_of_filters_returns_exactly_what_it_allows(mixed):
    conn, rows = mixed
    for filters in COMBINATIONS:
        for query in ("zeppelin", "something else"):
            hits = hybrid_search(conn, StubModel(), query, limit=200, **filters)
            assert {h["id"] for h in hits} == {i for i, row in rows.items() if allowed(row, filters)}, filters


def test_every_filter_is_answered_from_a_named_index(mixed):
    """On a large index reading the rows turns seconds into minutes.

    The plan alone proves nothing: it changes with the SQLite version, and a
    good one here read the whole table in production. So the index is named.
    """
    conn, _ = mixed
    for filters in COMBINATIONS:
        seen = []
        conn.set_trace_callback(seen.append)
        hybrid_search(conn, StubModel(), "zeppelin", **filters)
        conn.set_trace_callback(None)
        assert len([s for s in seen if "MATCH" in s and "temp.allowed" in s]) == 2, filters
        narrowing = [s for s in seen if s.startswith(("INSERT INTO temp.allowed", "SELECT COUNT(*) FROM (SELECT id"))]
        assert len(narrowing) == 1 + ("source" in filters), filters
        for sql in narrowing:
            assert len(re.findall(r"FROM chunks\b(?!_)", sql)) == len(re.findall(r"FROM chunks (?:c )?INDEXED BY", sql)), sql
            for *_, step in conn.execute("EXPLAIN QUERY PLAN " + sql.replace("INSERT INTO temp.allowed ", "")):
                if re.match(r"(SCAN|SEARCH) (chunks|c)\b(?!_)", step):
                    assert "COVERING INDEX" in step, step


def test_the_match_runs_once_not_once_per_allowed_chunk(conn):
    add(conn, "zeppelin", 0.9)
    seen = []
    conn.set_trace_callback(seen.append)
    hybrid_search(conn, StubModel(), "zeppelin", date_from="2026")
    conn.set_trace_callback(None)
    match = next(s for s in seen if "chunks_fts MATCH" in s)
    conn.execute("CREATE TEMP TABLE allowed (id INTEGER PRIMARY KEY)")
    plan = [step for *_, step in conn.execute("EXPLAIN QUERY PLAN " + match)]
    assert not [s for s in plan if s.startswith("SCAN f ") and "=" in s], plan  # "32:=M2" is one match per rowid


def test_filters_work_on_a_read_only_index_and_leave_nothing_behind(conn, tmp_path):
    quiet(conn)
    conn.commit()
    reader = open_db_readonly(str(tmp_path / "t.db"))
    for _ in range(2):
        assert len(hybrid_search(reader, StubModel(), "x", date_from="2026-01-01")) == 1
        assert not reader.in_transaction
    assert reader.execute("SELECT COUNT(*) FROM sqlite_temp_master").fetchone()[0] == 0


def test_a_filtered_search_does_not_commit_the_callers_work(conn):
    conn.commit()
    quiet(conn)
    assert conn.in_transaction
    hybrid_search(conn, StubModel(), "x", date_from="2026-01-01")
    conn.rollback()
    assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == 0


def test_a_source_everything_has_costs_nothing(conn):
    add(conn, "zeppelin", 0.9)
    seen = []
    conn.set_trace_callback(seen.append)
    assert len(hybrid_search(conn, StubModel(), "zeppelin", source="claude-code")) == 1
    assert not [s for s in seen if "temp.allowed" in s and "MATCH" in s]
    assert hybrid_search(conn, StubModel(), "zeppelin", source="codex") == []
