"""Sessions from several home directories, and several copies of one session."""

import argparse
import json
import os
import sqlite3

import pytest

from deja import cli, config
from deja.parsers import agy, claude_code, codex, review_extract

PROJECT = "-home-me-shed"


@pytest.fixture
def homes(monkeypatch, tmp_path):
    main = tmp_path / "main"
    monkeypatch.setenv("DEJA_INDEX_PATH", str(tmp_path / "index.db"))
    monkeypatch.setenv("DEJA_EXTRA_HOMES", str(tmp_path / "servers" / "*"))
    monkeypatch.setattr(claude_code, "CLAUDE_PROJECTS_DIR", str(main / ".claude/projects"))
    monkeypatch.setattr(config, "CODEX_SESSIONS_DIR", str(main / ".codex/sessions"))
    monkeypatch.setattr(
        config, "AGY_CONVERSATIONS_DIR", str(main / ".gemini/antigravity-cli/conversations")
    )
    monkeypatch.setattr(
        review_extract, "REVIEW_SESSIONS_DIR", str(main / ".claude/reviews/sessions")
    )
    return tmp_path


def _entry(role, text):
    return {
        "type": role,
        "message": {"content": [{"type": "text", "text": text}]},
        "timestamp": "2026-03-30T10:00:00Z",
    }


def _claude(home, session, *answers):
    path = home / ".claude/projects" / PROJECT / f"{session}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [e for a in answers for e in (_entry("user", "q " + a), _entry("assistant", a))]
    path.write_text("".join(json.dumps(e) + "\n" for e in lines))
    return path


def _index(source="all"):
    cli.cmd_index(argparse.Namespace(reindex=False, source=source))


def _rows(sql, *args):
    conn = sqlite3.connect(config.get_index_path())
    try:
        return conn.execute(sql, args).fetchall()
    finally:
        conn.close()


def _answers(session):
    return [
        text.split("\n\n", 1)[-1]
        for (text,) in _rows(
            "SELECT chunk_text FROM chunks WHERE session_id = ? ORDER BY message_index",
            session,
        )
    ]


def test_every_source_is_found_in_every_home(homes, monkeypatch):
    monkeypatch.setattr(agy, "_read_metadata", lambda path: {})
    monkeypatch.setattr(agy, "_workspace", lambda meta: ("/shed", None))
    monkeypatch.setattr(agy, "_str", lambda meta, field: "")
    for name in ("one", "two"):
        for rel in (
            f".claude/projects/{PROJECT}/s-{name}.jsonl",
            f".claude/projects/{PROJECT}/s-{name}/subagents/agent-{name}.jsonl",
            f".codex/sessions/2026/01/01/r-{name}.jsonl",
            f".claude/reviews/sessions/e-{name}.md",
            f".gemini/antigravity-cli/conversations/c-{name}.db",
        ):
            path = homes / "servers" / name / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
    found = [(os.path.basename(p), project, kind) for p, project, kind in claude_code.discover()]
    assert sorted(found) == [
        ("agent-one.jsonl", PROJECT, "subagent"),
        ("agent-two.jsonl", PROJECT, "subagent"),
        ("s-one.jsonl", PROJECT, "main"),
        ("s-two.jsonl", PROJECT, "main"),
    ]
    for parser in (agy, codex, review_extract):
        assert len(list(parser.discover())) == 2, parser.SOURCE


def test_moved_session_is_indexed_once_from_the_longer_copy(homes):
    _claude(homes / "main", "moved", "alpha")
    _index()
    server = _claude(homes / "servers/one", "moved", "alpha", "beta")
    _index()
    assert _answers("moved") == ["alpha", "beta"]

    # Same state again: nothing is read a second time.
    before = _rows("SELECT id FROM chunks")
    _index()
    assert _rows("SELECT id FROM chunks") == before

    # The session goes on where it started: that copy is read from the start.
    _claude(homes / "main", "moved", "alpha", "gamma", "delta")
    _index()
    assert _answers("moved") == ["alpha", "gamma", "delta"]
    assert len(_rows("SELECT path FROM indexed_files")) == 1

    server.unlink()
    _index()
    assert _answers("moved") == ["alpha", "gamma", "delta"]


def test_removed_copy_does_not_take_the_other_ones_chunks(homes):
    server = _claude(homes / "servers/one", "moved", "alpha", "beta")
    _claude(homes / "main", "moved", "alpha")
    _index()
    server.unlink()
    _index()
    assert _answers("moved") == ["alpha"]


def test_copies_an_older_build_indexed_side_by_side_are_settled(homes):
    """Both files have a row, so either could have written the chunks."""
    long = _claude(homes / "main", "twice", "alpha", "beta")
    _index()
    short = _claude(homes / "servers/one", "twice", "other")
    stat = os.stat(short)
    conn = sqlite3.connect(config.get_index_path())
    conn.execute(
        "INSERT INTO indexed_files VALUES (?, 0, ?, ?, 'claude-code', 0)",
        (str(short), stat.st_mtime, stat.st_size),
    )
    conn.execute("UPDATE chunks SET chunk_text = 'q\n\nfrom the short copy'")
    conn.commit()
    conn.close()
    _index()
    assert _answers("twice") == ["alpha", "beta"]
    assert _rows("SELECT path FROM indexed_files") == [(str(long),)]


def test_server_sessions_are_redacted(homes):
    secret = "ghp_" + "a1B2" * 9
    _claude(homes / "servers/one", "leaky", f"token {secret}")
    _index()
    assert _answers("leaky") and secret not in "".join(_answers("leaky"))


def test_files_an_older_parser_left_empty_are_read_once_more(homes, capsys):
    path = homes / "main/.codex/sessions/2026/01/01/rollout-x.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in [
        {"type": "session_meta", "payload": {"cwd": "/shed"}},
        {"type": "response_item", "payload": {
            "type": "message", "role": "assistant",
            "content": [{"type": "output_text", "text": "shed built"}]}},
    ]))
    _claude(homes / "main", "other", "alpha")
    _index()
    other = _rows("SELECT id FROM chunks WHERE session_id = 'other'")

    # What the older build left behind: a finished file, no chunk, no stamp.
    conn = sqlite3.connect(config.get_index_path())
    conn.execute("DELETE FROM chunks WHERE session_id = 'rollout-x'")
    conn.execute("DELETE FROM meta WHERE key = 'empty_file_revision:codex'")
    conn.commit()
    conn.close()
    capsys.readouterr()

    _index()
    assert "codex: reading 1 file(s) without chunks again" in capsys.readouterr().err
    assert _answers("rollout-x") == ["shed built"]
    assert _rows("SELECT id FROM chunks WHERE session_id = 'other'") == other

    _index()
    assert "without chunks again" not in capsys.readouterr().err


def _embeds(monkeypatch):
    """Count embedded texts of the runs that follow."""
    seen = []
    model = cli.get_embedding_model()

    class Counting:
        def embed(self, texts):
            texts = list(texts)
            seen.extend(texts)
            return model.embed(texts)

    monkeypatch.setattr(cli, "get_embedding_model", Counting)
    return seen


def test_pattern_that_matches_the_main_home_causes_no_work(homes, monkeypatch):
    _claude(homes / "main", "once", "alpha")
    monkeypatch.setenv("DEJA_EXTRA_HOMES", f"{homes}/*{os.pathsep}{homes}/ma*")
    _index()
    seen = _embeds(monkeypatch)
    _index()
    assert seen == [] and _answers("once") == ["alpha"]


def test_unreadable_larger_copy_does_not_win(homes, monkeypatch):
    _claude(homes / "main", "moved", "alpha")
    _index()
    server = _claude(homes / "servers/one", "moved", "alpha", "beta")
    access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: str(p) != str(server) and access(p, mode))
    _index()
    assert _answers("moved") == ["alpha"]


def test_file_that_fails_after_stat_keeps_its_chunks(homes, monkeypatch):
    path = _claude(homes / "main", "grown", "alpha")
    _index()
    path.write_text("")  # smaller: the next run reads it from the start
    with monkeypatch.context() as m:
        def refuse(*args, **kwargs):
            raise PermissionError(13, "denied", str(path))
            yield
        m.setattr(claude_code, "parse", refuse)
        _index()
    assert _answers("grown") == ["alpha"]


def test_run_killed_between_batches_is_continued(homes, monkeypatch):
    answers = [f"answer {i}" for i in range(120)]
    _claude(homes / "main", "long", *answers)
    parse = claude_code.parse

    def killed(path, **kwargs):
        for turn in parse(path, **kwargs):
            if turn["message_index"] == 60:
                raise KeyboardInterrupt
            yield turn

    with monkeypatch.context() as m:
        m.setattr(claude_code, "parse", killed)
        with pytest.raises(KeyboardInterrupt):
            _index()
    assert len(_answers("long")) == 50
    seen = _embeds(monkeypatch)
    _index()
    assert _answers("long") == answers
    assert len(seen) == 70


def test_run_without_the_extra_homes_keeps_their_sessions(homes, monkeypatch):
    path = _claude(homes / "servers/one", "far", "alpha")
    _index()
    monkeypatch.delenv("DEJA_EXTRA_HOMES")
    _index()
    assert _answers("far") == ["alpha"]
    path.unlink()
    _index()
    assert _answers("far") == []


def test_unreadable_extract_does_not_end_the_run(homes, capsys):
    _claude(homes / "main", "fine", "alpha")
    extracts = homes / "servers/one/.claude/reviews/sessions"
    extracts.mkdir(parents=True)
    (extracts / "gone.md").symlink_to("/nonexistent/gone.md")
    _index()
    assert _answers("fine") == ["alpha"]
    assert "1 unreadable file(s) skipped" in capsys.readouterr().err


def test_run_without_the_extra_homes_does_not_cut_a_session_for_good(homes, monkeypatch):
    main = _claude(homes / "main", "both", "alpha")
    _claude(homes / "servers/one", "both", "alpha", "beta")
    _index()
    with monkeypatch.context() as m:
        m.delenv("DEJA_EXTRA_HOMES")
        _index()
        assert _answers("both") == ["alpha"]
    main.unlink()
    _index()
    assert _answers("both") == ["alpha", "beta"]


def test_longer_copy_out_of_reach_keeps_its_chunks(homes, monkeypatch):
    server = _claude(homes / "servers/one", "both", "alpha", "beta")
    _claude(homes / "main", "both", "alpha")
    _index()
    access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: str(p) != str(server) and access(p, mode))
    _index()
    assert _answers("both") == ["alpha", "beta"]


def test_readable_copy_that_outgrows_an_unreadable_one_wins(homes, monkeypatch, capsys):
    server = _claude(homes / "servers/one", "both", "alpha", "beta")
    _claude(homes / "main", "both", "alpha")
    _index()
    capsys.readouterr()
    access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: str(p) != str(server) and access(p, mode))
    _index()
    assert "1 unreadable file(s) skipped" in capsys.readouterr().err
    _claude(homes / "main", "both", "alpha", "gamma", "delta")
    _index()
    assert _answers("both") == ["alpha", "gamma", "delta"]


def test_unlistable_home_neither_ends_the_run_nor_loses_sessions(homes, monkeypatch):
    server = _claude(homes / "servers/one", "far", "alpha")
    _index()
    _claude(homes / "main", "near", "beta")
    blocked = str(server.parent.parent)
    listdir, lstat = os.listdir, os.lstat

    def refuse(real):
        def call(path, *args, **kwargs):
            if str(path).startswith(blocked):
                raise PermissionError(13, "denied", str(path))
            return real(path, *args, **kwargs)
        return call

    with monkeypatch.context() as m:
        m.setattr(os, "listdir", refuse(listdir))
        m.setattr(os, "lstat", refuse(lstat))
        _index("claude-code")
    assert _answers("near") == ["beta"] and _answers("far") == ["alpha"]


def test_codex_file_with_broken_encoding_does_not_end_the_run(homes):
    path = homes / "servers/one/.codex/sessions/2026/01/01/broken.jsonl"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xfe not text\n")
    _claude(homes / "main", "near", "beta")
    _index()
    assert _answers("near") == ["beta"]


def test_unreadable_agy_copy_is_not_replaced_by_a_shorter_one(homes, monkeypatch):
    from tests.test_parser_agy import make_conversation, planner_step, user_step

    rel = ".gemini/antigravity-cli/conversations"
    for home, count in (("servers/one", 30), ("main", 5)):
        (homes / home / rel).mkdir(parents=True)
        make_conversation(
            homes / home / rel, "c1",
            [user_step("q")] + [planner_step(f"answer {i} " + "x" * 200) for i in range(count)],
        )
    _index()
    before = _answers("c1")
    assert "answer 29" in "".join(before)
    server = str(homes / "servers/one" / rel / "c1.db")
    access = os.access
    monkeypatch.setattr(os, "access", lambda p, mode: str(p) != server and access(p, mode))
    _index()
    assert _answers("c1") == before
