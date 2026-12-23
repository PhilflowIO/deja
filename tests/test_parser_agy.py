import os
import sqlite3

import pytest

from deja import config
from deja.parsers import agy

# --- a minimal protobuf encoder, enough to build agy step blobs ------------


def _varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _field(number: int, value) -> bytes:
    if isinstance(value, int):
        return _varint(number << 3) + _varint(value)
    if isinstance(value, str):
        value = value.encode("utf-8")
    return _varint((number << 3) | 2) + _varint(len(value)) + value


def _msg(*fields) -> bytes:
    return b"".join(_field(n, v) for n, v in fields)


def _ts(seconds: int) -> bytes:
    return _msg((1, seconds), (2, 500_000_000))


def _meta(seconds: int, usage: tuple[int, int] | None = None) -> bytes:
    fields = [(1, _ts(seconds))]
    if usage:
        fields.append((9, _msg((1, 1533), (2, usage[0]), (3, usage[1]))))
    return _msg(*fields)


def user_step(text, seconds=1_700_000_000):
    return _msg((1, 14), (4, 3), (5, _meta(seconds)),
                (19, _msg((2, text), (3, _msg((1, text))))))


def system_step(text, seconds=1_700_000_000):
    return _msg((1, 101), (4, 3), (5, _meta(seconds)),
                (114, _msg((1, text), (3, "agent_message"))))


def planner_step(response="", tool_calls=(), thinking="", usage=None, seconds=1_700_000_001):
    plan = []
    if response:
        plan.append((1, response))
    if thinking:
        plan.append((3, thinking))
    for name, args in tool_calls:
        plan.append((7, _msg((1, "call_1"), (2, name), (3, args))))
    return _msg((1, 15), (4, 3), (5, _meta(seconds, usage)), (20, _msg(*plan)))


def tool_step(output="", error="", seconds=1_700_000_002):
    fields = [(1, 132), (4, 3), (5, _meta(seconds))]
    if error:
        fields.append((31, _msg((2, error), (3, error))))
    fields.append((140, _msg((1, _msg((1, "Path"), (2, "/x"))), (2, _msg((1, output))))))
    return _msg(*fields)


def error_step(text, seconds=1_700_000_003):
    return _msg((1, 17), (4, 3), (5, _meta(seconds)),
                (24, _msg((3, _msg((1, text), (7, 429))))))


def checkpoint_step(summary):
    return _msg((1, 23), (4, 3), (30, _msg((5, summary))))


def trajectory_metadata(cwd="/work/proj", branch="main", parent=""):
    ws = _msg((1, f"file://{cwd}"), (2, f"file://{cwd}"), (4, branch))
    fields = [(1, ws), (2, _ts(1_700_000_000)), (7, f"file://{cwd}")]
    if parent:
        fields += [(5, parent), (6, parent), (17, 1)]
    return _msg(*fields)


def make_conversation(directory, conv_id, steps, **meta_kwargs):
    path = os.path.join(directory, f"{conv_id}.db")
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE steps (idx integer PRIMARY KEY, step_type integer NOT NULL DEFAULT 0,
            status integer NOT NULL DEFAULT 0, step_payload blob, metadata blob);
        CREATE TABLE trajectory_metadata_blob (id text DEFAULT "main" PRIMARY KEY, data blob);
        """
    )
    conn.execute(
        "INSERT INTO trajectory_metadata_blob (id, data) VALUES ('main', ?)",
        (trajectory_metadata(**meta_kwargs),),
    )
    add_steps(path, steps, start=0, conn=conn)
    conn.close()
    return path


def add_steps(path, steps, start, conn=None):
    own = conn is None
    if own:
        conn = sqlite3.connect(path)
    for i, payload in enumerate(steps, start=start):
        step_type = agy.decode(payload)[1][0]
        conn.execute(
            "INSERT INTO steps (idx, step_type, status, step_payload) VALUES (?, ?, 3, ?)",
            (i, step_type, payload),
        )
    conn.commit()
    if own:
        conn.close()


# --- tests ------------------------------------------------------------------


def test_registered_and_part_of_all():
    from deja.parsers.registry import all_sources, get_parser

    assert "agy" in all_sources()
    assert get_parser("agy") is agy


def test_user_response_tools_in_one_turn(tmp_path):
    path = make_conversation(tmp_path, "c1", [
        user_step("wie heisst der lila elefant"),
        planner_step(thinking="hidden reasoning",
                     tool_calls=[("read_file", '{"Path":"/work/proj/a.txt"}')],
                     usage=(100, 10)),
        tool_step(output="file content zebra"),
        planner_step(response="Er heisst Otto.", usage=(200, 20)),
    ], branch="feat/x")

    turns = list(agy.parse(str(path)))

    assert len(turns) == 1
    t = turns[0]
    assert t["user_text"] == "wie heisst der lila elefant"
    assert t["assistant_text"] == "Er heisst Otto."
    assert "hidden reasoning" not in t["assistant_text"]
    assert "[Tool: read_file]" in t["tool_result_text"]
    assert "file content zebra" in t["tool_result_text"]
    assert t["tool_names"] == ["read_file"]
    assert t["usage"]["input_tokens"] == 300
    assert t["usage"]["output_tokens"] == 30
    assert t["git_branch"] == "feat/x"
    assert t["timestamp"] == "2023-11-14T22:13:20.500Z"
    assert t["message_index"] == 0


def test_eof_turn_is_provisional_with_turn_start_offset(tmp_path):
    path = make_conversation(tmp_path, "c2", [
        user_step("first"),
        planner_step(response="one"),
        user_step("second"),
        planner_step(response="two"),
    ])

    turns = list(agy.parse(str(path)))

    assert [t["user_text"] for t in turns] == ["first", "second"]
    assert not turns[0].get("provisional")
    assert turns[0]["completed_offset"] == 2  # resume at the next user step
    assert turns[1]["provisional"] is True
    assert turns[1]["completed_offset"] == 2  # re-read the open turn
    assert turns[1]["message_index"] == 1


def test_resume_from_offset_continues_numbering(tmp_path):
    path = make_conversation(tmp_path, "c3", [
        user_step("first"), planner_step(response="one"),
        user_step("second"), planner_step(response="two"),
    ])
    add_steps(str(path), [user_step("third"), planner_step(response="three")], start=4)

    turns = list(agy.parse(str(path), offset=2, start_message_index=1))

    assert [(t["user_text"], t["message_index"]) for t in turns] == [
        ("second", 1), ("third", 2),
    ]


def test_agent_message_opens_a_turn(tmp_path):
    path = make_conversation(tmp_path, "c4", [
        system_step("[Message] sender=parent content=Research the blue whale"),
        planner_step(response="Blue whales are large."),
    ])

    turns = list(agy.parse(str(path)))

    assert len(turns) == 1
    assert "Research the blue whale" in turns[0]["user_text"]


def test_errors_land_in_tool_text(tmp_path):
    path = make_conversation(tmp_path, "c5", [
        user_step("do it"),
        planner_step(tool_calls=[("read_file", "{}")]),
        tool_step(error="file does not exist"),
        error_step("Individual quota reached."),
    ])

    turns = list(agy.parse(str(path)))

    assert len(turns) == 1
    assert "[Error] file does not exist" in turns[0]["tool_result_text"]
    assert "[Error] Individual quota reached." in turns[0]["tool_result_text"]


def test_checkpoint_and_steps_before_user_skipped(tmp_path):
    path = make_conversation(tmp_path, "c6", [
        planner_step(response="orphan before any user input"),
        user_step("question"),
        checkpoint_step("summary of the conversation so far"),
        planner_step(response="answer"),
    ])

    turns = list(agy.parse(str(path)))

    assert len(turns) == 1
    assert turns[0]["assistant_text"] == "answer"
    assert "summary" not in turns[0]["tool_result_text"]


def test_user_without_response_not_yielded(tmp_path):
    path = make_conversation(tmp_path, "c7", [user_step("hello?")])
    assert list(agy.parse(str(path))) == []


def test_tool_output_truncated(tmp_path):
    path = make_conversation(tmp_path, "c8", [
        user_step("dump"),
        planner_step(tool_calls=[("run_command", "{}")]),
        tool_step(output="x" * 10_000),
    ])
    turn = list(agy.parse(str(path)))[0]
    assert len(turn["tool_result_text"]) == agy.TOOL_RESULT_MAX


def test_secrets_redacted(tmp_path):
    secret = "ghp_" + "a" * 36
    path = make_conversation(tmp_path, "c9", [
        user_step(f"token is {secret}"),
        planner_step(response="ok"),
    ])
    turn = list(agy.parse(str(path)))[0]
    assert secret not in turn["user_text"]


def test_unknown_fields_ignored(tmp_path):
    payload = user_step("tolerant") + _field(999, b"\x01\x02future field")
    path = make_conversation(tmp_path, "c10", [payload, planner_step(response="fine")])
    assert list(agy.parse(str(path)))[0]["user_text"] == "tolerant"


def test_unreadable_database_raises_oserror(tmp_path):
    path = tmp_path / "broken.db"
    path.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(OSError):
        list(agy.parse(str(path)))


def test_discover_reads_cwd_and_kind(tmp_path, monkeypatch):
    make_conversation(tmp_path, "main-1", [], cwd="/work/alpha")
    make_conversation(tmp_path, "sub-1", [], cwd="/work/alpha", parent="main-1")
    (tmp_path / "main-1.db-wal").write_bytes(b"")  # side files are not sessions
    monkeypatch.setattr(config, "AGY_CONVERSATIONS_DIR", str(tmp_path))

    found = {os.path.basename(p): (cwd, kind) for p, cwd, kind in agy.discover()}

    assert found == {
        "main-1.db": ("/work/alpha", "main"),
        "sub-1.db": ("/work/alpha", "subagent"),
    }
    assert agy.parent_session_id(str(tmp_path / "sub-1.db")) == "main-1"
    assert agy.parent_session_id(str(tmp_path / "main-1.db")) is None


def test_discover_handles_missing_dir(monkeypatch):
    monkeypatch.setattr(config, "AGY_CONVERSATIONS_DIR", "/path/that/does/not/exist")
    assert list(agy.discover()) == []


def test_file_stat_counts_the_write_ahead_log(tmp_path):
    path = make_conversation(tmp_path, "c11", [])
    without = agy.file_stat(str(path))
    with open(f"{path}-wal", "wb") as f:
        f.write(b"\0" * 4096)
    with_wal = agy.file_stat(str(path))
    assert with_wal.st_size == without.st_size + 4096


def test_an_empty_write_ahead_log_is_no_change(tmp_path):
    """Every process that opens the database leaves a new one behind."""
    path = make_conversation(tmp_path, "c1", [user_step("q"), planner_step("a")])
    before = agy.file_stat(path)
    wal = f"{path}-wal"
    open(wal, "w").close()
    os.utime(wal, (before.st_mtime + 60, before.st_mtime + 60))
    assert agy.file_stat(path) == before


def test_completeness_counts_steps_not_bytes(tmp_path):
    path = make_conversation(tmp_path, "c1", [user_step("q"), planner_step("a")])
    steps = agy.completeness(path)
    with open(f"{path}-wal", "w"):
        pass
    assert agy.completeness(path) == steps == 2
    assert agy.completeness(str(tmp_path / "missing.db")) == -1


def test_index_file_picks_up_steps_that_only_reached_the_wal(tmp_path):
    from deja.db import init_db
    from deja.indexer import get_embedding_model, index_file

    conn = init_db(str(tmp_path / "index.db"))
    model = get_embedding_model()
    conv_dir = tmp_path / "conversations"
    conv_dir.mkdir()
    path = make_conversation(conv_dir, "walconv", [
        user_step("first question"), planner_step(response="first answer"),
    ])

    writer = sqlite3.connect(path)
    writer.execute("PRAGMA journal_mode=WAL")
    writer.execute("PRAGMA wal_autocheckpoint=0")
    index_file(conn, model, path, "/work/proj", source="agy")
    db_size_before = os.stat(path).st_size

    add_steps(path, [user_step("second question about penguins"),
                     planner_step(response="penguins answer")], start=2, conn=writer)
    assert os.stat(path).st_size == db_size_before  # the change sits in the WAL

    index_file(conn, model, path, "/work/proj", source="agy")
    texts = [r[0] for r in conn.execute(
        "SELECT chunk_text FROM chunks WHERE session_id = 'walconv' ORDER BY message_index")]
    writer.close()

    assert any("penguins" in t for t in texts)
    assert conn.execute(
        "SELECT source FROM chunks WHERE session_id = 'walconv' LIMIT 1").fetchone()[0] == "agy"
    conn.close()
