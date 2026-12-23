import json
import os
import tempfile

from deja.parsers import codex


def _write_jsonl(path, lines):
    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def _session_meta(cwd="C:\\proj"):
    return {
        "timestamp": "2026-03-28T00:00:00.000Z",
        "type": "session_meta",
        "payload": {
            "id": "01-test",
            "cwd": cwd,
            "originator": "codex_cli_rs",
            "cli_version": "0.116.0",
        },
    }


def _msg(role, text, ts="2026-03-28T00:00:01.000Z"):
    return {
        "timestamp": ts,
        "type": "response_item",
        "payload": {
            "type": "message",
            "role": role,
            "content": [{"type": "input_text" if role == "user" else "output_text", "text": text}],
        },
    }


def _function_call(name, args, ts="2026-03-28T00:00:02.000Z"):
    return {
        "timestamp": ts,
        "type": "response_item",
        "payload": {"type": "function_call", "name": name, "arguments": args},
    }


def _function_output(output, ts="2026-03-28T00:00:03.000Z"):
    return {
        "timestamp": ts,
        "type": "response_item",
        "payload": {"type": "function_call_output", "output": output},
    }


def _event(payload_type="task_started"):
    return {
        "timestamp": "2026-03-28T00:00:00.500Z",
        "type": "event_msg",
        "payload": {"type": payload_type},
    }


def test_basic_user_assistant_pair():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        _write_jsonl(path, [
            _session_meta(),
            _event(),
            _msg("user", "fix nginx"),
            _msg("assistant", "check the config"),
        ])
        turns = list(codex.parse(path))
        assert len(turns) == 1
        assert "fix nginx" in turns[0]["user_text"]
        assert "check the config" in turns[0]["assistant_text"]
        assert turns[0]["message_index"] == 0


def test_multi_assistant_between_users_kept():
    """Tool loop: user -> asst1 (tool plan) -> tool -> asst2 (answer) -> user2"""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        _write_jsonl(path, [
            _session_meta(),
            _msg("user", "list files"),
            _msg("assistant", "I'll run ls"),
            _function_call("shell", '{"cmd":"ls"}'),
            _function_output("file1\nfile2"),
            _msg("assistant", "found 2 files"),
            _msg("user", "next"),
            _msg("assistant", "done"),
        ])
        turns = list(codex.parse(path))
        assert len(turns) == 2
        first = turns[0]
        assert "I'll run ls" in first["assistant_text"]
        assert "found 2 files" in first["assistant_text"]
        assert "[Tool: shell]" in first["tool_result_text"]
        assert "file1" in first["tool_result_text"]


def test_developer_and_reasoning_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        _write_jsonl(path, [
            _session_meta(),
            {"timestamp": "x", "type": "response_item",
             "payload": {"type": "message", "role": "developer",
                         "content": [{"type": "input_text", "text": "system prompt"}]}},
            {"timestamp": "x", "type": "response_item",
             "payload": {"type": "reasoning", "summary": "thinking..."}},
            _msg("user", "hello"),
            _msg("assistant", "hi"),
        ])
        turns = list(codex.parse(path))
        assert len(turns) == 1
        assert "system prompt" not in turns[0]["user_text"]
        assert "thinking" not in turns[0]["assistant_text"]


def _agent_message(kind, ts="2026-03-28T00:00:01.000Z"):
    return {
        "timestamp": ts,
        "type": "response_item",
        "payload": {
            "type": "agent_message",
            "author": "/root",
            "recipient": "/root/build_shed",
            "content": [
                {
                    "type": "input_text",
                    "text": f"Message Type: {kind}\nTask name: /root/build_shed\nPayload:\n",
                },
                {"type": "encrypted_content", "encrypted_content": "opaque"},
            ],
        },
    }


def test_assistant_before_user_keeps_its_own_turn(tmp_path):
    """Work without a preceding request is indexed, apart from the next question."""
    path = str(tmp_path / "s.jsonl")
    _write_jsonl(path, [
        _session_meta(),
        _msg("assistant", "stray"),
        _msg("user", "real question"),
        _msg("assistant", "real answer"),
    ])
    turns = list(codex.parse(path))
    assert [(t["user_text"], t["assistant_text"]) for t in turns] == [
        ("", "stray"),
        ("real question", "real answer"),
    ]


def test_subagent_task_opens_a_turn(tmp_path):
    """A delegated rollout holds no user message, only agent messages."""
    path = str(tmp_path / "s.jsonl")
    _write_jsonl(path, [
        _session_meta(),
        _agent_message("NEW_TASK"),
        _msg("assistant", "shed built"),
        _agent_message("MESSAGE"),
        _msg("assistant", "door added"),
        _agent_message("NEW_TASK"),
        _msg("assistant", "shed painted"),
    ])
    turns = list(codex.parse(path))
    assert [t["assistant_text"] for t in turns] == ["shed built\n\ndoor added", "shed painted"]
    assert "/root/build_shed" in turns[0]["user_text"]
    assert "opaque" not in json.dumps(turns)


def test_rollout_without_any_request_resumes_without_duplicates(tmp_path):
    """The open turn is provisional and starts at its first line, so a resume
    replaces it instead of adding to it."""
    path = str(tmp_path / "s.jsonl")
    head = [_session_meta(), _function_call("shell", "ls"), _msg("assistant", "part one")]
    _write_jsonl(path, head)
    first, = codex.parse(path)
    assert first["provisional"] is True

    _write_jsonl(path, head + [_msg("assistant", "part two")])
    second, = codex.parse(
        path, offset=first["completed_offset"], start_message_index=first["message_index"]
    )
    assert second["message_index"] == first["message_index"]
    assert second["assistant_text"] == "part one\n\npart two"
    assert "[Tool: shell] ls" in second["tool_result_text"]


def test_subagent_rollout_is_redacted(tmp_path):
    secret = "ghp_" + "a1B2" * 9
    path = str(tmp_path / "s.jsonl")
    _write_jsonl(path, [
        _session_meta(), _agent_message("NEW_TASK"), _msg("assistant", f"token {secret}"),
        _function_output(f"token {secret}"),
    ])
    turns = list(codex.parse(path))
    assert turns and secret not in json.dumps(turns)


def test_secret_across_the_cut_is_redacted(tmp_path):
    path = str(tmp_path / "s.jsonl")
    _write_jsonl(path, [
        _session_meta(), _msg("user", "q"),
        {"type": "response_item", "payload": {
            "type": "custom_tool_call", "name": "shell",
            "input": "x" * 159 + " ghp_" + "a1B2" * 9}},
        _msg("assistant", "a"),
    ])
    turn, = codex.parse(path)
    assert "ghp_" not in turn["tool_result_text"]


def test_task_after_an_open_question_keeps_the_question(tmp_path):
    path = str(tmp_path / "s.jsonl")
    _write_jsonl(path, [
        _session_meta(), _msg("user", "build a shed"), _agent_message("NEW_TASK"),
        _msg("assistant", "done"),
    ])
    turn, = codex.parse(path)
    assert "build a shed" in turn["user_text"] and "/root/build_shed" in turn["user_text"]


def test_custom_tool_input_is_kept(tmp_path):
    path = str(tmp_path / "s.jsonl")
    _write_jsonl(path, [
        _session_meta(), _msg("user", "q"),
        {"type": "response_item", "payload": {
            "type": "custom_tool_call", "name": "apply_patch", "input": "add roof"}},
        _msg("assistant", "a"),
    ])
    turn, = codex.parse(path)
    assert "[Tool: apply_patch] add roof" in turn["tool_result_text"]


def test_user_without_assistant_not_yielded():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        _write_jsonl(path, [
            _session_meta(),
            _msg("user", "abandoned"),
        ])
        turns = list(codex.parse(path))
        assert turns == []


def test_resume_from_offset_is_idempotent():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        _write_jsonl(path, [
            _session_meta(),
            _msg("user", "u1"), _msg("assistant", "a1"),
            _msg("user", "u2"), _msg("assistant", "a2"),
            _msg("user", "u3"), _msg("assistant", "a3"),
        ])
        full = list(codex.parse(path))
        assert len(full) == 3

        first_two = []
        gen = codex.parse(path)
        try:
            for i, t in enumerate(gen):
                first_two.append(t)
                if i == 1:
                    break
        finally:
            gen.close()

        resume_offset = first_two[-1]["completed_offset"]
        resume_idx = first_two[-1]["message_index"] + 1
        rest = list(codex.parse(path, offset=resume_offset, start_message_index=resume_idx))

        combined = first_two + rest
        assert [t["message_index"] for t in combined] == [0, 1, 2]
        assert [t["user_text"] for t in combined] == [t["user_text"] for t in full]


def test_tool_output_truncated():
    huge = "x" * 5000
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        _write_jsonl(path, [
            _session_meta(),
            _msg("user", "go"),
            _function_call("shell", "{}"),
            _function_output(huge),
            _msg("assistant", "done"),
        ])
        turns = list(codex.parse(path))
        assert len(turns) == 1
        assert len(turns[0]["tool_result_text"]) <= 2000


def test_discover_walks_date_tree_and_reads_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        sessions_root = os.path.join(tmp, "2026", "03", "28")
        os.makedirs(sessions_root)
        good = os.path.join(sessions_root, "rollout-a.jsonl")
        _write_jsonl(good, [_session_meta(cwd="C:\\my\\project"), _msg("user", "x"), _msg("assistant", "y")])
        idx = os.path.join(tmp, "session_index.jsonl")
        _write_jsonl(idx, [{"some": "stale"}])

        from deja import config
        original = config.CODEX_SESSIONS_DIR
        config.CODEX_SESSIONS_DIR = tmp
        try:
            discovered = list(codex.discover())
        finally:
            config.CODEX_SESSIONS_DIR = original

        paths = [os.path.basename(p) for p, _, _ in discovered]
        cwds = [c for _, c, _ in discovered]
        assert {k for _, _, k in discovered} == {"main"}
        assert "rollout-a.jsonl" in paths
        assert "session_index.jsonl" not in paths
        assert "C:\\my\\project" in cwds


def test_discover_handles_missing_dir():
    from deja import config
    original = config.CODEX_SESSIONS_DIR
    config.CODEX_SESSIONS_DIR = "/path/that/does/not/exist/anywhere"
    try:
        assert list(codex.discover()) == []
    finally:
        config.CODEX_SESSIONS_DIR = original


def test_malformed_line_skipped():
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "s.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps(_session_meta()) + "\n")
            f.write(json.dumps(_msg("user", "hi")) + "\n")
            f.write("NOT JSON\n")
            f.write(json.dumps(_msg("assistant", "ok")) + "\n")
        turns = list(codex.parse(path))
        assert len(turns) == 1
        assert "hi" in turns[0]["user_text"]


def test_eof_turn_is_provisional_with_turn_start_offset():
    lines = [
        {"type": "session_meta", "payload": {"cwd": "/proj"}},
        {"type": "response_item", "timestamp": "2026-06-01T10:00:00Z",
         "payload": {"type": "message", "role": "user",
                     "content": [{"type": "input_text", "text": "first q"}]}},
        {"type": "response_item", "timestamp": "2026-06-01T10:00:05Z",
         "payload": {"type": "message", "role": "assistant",
                     "content": [{"type": "output_text", "text": "partial answer"}]}},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rollout.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")

        turns = list(codex.parse(path))
        assert len(turns) == 1
        assert turns[0].get("provisional") is True
        again = list(codex.parse(path, offset=turns[0]["completed_offset"],
                                 start_message_index=turns[0]["message_index"]))
        assert len(again) == 1
        assert again[0]["user_text"] == "first q"
