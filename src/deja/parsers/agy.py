"""Antigravity CLI (`agy`, Gemini) conversations.

agy keeps one SQLite database per conversation in
~/.gemini/antigravity-cli/conversations/<conversation-id>.db. Each row of
`steps` is one step of the agent's trajectory, serialized as protobuf
(`exa.cortex_pb` messages). No schema ships with the CLI, so this module reads
the protobuf wire format directly and only looks at the handful of fields it
needs. The field numbers below were taken from the descriptors embedded in
the agy binary; anything else in a step is ignored, so fields added by later
agy releases do not break parsing.

A sub-agent (`invoke_subagent`) gets its own database whose trajectory
metadata names the conversation that spawned it.
"""

import glob
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Generator, Iterator

from deja import config
from deja.secrets import redact, redact_turn

SOURCE = "agy"
TOOL_RESULT_MAX = 2000
TOOL_ARGS_MAX = 200

# CortexStepType
STEP_USER_INPUT = 14
STEP_PLANNER_RESPONSE = 15
STEP_ERROR_MESSAGE = 17
STEP_SYSTEM_MESSAGE = 101  # messages from other agents, background-task notices
STEP_GENERIC = 132  # every tool execution

# CortexTrajectoryStep
F_STEP_TYPE = 1
F_STEP_METADATA = 5
F_STEP_USER_INPUT = 19
F_STEP_PLANNER_RESPONSE = 20
F_STEP_ERROR_MESSAGE = 24
F_STEP_TOOL_ERROR = 31
F_STEP_SYSTEM_MESSAGE = 114
F_STEP_GENERIC = 140
F_STEP_BACKGROUND_TASK = 148

# CortexStepMetadata
F_META_CREATED_AT = 1
F_META_MODEL_USAGE = 9
# ModelUsageStats
F_USAGE_INPUT = 2
F_USAGE_OUTPUT = 3
F_USAGE_CACHE_WRITE = 4
F_USAGE_CACHE_READ = 5

# CortexStepUserInput
F_USER_QUERY = 1
F_USER_RESPONSE = 2
F_USER_ITEMS = 3  # TextOrScopeItem.text = 1

# CortexStepPlannerResponse
F_PLAN_RESPONSE = 1
F_PLAN_TOOL_CALLS = 7
F_PLAN_MODIFIED_RESPONSE = 8
# ChatToolCall
F_CALL_NAME = 2
F_CALL_ARGS = 3

# generic step: 1 = argument entries, 2 = result (1 = output text)
F_GENERIC_RESULT = 2
F_GENERIC_OUTPUT = 1
# tool error: 2 = message
F_TOOL_ERROR_TEXT = 2
# background task: 3 = output, 4 = command line
F_TASK_OUTPUT = 3
F_TASK_COMMAND = 4
# error message step: 3 = error details, 1 = short message
F_ERROR_DETAILS = 3
F_ERROR_SHORT = 1
# system message: 1 = full rendered text
F_SYSMSG_TEXT = 1

# CortexTrajectoryMetadata
F_TRAJ_WORKSPACES = 1  # CortexWorkspaceMetadata: 1 = workspace uri, 4 = branch
F_TRAJ_PARENT = 5
F_TRAJ_WORKSPACE_URIS = 7
F_WS_URI = 1
F_WS_BRANCH = 4


class ProtobufError(ValueError):
    pass


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    result = shift = 0
    while True:
        if i >= len(buf):
            raise ProtobufError("truncated varint")
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, i
        shift += 7
        if shift > 63:
            raise ProtobufError("varint too long")


def decode(buf: bytes) -> dict[int, list]:
    """Wire-decode one protobuf message into {field_number: [values]}.

    Varints come back as int, length-delimited fields as bytes (the caller
    decides whether they hold a string or a nested message), fixed-width
    fields as raw bytes.
    """
    fields: dict[int, list] = {}
    i = 0
    n = len(buf or b"")
    while i < n:
        key, i = _varint(buf, i)
        number, wire = key >> 3, key & 7
        if number == 0:
            raise ProtobufError("field number 0")
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        elif wire == 2:
            length, i = _varint(buf, i)
            if i + length > n:
                raise ProtobufError("truncated field")
            value, i = buf[i:i + length], i + length
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        else:
            raise ProtobufError(f"unsupported wire type {wire}")
        fields.setdefault(number, []).append(value)
    return fields


def _msg(fields: dict, number: int) -> dict:
    values = fields.get(number)
    if not values or not isinstance(values[0], bytes):
        return {}
    try:
        return decode(values[0])
    except ProtobufError:
        return {}


def _str(fields: dict, number: int) -> str:
    values = fields.get(number)
    if not values or not isinstance(values[0], bytes):
        return ""
    return values[0].decode("utf-8", errors="replace")


def _int(fields: dict, number: int) -> int:
    values = fields.get(number)
    return values[0] if values and isinstance(values[0], int) else 0


def _timestamp(fields: dict) -> str:
    """google.protobuf.Timestamp -> ISO 8601 UTC with milliseconds."""
    seconds = _int(fields, 1)
    if not seconds:
        return ""
    nanos = _int(fields, 2)
    dt = datetime.fromtimestamp(seconds + nanos / 1e9, tz=timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def _uri_to_path(uri: str) -> str:
    return uri[len("file://"):] if uri.startswith("file://") else uri


def _connect(path: str) -> sqlite3.Connection:
    """Open read-only; never let a reader checkpoint or alter agy's files."""
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def _trajectory_metadata(conn: sqlite3.Connection) -> dict:
    row = conn.execute(
        "SELECT data FROM trajectory_metadata_blob WHERE id = 'main'"
    ).fetchone()
    if not row or not row[0]:
        return {}
    try:
        return decode(row[0])
    except ProtobufError:
        return {}


def _read_metadata(path: str) -> dict:
    try:
        conn = _connect(path)
        try:
            return _trajectory_metadata(conn)
        finally:
            conn.close()
    except sqlite3.Error:
        return {}


def _workspace(meta: dict) -> tuple[str, str | None]:
    """(cwd, git branch) of the conversation's first workspace."""
    ws = _msg(meta, F_TRAJ_WORKSPACES)
    cwd = _str(ws, F_WS_URI) or _str(meta, F_TRAJ_WORKSPACE_URIS)
    branch = _str(ws, F_WS_BRANCH) or None
    return (_uri_to_path(cwd) or "unknown"), branch


def discover() -> Iterator[tuple[str, str, str]]:
    for root in config.session_roots(
        config.AGY_CONVERSATIONS_DIR, ".gemini", "antigravity-cli", "conversations"
    ):
        for path in sorted(glob.iglob(os.path.join(root, "*.db"))):
            meta = _read_metadata(path)
            cwd, _ = _workspace(meta)
            kind = "subagent" if _str(meta, F_TRAJ_PARENT) else "main"
            yield path, cwd, kind


def parent_session_id(path: str) -> str | None:
    return _str(_read_metadata(path), F_TRAJ_PARENT) or None


def file_stat(path: str):
    """The database and its write-ahead log together.

    agy runs its databases in WAL mode: new steps land in `<id>.db-wal` and
    reach `<id>.db` only at a checkpoint, so the database file alone can sit
    unchanged for a whole session. An empty log holds nothing: every process
    that opens the database creates one anew, and counting its timestamp made
    each index run read all conversations again.
    """
    st = os.stat(path)
    size, mtime = st.st_size, st.st_mtime
    try:
        wal = os.stat(path + "-wal")
        if wal.st_size:
            size += wal.st_size
            mtime = max(mtime, wal.st_mtime)
    except OSError:
        pass
    return SimpleNamespace(st_size=size, st_mtime=mtime)


def completeness(path: str) -> int:
    """Number of steps. The files' size shrinks and grows with checkpoints."""
    try:
        conn = _connect(path)
        try:
            return conn.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        finally:
            conn.close()
    except sqlite3.Error:
        return -1


def _user_text(step: dict) -> str:
    ui = _msg(step, F_STEP_USER_INPUT)
    text = _str(ui, F_USER_RESPONSE) or _str(ui, F_USER_QUERY)
    if text:
        return text
    items = []
    for raw in ui.get(F_USER_ITEMS, []):
        try:
            items.append(_str(decode(raw), 1))
        except ProtobufError:
            continue
    return "\n".join(t for t in items if t)


def _system_text(step: dict) -> str:
    return _str(_msg(step, F_STEP_SYSTEM_MESSAGE), F_SYSMSG_TEXT)


def _format_tool_call(call: dict) -> str:
    name = _str(call, F_CALL_NAME) or "tool"
    args = _str(call, F_CALL_ARGS)
    return f"[Tool: {name}] {redact(args)[:TOOL_ARGS_MAX]}"


def _tool_result(step: dict) -> str:
    parts = []
    generic = _msg(step, F_STEP_GENERIC)
    output = _str(_msg(generic, F_GENERIC_RESULT), F_GENERIC_OUTPUT)
    if output:
        parts.append(output)
    error = _str(_msg(step, F_STEP_TOOL_ERROR), F_TOOL_ERROR_TEXT)
    if error:
        parts.append(f"[Error] {error}")
    task = _msg(step, F_STEP_BACKGROUND_TASK)
    if task:
        command = _str(task, F_TASK_COMMAND)
        task_out = _str(task, F_TASK_OUTPUT)
        parts.append("\n".join(p for p in (command and f"$ {command}", task_out) if p))
    return "\n".join(p for p in parts if p)


def _error_text(step: dict) -> str:
    details = _msg(_msg(step, F_STEP_ERROR_MESSAGE), F_ERROR_DETAILS)
    text = _str(details, F_ERROR_SHORT)
    return f"[Error] {text}" if text else ""


def _usage(meta: dict) -> dict:
    stats = _msg(meta, F_META_MODEL_USAGE)
    return {
        "input_tokens": _int(stats, F_USAGE_INPUT),
        "output_tokens": _int(stats, F_USAGE_OUTPUT),
        "cache_creation_tokens": _int(stats, F_USAGE_CACHE_WRITE),
        "cache_read_tokens": _int(stats, F_USAGE_CACHE_READ),
    }


def _build_turn(
    user_text: str,
    asst_parts: list[str],
    tool_parts: list[str],
    tool_names: list[str],
    usage: dict,
    git_branch: str | None,
    timestamp: str,
    message_index: int,
    completed_offset: int,
) -> dict:
    turn = {
        "user_text": user_text,
        "assistant_text": "\n\n".join(p for p in asst_parts if p),
        "tool_result_text": "\n".join(p for p in tool_parts if p),
        "timestamp": timestamp,
        "message_index": message_index,
        "completed_offset": completed_offset,
        "git_branch": git_branch,
        "usage": dict(usage),
        "tool_names": list(tool_names),
    }
    turn = redact_turn(turn)
    turn["tool_result_text"] = turn["tool_result_text"][:TOOL_RESULT_MAX]
    return turn


def parse(
    path: str, offset: int = 0, start_message_index: int = 0
) -> Generator[dict, None, None]:
    """One turn = one user input (or a message another agent sent in) plus
    every model response, tool call and tool result up to the next one.

    `offset` is a step index, not a byte offset: the step that opens the turn
    to resume from.
    """
    try:
        conn = _connect(path)
        try:
            _, git_branch = _workspace(_trajectory_metadata(conn))
            rows = conn.execute(
                "SELECT idx, step_payload FROM steps WHERE idx >= ? ORDER BY idx",
                (offset,),
            ).fetchall()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        # Unreadable now (mid-copy, locked, damaged) is not the same as gone:
        # the indexer skips OSErrors and keeps what is already indexed.
        raise OSError(f"cannot read agy conversation {path}: {exc}") from exc

    pending_user = None
    asst_parts: list[str] = []
    tool_parts: list[str] = []
    tool_names: list[str] = []
    usage = {"input_tokens": 0, "output_tokens": 0,
             "cache_creation_tokens": 0, "cache_read_tokens": 0}
    pending_ts = ""
    turn_start = offset
    message_index = start_message_index

    def has_content() -> bool:
        return bool(asst_parts or tool_parts)

    for idx, payload in rows:
        try:
            step = decode(payload or b"")
        except ProtobufError:
            continue
        step_type = _int(step, F_STEP_TYPE)
        meta = _msg(step, F_STEP_METADATA)

        if step_type in (STEP_USER_INPUT, STEP_SYSTEM_MESSAGE):
            text = _user_text(step) if step_type == STEP_USER_INPUT else _system_text(step)
            if not text:
                continue
            if pending_user is not None and has_content():
                yield _build_turn(
                    pending_user, asst_parts, tool_parts, tool_names, usage,
                    git_branch, pending_ts, message_index, idx,
                )
                message_index += 1
            pending_user = text
            asst_parts, tool_parts, tool_names = [], [], []
            usage = {k: 0 for k in usage}
            pending_ts = _timestamp(_msg(meta, F_META_CREATED_AT))
            turn_start = idx
            continue

        if pending_user is None:
            continue

        if step_type == STEP_PLANNER_RESPONSE:
            plan = _msg(step, F_STEP_PLANNER_RESPONSE)
            text = _str(plan, F_PLAN_MODIFIED_RESPONSE) or _str(plan, F_PLAN_RESPONSE)
            if text.strip():
                asst_parts.append(text.strip())
            for raw in plan.get(F_PLAN_TOOL_CALLS, []):
                try:
                    call = decode(raw)
                except ProtobufError:
                    continue
                tool_parts.append(_format_tool_call(call))
                name = _str(call, F_CALL_NAME)
                if name:
                    tool_names.append(name)
            for key, value in _usage(meta).items():
                usage[key] += value
        elif step_type == STEP_GENERIC:
            result = _tool_result(step)
            if result:
                tool_parts.append(result)
        elif step_type == STEP_ERROR_MESSAGE:
            error = _error_text(step)
            if error:
                tool_parts.append(error)
        # skip everything else: checkpoints (a summary of what is already
        # indexed), ephemeral and housekeeping steps.

    if pending_user is not None and has_content():
        turn = _build_turn(
            pending_user, asst_parts, tool_parts, tool_names, usage,
            git_branch, pending_ts, message_index, turn_start,
        )
        turn["provisional"] = True
        yield turn
