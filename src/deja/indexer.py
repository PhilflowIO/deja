import os
import sys
from itertools import islice
from types import SimpleNamespace
from fastembed import TextEmbedding
from fastembed.text.text_embedding import PoolingType, ModelSource
from deja.db import coarse_code_sql, serialize_f32, EMBEDDING_DIM, EMBEDDING_MODEL
from deja.parsers.base import completeness as _completeness
from deja.parsers.base import file_stat as _file_stat
from deja.parsers.base import parent_session_id as _parent_session_id
from deja.parsers.registry import get_parser
from deja.chunker import make_chunks

# 32 keeps a laptop responsive while indexing in the background. A bulk
# rebuild on a GPU wants far more per call, hence the override.
EMBED_BATCH_SIZE = int(os.environ.get("DEJA_EMBED_BATCH", "32"))
TURNS_PER_BATCH = 50


# Chunks vary in length, so every batch is a new input shape. CUDA's default
# arena answers that by extending in ever larger blocks and eventually fails to
# find a contiguous one — surfacing as a failed allocation for a buffer far
# smaller than the card's free memory, tens of thousands of chunks into a run.
# Requesting exactly what is needed trades a little speed for a rebuild that
# finishes.
CUDA_PROVIDER_OPTIONS = {"arena_extend_strategy": "kSameAsRequested"}


def _with_provider_options(name: str):
    """Pair a provider with the options it needs, in onnxruntime's tuple form."""
    if name == "CUDAExecutionProvider":
        options = dict(CUDA_PROVIDER_OPTIONS)
        mem_gb = os.environ.get("DEJA_EMBED_GPU_MEM_GB")
        if mem_gb:
            options["gpu_mem_limit"] = int(float(mem_gb) * 1024**3)
        return (name, options)
    return name


def _embedding_runtime() -> dict:
    """How fastembed should execute, from the environment.

    Empty by default, i.e. fastembed's own CPU behaviour. The GPU path needs
    `fastembed-gpu` installed alongside a matching CUDA runtime, so it is
    opt-in rather than detected: silently falling back to CPU on a machine
    where the caller asked for a GPU would turn a two-hour rebuild into a
    two-day one with nothing in the log to say why.
    """
    opts: dict = {}
    providers = os.environ.get("DEJA_EMBED_PROVIDERS")
    if providers:
        opts["providers"] = [
            _with_provider_options(p.strip())
            for p in providers.split(",")
            if p.strip()
        ]
    device_ids = os.environ.get("DEJA_EMBED_DEVICE_IDS")
    if device_ids:
        opts["device_ids"] = [int(d) for d in device_ids.split(",") if d.strip()]
    threads = os.environ.get("DEJA_EMBED_THREADS")
    if threads:
        opts["threads"] = int(threads)
    return opts


def get_embedding_model() -> TextEmbedding:
    try:
        TextEmbedding.add_custom_model(
            model=EMBEDDING_MODEL,
            pooling=PoolingType.MEAN,
            normalization=True,
            sources=ModelSource(hf=EMBEDDING_MODEL),
            dim=EMBEDDING_DIM,
            model_file="onnx/model.onnx",
        )
    except ValueError:
        pass  # already registered
    return TextEmbedding(model_name=EMBEDDING_MODEL, **_embedding_runtime())

def check_needs_reindex(conn, path: str, stat_result=None) -> bool | str:
    row = conn.execute(
        "SELECT last_offset, last_mtime, last_size FROM indexed_files WHERE path = ?",
        (path,),
    ).fetchone()
    if row is None:
        return "full"

    last_offset, last_mtime, last_size = row
    stat = stat_result if stat_result is not None else os.stat(path)
    current_size = stat.st_size
    current_mtime = stat.st_mtime

    if current_size < last_offset:
        return "full"
    if current_mtime != last_mtime and current_size == last_size:
        return "full"
    if current_mtime == last_mtime and current_size == last_size:
        return False
    return "incremental"

def _delete_file_chunks(conn, session_id: str):
    chunk_ids = conn.execute(
        "SELECT id FROM chunks WHERE session_id = ?", (session_id,)
    ).fetchall()
    for (cid,) in chunk_ids:
        conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (cid,))
        conn.execute("DELETE FROM chunks_coarse WHERE rowid = ?", (cid,))
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
    conn.execute("DELETE FROM chunks WHERE session_id = ?", (session_id,))
    # analytics pre-aggregates reset on full reindex (incremental tolerates drift)
    conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM tool_calls WHERE session_id = ?", (session_id,))


def _upsert_session(conn, session_id: str, source: str, project_path: str, turn: dict,
                    kind: str = "main", parent_session_id: str = None):
    usage = turn.get("usage") or {}
    ts = turn.get("timestamp", "")
    conn.execute(
        """INSERT INTO sessions (
              session_id, source, kind, parent_session_id, project_path,
              started_at, ended_at, turn_count,
              input_tokens, output_tokens, cache_creation_tokens, cache_read_tokens
           )
           VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
           ON CONFLICT(session_id) DO UPDATE SET
              project_path = COALESCE(sessions.project_path, excluded.project_path),
              parent_session_id = COALESCE(
                  sessions.parent_session_id, excluded.parent_session_id),
              started_at = CASE
                  WHEN sessions.started_at IS NULL OR excluded.started_at < sessions.started_at
                  THEN excluded.started_at ELSE sessions.started_at END,
              ended_at = CASE
                  WHEN sessions.ended_at IS NULL OR excluded.ended_at > sessions.ended_at
                  THEN excluded.ended_at ELSE sessions.ended_at END,
              turn_count = sessions.turn_count + 1,
              input_tokens = sessions.input_tokens + excluded.input_tokens,
              output_tokens = sessions.output_tokens + excluded.output_tokens,
              cache_creation_tokens = sessions.cache_creation_tokens + excluded.cache_creation_tokens,
              cache_read_tokens = sessions.cache_read_tokens + excluded.cache_read_tokens
        """,
        (
            session_id, source, kind, parent_session_id, project_path, ts, ts,
            int(usage.get("input_tokens", 0) or 0),
            int(usage.get("output_tokens", 0) or 0),
            int(usage.get("cache_creation_tokens", 0) or 0),
            int(usage.get("cache_read_tokens", 0) or 0),
        ),
    )


def _upsert_tool_calls(conn, session_id: str, tool_names: list):
    for name in tool_names or []:
        if not name:
            continue
        conn.execute(
            """INSERT INTO tool_calls (session_id, tool_name, call_count) VALUES (?, ?, 1)
               ON CONFLICT(session_id, tool_name) DO UPDATE SET call_count = call_count + 1""",
            (session_id, name),
        )

def _delete_chunks_from(conn, session_id: str, from_index: int):
    ids = conn.execute(
        "SELECT id FROM chunks WHERE session_id = ? AND message_index >= ?",
        (session_id, from_index),
    ).fetchall()
    for (cid,) in ids:
        conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (cid,))
        conn.execute("DELETE FROM chunks_coarse WHERE rowid = ?", (cid,))
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
    conn.execute(
        "DELETE FROM chunks WHERE session_id = ? AND message_index >= ?",
        (session_id, from_index),
    )

def _get_resume_state(conn, session_id: str, path: str) -> tuple[int, int]:
    row = conn.execute(
        "SELECT last_offset, next_message_index FROM indexed_files WHERE path = ?",
        (path,),
    ).fetchone()
    if row is None:
        return 0, 0
    offset = row[0]
    if row[1] is not None:
        return offset, row[1]
    # legacy rows without next_message_index: derive from chunks
    row2 = conn.execute(
        "SELECT MAX(message_index) FROM chunks WHERE session_id = ?", (session_id,)
    ).fetchone()
    start_idx = (row2[0] + 1) if row2 and row2[0] is not None else 0
    return offset, start_idx

def _iter_batches(iterator, size):
    """Yield lists of up to `size` items from iterator."""
    while True:
        batch = list(islice(iterator, size))
        if not batch:
            break
        yield batch

def _forget_other_copies(conn, path: str, source: str):
    """Drop the resume state of every other file of this session.

    It describes chunks that a full read of `path` replaces. Kept, it would
    mark that file as done although nothing of it is left in the index.
    """
    name = os.path.basename(path)
    rows = conn.execute(
        "SELECT path FROM indexed_files WHERE source = ? AND path != ?"
        " AND substr(path, ?) = ?",
        (source, path, -len(name), name),
    ).fetchall()
    for (other,) in rows:
        if os.path.basename(other) == name:
            conn.execute("DELETE FROM indexed_files WHERE path = ?", (other,))


def index_file(
    conn,
    model: TextEmbedding,
    path: str,
    project_path: str,
    source: str = "claude-code",
    kind: str = "main",
):
    session_id = session_id_of(path)
    parser = get_parser(source)
    stat_before = _file_stat(parser, path)
    needs = check_needs_reindex(conn, path, stat_before)

    if needs == False:
        return

    offset = 0
    start_message_index = 0

    if needs == "full":
        _delete_file_chunks(conn, session_id)
        _forget_other_copies(conn, path, source)
    elif needs == "incremental":
        offset, start_message_index = _get_resume_state(conn, session_id, path)
        _delete_chunks_from(conn, session_id, start_message_index)

    parent_id = _parent_session_id(parser, path)
    turns_gen = parser.parse(path, offset=offset, start_message_index=start_message_index)
    resume = (offset, start_message_index)

    for batch_turns in _iter_batches(turns_gen, TURNS_PER_BATCH):
        chunks = []
        for turn in batch_turns:
            chunks.extend(
                make_chunks(turn, session_id, project_path, source=source, kind=kind)
            )
            if not turn.get("provisional"):
                _upsert_session(
                    conn, session_id, source, project_path, turn,
                    kind=kind, parent_session_id=parent_id,
                )
                _upsert_tool_calls(conn, session_id, turn.get("tool_names") or [])

        if not chunks:
            continue

        # Embed in sub-batches
        texts = [c["chunk_text"] for c in chunks]
        all_embeddings = []
        for emb_start in range(0, len(texts), EMBED_BATCH_SIZE):
            emb_batch = texts[emb_start:emb_start + EMBED_BATCH_SIZE]
            all_embeddings.extend(model.embed(emb_batch))

        for chunk, embedding in zip(chunks, all_embeddings):
            try:
                _upsert_chunk(conn, chunk, embedding)
            except Exception as e:
                print(f"[deja] error inserting chunk: {e}", file=sys.stderr)

        # Commit after each batch — crash-safe resume from last committed offset
        last = batch_turns[-1]
        batch_offset = last.get("completed_offset", None)
        next_idx = last["message_index"] if last.get("provisional") else last["message_index"] + 1
        if batch_offset is not None:
            resume = (batch_offset, next_idx)
            # Size -1 marks the file as unfinished: a run that ends between two
            # batches is continued by the next one, not taken for complete.
            _update_file_meta(
                conn, path, batch_offset, source=source, next_message_index=next_idx,
                stat_result=SimpleNamespace(st_size=-1, st_mtime=stat_before.st_mtime),
            )
        conn.commit()

    _update_file_meta(conn, path, resume[0], source=source, next_message_index=resume[1], stat_result=stat_before)
    conn.commit()

def _upsert_chunk(conn, chunk: dict, embedding):
    vec_bytes = serialize_f32(embedding.tolist())

    row = conn.execute(
        "SELECT id FROM chunks WHERE session_id = ? AND message_index = ? AND split_index = ?",
        (chunk["session_id"], chunk["message_index"], chunk["split_index"]),
    ).fetchone()

    source = chunk.get("source", "claude-code")
    kind = chunk.get("kind", "main")
    git_branch = chunk.get("git_branch")
    if row:
        chunk_id = row[0]
        conn.execute(
            """UPDATE chunks SET timestamp = ?, project_path = ?,
               chunk_text = ?, tool_result_text = ?, source = ?, kind = ?, git_branch = ?
               WHERE id = ?""",
            (chunk["timestamp"], chunk["project_path"],
             chunk["chunk_text"], chunk.get("tool_result_text", ""),
             source, kind, git_branch, chunk_id),
        )
        # vec0 rejects INSERT OR REPLACE with a UNIQUE error, which the caller
        # swallowed: the row kept its old vector and its old full-text entry.
        conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (chunk_id,))
        conn.execute("DELETE FROM chunks_coarse WHERE rowid = ?", (chunk_id,))
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
    else:
        cursor = conn.execute(
            """INSERT INTO chunks
            (session_id, message_index, split_index, timestamp, project_path, chunk_text, tool_result_text, source, kind, git_branch)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (chunk["session_id"], chunk["message_index"], chunk["split_index"],
             chunk["timestamp"], chunk["project_path"], chunk["chunk_text"],
             chunk.get("tool_result_text", ""), source, kind, git_branch),
        )
        chunk_id = cursor.lastrowid

    conn.execute(
        "INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
        (chunk_id, vec_bytes),
    )
    conn.execute(
        "INSERT INTO chunks_coarse (rowid, embedding, kind)"
        f" VALUES (?, {coarse_code_sql('?')}, ?)",
        (chunk_id, vec_bytes, kind),
    )
    conn.execute(
        "INSERT INTO chunks_fts (rowid, chunk_text, tool_result_text) VALUES (?, ?, ?)",
        (chunk_id, chunk["chunk_text"], chunk.get("tool_result_text", "")),
    )

def _update_file_meta(conn, path: str, completed_offset: int = None,
                      source: str = "claude-code", next_message_index: int = None,
                      stat_result=None):
    stat = stat_result if stat_result is not None else os.stat(path)
    offset = completed_offset if completed_offset is not None else stat.st_size
    conn.execute(
        """INSERT OR REPLACE INTO indexed_files
           (path, last_offset, last_mtime, last_size, source, next_message_index)
        VALUES (?, ?, ?, ?, ?, ?)""",
        (path, offset, stat.st_mtime, stat.st_size, source, next_message_index),
    )

def session_id_of(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


# Beyond any file size, so check_needs_reindex takes the file for truncated and
# reads it from the start. The row itself stays: gc_orphans finds a vanished
# file through it.
_REREAD_OFFSET = 2**62


def _force_reread(conn, path: str):
    conn.execute(
        "UPDATE indexed_files SET last_offset = ? WHERE path = ?",
        (_REREAD_OFFSET, path),
    )


def requeue_empty_files(conn, source: str, revision: int) -> int:
    """Re-read files of `source` that an older parser recorded without a chunk.

    Runs once per revision. Marks and stamp share one commit, so an interrupted
    index run resumes with the files still marked.
    """
    key = f"empty_file_revision:{source}"
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    if row and row[0] == str(revision):
        return 0
    paths = [
        path
        for (path,) in conn.execute(
            "SELECT path FROM indexed_files WHERE source = ?", (source,)
        ).fetchall()
        if not conn.execute(
            "SELECT 1 FROM chunks WHERE session_id = ? LIMIT 1", (session_id_of(path),)
        ).fetchone()
    ]
    for path in paths:
        _force_reread(conn, path)
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(revision))
    )
    conn.commit()
    return len(paths)


def select_copies(
    conn, files: list[tuple[str, str, str, str]]
) -> tuple[list[tuple[str, str, str, str]], list[str]]:
    """Keep one file per session when several copies of it were discovered.

    Chunks are keyed by session id, so two files of one session would overwrite
    each other's chunks. A session that moved to another machine is such a
    case: both homes hold the transcript, and only one of them still grows. The
    most complete copy wins; among equals the one already indexed, so an unchanged
    set of copies causes no work.

    The other copies lose their `indexed_files` row. If one of them wins later,
    it is read from the start instead of resumed on top of foreign chunks.

    A copy that is indexed but cannot be read right now keeps its place until a
    readable one is larger than what was indexed. Returns the selected files and
    the paths of such unreadable copies.
    """
    groups: dict[tuple[str, str], list] = {}
    for file in files:
        groups.setdefault((file[2], session_id_of(file[0])), []).append(file)

    selected = []
    unreadable = []
    for copies in groups.values():
        if len(copies) == 1:
            selected.append(copies[0])
            continue
        ranked = []
        for file in copies:
            size = _completeness(get_parser(file[2]), file[0])
            row = conn.execute(
                "SELECT last_size FROM indexed_files WHERE path = ?", (file[0],)
            ).fetchone()
            ranked.append((size, row is not None, file, row))
        # Stable sort: discovery order decides between otherwise equal copies.
        ranked.sort(key=lambda r: (r[0], r[1]), reverse=True)
        size, _, winner, winner_row = ranked[0]
        lost = [r for r in ranked if r[0] < 0 and r[3] is not None]
        unreadable.extend(r[2][0] for r in lost)
        # How much the index holds is known in bytes only. A source that counts
        # otherwise keeps the indexed copy until it is readable or gone.
        in_bytes = not hasattr(get_parser(winner[2]), "completeness")
        if any(not in_bytes or size <= r[3][0] for r in lost):
            continue
        selected.append(winner)
        losers = [r for r in ranked[1:] if r[3] is not None]
        for _, _, file, _ in losers:
            conn.execute("DELETE FROM indexed_files WHERE path = ?", (file[0],))
        # The chunks may stem from any copy that had a row.
        if winner_row and any(r[3][0] != winner_row[0] for r in losers):
            _force_reread(conn, winner[0])
    conn.commit()
    return selected, unreadable


def gc_orphans(conn, known_paths: set[str], sources: list[str] = None):
    """Remove index entries for files that no longer exist on disk.

    `sources` limits gc to files indexed from those sources — a partial run
    (`deja index --source codex`) must not treat other sources' files as orphans.
    """
    if sources is None:
        indexed = conn.execute("SELECT path FROM indexed_files").fetchall()
    else:
        placeholders = ",".join("?" * len(sources))
        indexed = conn.execute(
            f"SELECT path FROM indexed_files WHERE source IN ({placeholders})",
            sources,
        ).fetchall()
    known_sessions = {session_id_of(path) for path in known_paths}
    for (path,) in indexed:
        if path not in known_paths:
            session_id = session_id_of(path)
            # Another copy of the session may be left; its chunks stay.
            if session_id not in known_sessions:
                _delete_file_chunks(conn, session_id)
            conn.execute("DELETE FROM indexed_files WHERE path = ?", (path,))
            print(f"[deja] gc: removed orphan {path}", file=sys.stderr)
    conn.commit()
