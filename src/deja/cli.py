import os
import sys
import glob
import sqlite3
import argparse

if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from deja.db import (
    init_db,
    index_identity,
    read_identity,
    stale_identity,
    SCHEMA_VERSION,
)
from deja.indexer import (
    gc_orphans,
    get_embedding_model,
    index_file,
    requeue_empty_files,
    select_copies,
)
from deja.config import get_index_dir, get_index_path
from deja.parsers.registry import EMPTY_FILE_REVISIONS, all_sources, get_parser

def _require_current_schema(conn):
    """Exit with an actionable message instead of a column-missing traceback."""
    try:
        row = conn.execute(
            "SELECT value FROM meta WHERE key = 'schema_version'"
        ).fetchone()
    except sqlite3.OperationalError:
        # An index file can exist without a schema: zero-byte, half-copied,
        # or an interrupted first run. Treat that as version 0.
        row = None
    db_version = int(row[0]) if row else 0
    if db_version != SCHEMA_VERSION:
        print(
            f"[deja] index schema v{db_version}, expected v{SCHEMA_VERSION}. "
            "Run 'deja index' to upgrade it.",
            file=sys.stderr,
        )
        sys.exit(1)


def _acquire_lock():
    index_dir = get_index_dir()
    lock_path = os.path.join(index_dir, "index.lock")
    os.makedirs(index_dir, exist_ok=True)
    lock_fd = open(lock_path, "w")
    try:
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(lock_fd.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (IOError, OSError):
        print("[deja] another indexer is running, exiting", file=sys.stderr)
        sys.exit(1)
    return lock_fd

def _release_lock(lock_fd):
    path = lock_fd.name
    lock_fd.close()
    try:
        os.remove(path)
    except OSError:
        pass

def _collect_files(sources: list[str]) -> list[tuple[str, str, str, str]]:
    """Return [(path, project_path, source, kind), ...] across the requested sources."""
    results = []
    for src in sources:
        parser = get_parser(src)
        for path, project_path, kind in parser.discover():
            results.append((path, project_path, src, kind))
    return results


def _is_gone(path: str) -> bool:
    """Deleted, as opposed to out of reach for now."""
    try:
        os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        pass
    return False


def cmd_index(args):
    lock_fd = _acquire_lock()
    try:
        index_dir = get_index_dir()
        index_path = get_index_path()
        os.makedirs(index_dir, exist_ok=True)

        # Before init_db, which migrates the schema and re-stamps every marker.
        stored = read_identity(index_path)
        stale = stale_identity(stored) if stored else []

        conn = init_db(index_path)

        if args.reindex or stale:
            if stale:
                current = index_identity()
                changed = ", ".join(
                    f"{key} {stored.get(key, 'unset')} -> {current[key]}" for key in stale
                )
                print(
                    "[deja] full reindex: this index was written by another build"
                    f" ({changed})",
                    file=sys.stderr,
                )
            else:
                print("[deja] full reindex requested", file=sys.stderr)
            conn.execute("DELETE FROM chunks")
            conn.execute("DELETE FROM chunks_vec")
            conn.execute("DELETE FROM chunks_coarse")
            conn.execute("DELETE FROM chunks_fts")
            conn.execute("DELETE FROM indexed_files")
            conn.commit()

        sources = all_sources() if args.source == "all" else [args.source]
        print(f"[deja] sources: {', '.join(sources)}", file=sys.stderr)

        for src in sources:
            if src in EMPTY_FILE_REVISIONS:
                count = requeue_empty_files(conn, src, EMPTY_FILE_REVISIONS[src])
                if count:
                    print(
                        f"[deja] {src}: reading {count} file(s) without chunks again",
                        file=sys.stderr,
                    )

        print("[deja] loading embedding model...", file=sys.stderr)
        model = get_embedding_model()

        discovered = _collect_files(sources)
        files, unreadable = select_copies(conn, discovered)
        copies = len(discovered) - len(files)
        suffix = f", {copies} further copies of the same sessions" if copies else ""
        print(f"[deja] found {len(files)} JSONL files{suffix}", file=sys.stderr)

        # Everything discovered, not only what gets indexed below: a further copy
        # is no orphan, and a file skipped as unreadable keeps the chunks it
        # already has -- unreadable now is not the same as gone.
        known_paths = {path for path, *_ in discovered}
        # Nor is a file that still exists but was not looked for, because this
        # run has another DEJA_EXTRA_HOMES than the one that indexed it.
        known_paths.update(
            path
            for (path,) in conn.execute("SELECT path FROM indexed_files").fetchall()
            if path not in known_paths and not _is_gone(path)
        )
        skipped = len(unreadable)
        for path in unreadable:
            print(f"[deja] skipped unreadable copy {path}", file=sys.stderr)
        for i, (path, project, src, kind) in enumerate(files):
            label = src if kind == "main" else f"{src}/{kind}"
            print(
                f"[deja] [{i+1}/{len(files)}] [{label}] {os.path.basename(path)}",
                file=sys.stderr,
            )
            try:
                index_file(conn, model, path, project, source=src, kind=kind)
            except (OSError, UnicodeError) as exc:
                # Undo what the file's current batch already deleted.
                conn.rollback()
                # One unreadable transcript (a dangling symlink, a file deleted
                # between discovery and here) must not end the run: everything
                # discovered after it would never be indexed, every run, until
                # someone notices that search has gone blind (#8).
                skipped += 1
                print(f"[deja] skipped unreadable {path}: {exc}", file=sys.stderr)

        gc_orphans(conn, known_paths, sources=sources)
        conn.close()
        suffix = f", {skipped} unreadable file(s) skipped" if skipped else ""
        print(f"[deja] indexing complete{suffix}", file=sys.stderr)
    finally:
        _release_lock(lock_fd)

def cmd_stats():
    import sqlite3
    import sqlite_vec
    from datetime import datetime

    index_path = get_index_path()
    if not os.path.exists(index_path):
        print("[deja] index not found. Run 'deja index' first.", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(index_path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    vectors = conn.execute("SELECT COUNT(*) FROM chunks_vec").fetchone()[0]
    has_coarse = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = 'chunks_coarse'"
    ).fetchone()
    coarse = (
        conn.execute("SELECT COUNT(*) FROM chunks_coarse").fetchone()[0]
        if has_coarse else 0
    )
    fts = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    files = conn.execute("SELECT COUNT(*) FROM indexed_files").fetchone()[0]
    sessions = conn.execute("SELECT COUNT(DISTINCT session_id) FROM chunks").fetchone()[0]
    projects = conn.execute("SELECT COUNT(DISTINCT project_path) FROM chunks").fetchone()[0]

    meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())

    db_size = os.path.getsize(index_path) / 1024 / 1024
    db_mtime = datetime.fromtimestamp(os.path.getmtime(index_path)).strftime("%Y-%m-%d %H:%M")

    # Consistency check
    issues = []
    stale_schema = int(meta.get("schema_version", "0")) != SCHEMA_VERSION
    for key in stale_identity(meta):
        issues.append(
            f"{key} {meta.get(key, 'unset')}, expected {index_identity()[key]}"
            " - run 'deja index'"
        )
    if stale_schema:
        by_kind = []
        sessions_by_kind = []
    else:
        by_kind = conn.execute(
            "SELECT kind, COUNT(*) FROM chunks GROUP BY kind ORDER BY kind"
        ).fetchall()
        sessions_by_kind = conn.execute(
            "SELECT kind, COUNT(DISTINCT session_id) FROM chunks"
            " GROUP BY kind ORDER BY kind"
        ).fetchall()
    if chunks != vectors:
        issues.append(f"chunks ({chunks}) != vectors ({vectors})")
    if chunks != fts:
        issues.append(f"chunks ({chunks}) != fts ({fts})")
    if not stale_schema and chunks != coarse:
        issues.append(f"chunks ({chunks}) != coarse codes ({coarse})")

    orphans = conn.execute(
        "SELECT COUNT(*) FROM chunks_vec WHERE rowid NOT IN (SELECT id FROM chunks)"
    ).fetchone()[0]
    if orphans:
        issues.append(f"{orphans} orphan vector rows")

    print(f"Chunks:     {chunks:,}")
    for kind, count in by_kind:
        print(f"  {kind + ':':10}{count:,}")
    print(f"Vectors:    {vectors:,}")
    print(f"Coarse:     {coarse:,}")
    print(f"FTS:        {fts:,}")
    # Counts every transcript, delegated threads included — `deja analytics`
    # counts user-facing sessions only, so spell the split out here.
    print(f"Sessions:   {sessions}")
    for kind, count in sessions_by_kind:
        print(f"  {kind + ':':10}{count:,}")
    print(f"Projects:   {projects}")
    print(f"Files:      {files}")
    print(f"Model:      {meta.get('embedding_model', '?')}")
    print(f"Dim:        {meta.get('embedding_dim', '?')}")
    print(f"Schema:     v{meta.get('schema_version', '?')}")
    print(f"Written by: deja {meta.get('writer_version', '?')}"
          f", parser v{meta.get('parser_version', '?')}")
    print(f"DB size:    {db_size:.1f} MB")
    print(f"DB path:    {index_path}")
    print(f"Last index: {db_mtime}")

    if issues:
        print(f"\nISSUES:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print(f"\nHealth:     OK")

    conn.close()

def cmd_serve(args):
    from deja.server import mcp
    mcp.run(transport="stdio")

def cmd_search(args):
    import sqlite3
    import sqlite_vec
    from deja.indexer import get_embedding_model
    from deja.search import hybrid_search

    index_path = get_index_path()
    if not os.path.exists(index_path):
        print("[deja] index not found. Run 'deja index' first.", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(index_path, check_same_thread=False)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    _require_current_schema(conn)

    print("Loading model...", file=sys.stderr)
    model = get_embedding_model()

    results = hybrid_search(
        conn, model, args.query, limit=args.limit,
        project=args.project, source=args.source,
        git_branch=args.git_branch, git_branch_prefix=args.git_branch_prefix,
        include_subagents=args.include_subagents,
    )

    if not results:
        print("No results found.")
    else:
        for i, r in enumerate(results, 1):
            score = r.get("score", 0)
            src = r.get("source", "?")
            if r.get("kind", "main") != "main":
                src = f"{src}/{r['kind']}"
            sid = r.get("session_id", "?")[:12]
            ts = r.get("timestamp", "")[:19]
            text = r.get("chunk_text", "")[:200].replace("\n", " ")
            print(f"\n[{i}] score={score:.4f} | [{src}] {sid} | {ts}")
            print(f"    {text}")

    conn.close()

def cmd_analytics(args):
    import sqlite3
    from deja import analytics

    index_path = get_index_path()
    if not os.path.exists(index_path):
        print("[deja] index not found. Run 'deja index' first.", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(f"file:{index_path}?mode=ro", uri=True)
    _require_current_schema(conn)
    report = analytics.collect_all(
        conn, top=args.top, since_days=args.since_days,
        include_subagents=args.include_subagents,
    )
    conn.close()

    if args.format == "json":
        print(analytics.format_json(report))
    else:
        print(analytics.format_human(report))


def cmd_redact():
    import sqlite3
    import sqlite_vec
    from deja.secrets import redact

    index_path = get_index_path()
    if not os.path.exists(index_path):
        print("[deja] index not found.", file=sys.stderr)
        sys.exit(1)

    conn = sqlite3.connect(index_path)
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)

    rows = conn.execute("SELECT id, chunk_text, tool_result_text FROM chunks").fetchall()
    updated = 0
    for row_id, chunk_text, tool_text in rows:
        new_chunk = redact(chunk_text)
        new_tool = redact(tool_text) if tool_text else tool_text
        if new_chunk != chunk_text or new_tool != tool_text:
            conn.execute(
                "UPDATE chunks SET chunk_text = ?, tool_result_text = ? WHERE id = ?",
                (new_chunk, new_tool, row_id),
            )
            conn.execute(
                "INSERT OR REPLACE INTO chunks_fts (rowid, chunk_text, tool_result_text) VALUES (?, ?, ?)",
                (row_id, new_chunk, new_tool or ""),
            )
            updated += 1

    conn.commit()
    conn.close()
    print(f"[deja] redacted {updated} chunks (embeddings unchanged)", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(prog="deja", description="Semantic search for Claude Code sessions")
    sub = parser.add_subparsers(dest="command")

    idx = sub.add_parser("index", help="Index JSONL session files")
    idx.add_argument("--reindex", action="store_true", help="Force full reindex")
    idx.add_argument(
        "--source",
        default="all",
        choices=["all", *all_sources()],
        help="Which source(s) to index (default: all)",
    )

    sub.add_parser("serve", help="Start MCP server (stdio)")

    sub.add_parser("stats", help="Show index statistics")

    sr = sub.add_parser("search", help="Search indexed sessions")
    sr.add_argument("query", help="Search query")
    sr.add_argument("--limit", type=int, default=5, help="Max results (default: 5)")
    sr.add_argument("--project", default=None, help="Filter by project path")
    sr.add_argument(
        "--source",
        default=None,
        choices=all_sources(),
        help="Filter by source (claude-code, codex, agy, ...)",
    )
    sr.add_argument(
        "--include-subagents",
        action="store_true",
        help="Also search sub-agent threads (excluded by default)",
    )
    sr.add_argument("--git-branch", default=None, help="Filter by exact git branch")
    sr.add_argument("--git-branch-prefix", default=None, help="Filter by branch prefix, e.g. feature/")

    sub.add_parser("redact", help="Redact secrets in existing index (no re-embedding)")

    an = sub.add_parser("analytics", help="Usage analytics from indexed sessions")
    an.add_argument("--top", type=int, default=10, help="Top N in each ranking (default: 10)")
    an.add_argument("--since-days", type=int, default=30, help="By-day window (default: 30)")
    an.add_argument("--format", choices=["human", "json"], default="human")
    an.add_argument(
        "--include-subagents",
        action="store_true",
        help="Count sub-agent threads as sessions (excluded by default)",
    )

    ev = sub.add_parser("eval", help="Evaluate search quality with golden pairs")
    ev.add_argument("--golden", default=None, help="Path to golden_pairs.json")
    ev.add_argument("--limit", type=int, default=5, help="Results per query (default: 5)")

    args = parser.parse_args()
    if args.command == "index":
        cmd_index(args)
    elif args.command == "serve":
        cmd_serve(args)
    elif args.command == "stats":
        cmd_stats()
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "redact":
        cmd_redact()
    elif args.command == "analytics":
        cmd_analytics(args)
    elif args.command == "eval":
        from deja.eval import evaluate
        evaluate(golden_path=args.golden, limit=args.limit)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
