"""Time and memory of one search by candidate count, on a generated index.

No real sessions and no embedding model: texts are Zipf-distributed made-up
words, vectors are random points around cluster centres.

    python ops/bench/candidates.py build /tmp/bench.db --chunks 200000
    python ops/bench/candidates.py run /tmp/bench.db --candidates 20 100 200

`run` starts one process per candidate count, one after the other, so peak
memory belongs to that count alone. The source tree on PYTHONPATH is what gets
measured; point it at another checkout to compare.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

import numpy as np

from deja import search
from deja.db import EMBEDDING_DIM, coarse_code_sql, init_db, open_db_readonly

VOCABULARY = 60_000
CLUSTERS = 2_000
QUERIES = 24


def words(rng, n):
    return [f"w{i}" for i in np.minimum(rng.zipf(1.15, n), VOCABULARY)]


def vectors(rng, centres, n):
    # The dominant shared direction mimics e5, whose mean embedding has norm 0.93.
    v = centres[rng.integers(0, len(centres), n)] + rng.normal(0, 0.012, (n, EMBEDDING_DIM))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def make_centres():
    rng = np.random.default_rng(1)
    c = rng.normal(0, 0.02, (CLUSTERS, EMBEDDING_DIM))
    c[:, 0] += 1.0
    return c


def build(path, chunks, tool_words):
    if os.path.exists(path):
        sys.exit(f"{path} exists; name a new file")
    rng = np.random.default_rng(2)
    centres = make_centres()
    conn = init_db(path)
    conn.execute("PRAGMA synchronous = OFF")
    code = coarse_code_sql("?")
    for start in range(0, chunks, 5000):
        n = min(5000, chunks - start)
        pool = words(rng, n * (60 + tool_words))
        rows, vecs = [], vectors(rng, centres, n)
        for i in range(n):
            w = pool[i * (60 + tool_words):(i + 1) * (60 + tool_words)]
            rows.append((start + i + 1, f"s{(start + i) // 40}", i, " ".join(w[:60]), " ".join(w[60:]),
                         "subagent" if i % 3 == 0 else "main", "2026-01-01T00:00:00Z"))
        conn.executemany("INSERT INTO chunks (id, session_id, message_index, chunk_text, tool_result_text, kind, timestamp)"
                         " VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        conn.executemany("INSERT INTO chunks_fts (rowid, chunk_text, tool_result_text) VALUES (?, ?, ?)",
                         [(r[0], r[3], r[4]) for r in rows])
        blobs = [v.tobytes() for v in vecs]
        conn.executemany("INSERT INTO chunks_vec (rowid, embedding) VALUES (?, ?)",
                         [(r[0], b) for r, b in zip(rows, blobs)])
        conn.executemany(f"INSERT INTO chunks_coarse (rowid, embedding, kind) VALUES (?, {code}, ?)",
                         [(r[0], b, r[5]) for r, b in zip(rows, blobs)])
        conn.commit()
        print(f"{start + n} chunks", file=sys.stderr, flush=True)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.close()


class StubModel:
    def __init__(self, vecs):
        self.vecs = iter(vecs)

    def embed(self, texts):
        return [next(self.vecs)]


def peak_kib():
    with open("/proc/self/status") as handle:
        return next(int(line.split()[1]) for line in handle if line.startswith("VmHWM"))


def measure(path, k):
    rng = np.random.default_rng(3)
    model = StubModel(vectors(rng, make_centres(), QUERIES))
    if hasattr(search, "candidate_count"):
        search.candidate_count = lambda limit: k
        filters = {}
    else:  # before the change the count was fixed: 20, or 100 with any filter
        filters = {"date_from": "2000"} if k == 100 else {}
    lanes = {"vector": [], "text": []}
    for name, key in (("_vector_search", "vector"), ("_fts_search", "text")):
        def timed(*args, _fn=getattr(search, name), _key=key, **kwargs):
            started = time.perf_counter()
            try:
                return _fn(*args, **kwargs)
            finally:
                lanes[_key].append((time.perf_counter() - started) * 1000)
        setattr(search, name, timed)
    conn = open_db_readonly(path)
    # Questions mix frequent and rare words, like sentences do.
    queries = [" ".join([*words(rng, 11), *(f"w{i}" for i in rng.integers(500, VOCABULARY, 3))]) for _ in range(QUERIES)]
    # Imports and the generator are not the search: reset the peak, count the growth from here.
    with open("/proc/self/clear_refs", "w") as handle:
        handle.write("5")
    before = peak_kib()
    total, found = [], []
    for q in queries:
        started = time.perf_counter()
        found.append(len(search.hybrid_search(conn, model, q, limit=k, include_subagents=False, **filters)))
        total.append((time.perf_counter() - started) * 1000)
    peak = peak_kib()

    def summary(values):
        return {"median_ms": round(statistics.median(values), 1), "worst_ms": round(max(values), 1)}
    return {"candidates": k, "results": statistics.median(found), "total": summary(total),
            **{key: summary(v) for key, v in lanes.items()}, "memory_growth_mib": round((peak - before) / 1024, 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("path")
    b.add_argument("--chunks", type=int, default=200_000)
    b.add_argument("--tool-words", type=int, default=120, help="length of the made-up tool output per chunk")
    r = sub.add_parser("run")
    r.add_argument("path")
    r.add_argument("--candidates", type=int, nargs="+", default=[20, 100, 200])
    r.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.command == "build":
        return build(args.path, args.chunks, args.tool_words)
    if args.one:
        return print(json.dumps(measure(args.path, args.candidates[0])))
    for k in args.candidates:
        subprocess.run([sys.executable, __file__, "run", args.path, "--one", "--candidates", str(k)], check=True)


if __name__ == "__main__":
    main()
