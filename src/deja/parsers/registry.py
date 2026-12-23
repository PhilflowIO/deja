from deja.parsers import agy, claude_code, codex, review_extract

# Bump whenever a parser changes what text ends up in a chunk. The stored
# value is compared against this one on every `deja index`, and a mismatch
# forces a full rebuild — an index whose rows were produced by different
# parsing rules is not repairable by resuming from a byte offset.
#
# 2: assistant entries of one turn are accumulated instead of the turn ending
#    at the first of them, which used to drop the model's prose whenever a
#    turn opened with thinking or a tool call.
PARSER_VERSION = 2

# For a parser change that only affects files which used to yield nothing at
# all. Such a file is recorded as done with zero chunks, so without a nudge it
# is never read again; bumping PARSER_VERSION would re-embed every source to
# reach a few files. `deja index` compares these per source and re-reads only
# the files of that source without a single chunk.
#
# codex 2: rollouts without a user message (sub-agents) are indexed.
EMPTY_FILE_REVISIONS = {"codex": 2}

PARSERS = {
    agy.SOURCE: agy,
    claude_code.SOURCE: claude_code,
    codex.SOURCE: codex,
    review_extract.SOURCE: review_extract,
}


def get_parser(source: str):
    if source not in PARSERS:
        raise ValueError(
            f"Unknown source '{source}'. Available: {sorted(PARSERS)}"
        )
    return PARSERS[source]


def all_sources() -> list[str]:
    return sorted(PARSERS)
