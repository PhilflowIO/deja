import glob
import os
from platformdirs import user_data_dir

APP_NAME = "deja"
LEGACY_INDEX_DIR = os.path.join(os.path.expanduser("~"), ".claude", "deja")
DEFAULT_INDEX_DIR = user_data_dir(APP_NAME, appauthor=False, ensure_exists=False)
CLAUDE_PROJECTS_DIR = os.path.join(os.path.expanduser("~"), ".claude", "projects")
CODEX_SESSIONS_DIR = os.path.join(os.path.expanduser("~"), ".codex", "sessions")
AGY_CONVERSATIONS_DIR = os.path.join(
    os.path.expanduser("~"), ".gemini", "antigravity-cli", "conversations"
)
REVIEW_SESSIONS_DIR = os.path.join(os.path.expanduser("~"), ".claude", "reviews", "sessions")


def session_roots(main_root: str, *relative: str) -> list[str]:
    """Existing directories that hold one source's sessions.

    `main_root` is the directory below this user's home. DEJA_EXTRA_HOMES adds
    further home directories, for example mirrors of other machines: glob
    patterns separated by `os.pathsep`. Each one is searched for the same
    `relative` path.
    """
    roots = [main_root]
    for pattern in os.environ.get("DEJA_EXTRA_HOMES", "").split(os.pathsep):
        if pattern:
            roots.extend(
                os.path.join(home, *relative) for home in sorted(glob.glob(pattern))
            )
    # One entry per real directory: a pattern may also match the main home.
    unique: dict[str, str] = {}
    for root in roots:
        if os.path.isdir(root):
            unique.setdefault(os.path.realpath(root), root)
    return list(unique.values())


def get_index_dir() -> str:
    env = os.environ.get("DEJA_INDEX_PATH")
    if env:
        return os.path.dirname(env)

    legacy_db = os.path.join(LEGACY_INDEX_DIR, "index.db")
    if os.path.exists(legacy_db):
        return LEGACY_INDEX_DIR

    return DEFAULT_INDEX_DIR


def get_index_path() -> str:
    env = os.environ.get("DEJA_INDEX_PATH")
    if env:
        return env
    return os.path.join(get_index_dir(), "index.db")
