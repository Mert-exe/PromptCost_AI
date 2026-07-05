from typing import Dict, List
import sqlite3
import os
from werkzeug.security import check_password_hash, generate_password_hash


def init_db(db_path: str | None = None) -> str:
    db_file = db_path or os.path.join(os.path.dirname(__file__), "app.db")
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user'
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            type TEXT NOT NULL,
            model TEXT NOT NULL,
            tokens INTEGER NOT NULL,
            cost REAL NOT NULL,
            prompt TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS login_attempts (
            username TEXT PRIMARY KEY,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_attempt INTEGER
        )
        """
    )
    conn.commit()
    conn.close()
    return db_file


def create_user(username: str, password: str, role: str = "user", db_path: str | None = None) -> Dict | None:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        password_hash = generate_password_hash(password)
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, password_hash, role))
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return {"id": user_id, "username": username, "role": role}
    except sqlite3.IntegrityError:
        conn.close()
        return None


def record_login_attempt(username: str, success: bool, db_path: str | None = None) -> None:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    if success:
        cursor.execute("DELETE FROM login_attempts WHERE username=?", (username,))
    else:
        cursor.execute("SELECT attempts FROM login_attempts WHERE username=?", (username,))
        row = cursor.fetchone()
        if row:
            attempts = row[0] + 1
            cursor.execute("UPDATE login_attempts SET attempts=?, last_attempt=strftime('%s','now') WHERE username=?", (attempts, username))
        else:
            cursor.execute("INSERT INTO login_attempts (username, attempts, last_attempt) VALUES (?, ?, strftime('%s','now'))", (username, 1))
    conn.commit()
    conn.close()


def is_account_locked(username: str, db_path: str | None = None, max_attempts: int = 5, lock_window_seconds: int = 900) -> bool:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT attempts, last_attempt FROM login_attempts WHERE username=?", (username,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return False
    attempts, last_attempt = row
    try:
        last = int(last_attempt) if last_attempt is not None else 0
    except Exception:
        last = 0
    from time import time

    if attempts >= max_attempts and (time() - last) < lock_window_seconds:
        return True
    return False


# Robust in-memory rate limiter with TTL and bounded size.
# Note: This is still process-local. For production use a shared store (Redis).
from threading import Lock

# map key -> list[timestamps]
RATE_LIMITS: dict = {}
# map key -> last seen timestamp for efficient eviction
_RATE_LAST_SEEN: dict = {}
# lock for thread-safety
_RATE_LOCK = Lock()
# maximum distinct keys to hold in memory; prevents OOM via unbounded keys
_RATE_MAX_KEYS = 10000


def _evict_if_needed() -> None:
    """Evict oldest keys if RATE_LIMITS grows beyond _RATE_MAX_KEYS."""
    if len(RATE_LIMITS) <= _RATE_MAX_KEYS:
        return
    # Sort keys by last seen ascending and drop oldest 10% until under cap
    keys_sorted = sorted(_RATE_LAST_SEEN.items(), key=lambda kv: kv[1])
    remove_count = max(1, int(len(keys_sorted) * 0.1))
    removed = 0
    for k, _ in keys_sorted:
        if removed >= remove_count or len(RATE_LIMITS) <= _RATE_MAX_KEYS:
            break
        RATE_LIMITS.pop(k, None)
        _RATE_LAST_SEEN.pop(k, None)
        removed += 1


def _cleanup_expired(window_seconds: int, now: int) -> None:
    """Remove expired timestamps for all keys and drop empty keys."""
    keys_to_delete = []
    for k, calls in list(RATE_LIMITS.items()):
        filtered = [t for t in calls if now - t < window_seconds]
        if filtered:
            RATE_LIMITS[k] = filtered
            _RATE_LAST_SEEN[k] = filtered[-1]
        else:
            keys_to_delete.append(k)
    for k in keys_to_delete:
        RATE_LIMITS.pop(k, None)
        _RATE_LAST_SEEN.pop(k, None)


def check_rate_limit(user_key, action: str = "default", window_seconds: int = 60, max_calls: int = 30) -> bool:
    """Return True if the given user_key+action is RATE LIMITED.

    user_key may be int (user_id) or str (username or other identifier).
    """
    key = f"{user_key}:{action}"
    from time import time

    now = int(time())
    with _RATE_LOCK:
        # cleanup expired entries for housekeeping
        _cleanup_expired(window_seconds, now)
        # ensure we don't grow unbounded
        _evict_if_needed()

        calls = RATE_LIMITS.get(key)
        if calls is None:
            RATE_LIMITS[key] = [now]
            _RATE_LAST_SEEN[key] = now
            return False

        # calls is already pruned by _cleanup_expired for given window
        if len(calls) >= max_calls:
            # update last seen
            _RATE_LAST_SEEN[key] = calls[-1]
            return True

        calls.append(now)
        RATE_LIMITS[key] = calls
        _RATE_LAST_SEEN[key] = now
        return False


def authenticate_user(username: str, password: str, db_path: str | None = None) -> Dict | None:
    # Respect account lock state
    if is_account_locked(username, db_path=db_path):
        return None
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, role, password FROM users WHERE username=?", (username,))
    row = cursor.fetchone()
    if row and check_password_hash(row[3], password):
        conn.close()
        # reset failure counter on success
        record_login_attempt(username, True, db_path=db_path)
        return {"id": row[0], "username": row[1], "role": row[2]}
    else:
        conn.close()
        # record failed attempt
        record_login_attempt(username, False, db_path=db_path)
        return None


def add_analysis_record(user_id: int, analysis_type: str, model: str, tokens: int, cost: float, prompt: str, db_path: str | None = None) -> None:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO analysis_records (user_id, type, model, tokens, cost, prompt) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, analysis_type, model, tokens, cost, prompt),
    )
    conn.commit()
    conn.close()


def get_user_records(user_id: int, db_path: str | None = None) -> List[Dict]:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT type, model, tokens, cost, prompt, created_at FROM analysis_records WHERE user_id=? ORDER BY id DESC",
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {"type": row[0], "model": row[1], "tokens": row[2], "cost": row[3], "prompt": row[4], "created_at": row[5]}
        for row in rows
    ]
