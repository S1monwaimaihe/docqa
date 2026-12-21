import json
import re
import secrets
import sqlite3
import threading
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from proclock import cross_process_lock


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _row_message(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "session_id": row["session_id"],
        "role": row["role"],
        "content": row["content"],
        "rewritten_query": row["rewritten_query"],
        "doc_id": row["doc_id"],
        "sources": json.loads(row["sources_json"] or "[]"),
        "created_at": row["created_at"],
    }


def _row_session(row: sqlite3.Row) -> dict:
    keys = row.keys()
    return {
        "id": row["id"],
        "title": row["title"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "owner_id": row["owner_id"] if "owner_id" in keys else "legacy",
    }


class ConversationStore:
    """会话与消息持久化（SQLite，默认与文档注册表共用 data/registry.sqlite）。"""

    def __init__(self, path: str | None = None) -> None:
        raw = path or settings.docqa_registry
        self.path = raw
        memory_db = raw == ":memory:"
        if memory_db:
            self._db = sqlite3.connect(":memory:", check_same_thread=False)
        else:
            p = Path(raw)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(p), timeout=10, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        lock_ctx = nullcontext() if memory_db else cross_process_lock(f"{raw}.init")
        with lock_ctx:
            if not memory_db:
                try:
                    self._db.execute("PRAGMA journal_mode=WAL")
                except sqlite3.Error:
                    pass
            with self._lock:
                self._db.execute("PRAGMA busy_timeout=5000")
                self._migrate()

    def _migrate(self) -> None:
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS schema_meta (component TEXT PRIMARY KEY, version INTEGER NOT NULL)"
        )
        row = self._db.execute(
            "SELECT version FROM schema_meta WHERE component = 'conversation_store'"
        ).fetchone()
        version = int(row["version"]) if row else 0
        if version < 1:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    updated_seq INTEGER NOT NULL DEFAULT 0
                )"""
            )
            cols = {r["name"] for r in self._db.execute("PRAGMA table_info(sessions)").fetchall()}
            if "updated_seq" not in cols:
                self._db.execute("ALTER TABLE sessions ADD COLUMN updated_seq INTEGER NOT NULL DEFAULT 0")
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    rewritten_query TEXT,
                    doc_id TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )"""
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id)"
            )
            version = 1
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('conversation_store', 1)"
            )
            self._db.commit()
        if version < 2:
            cols = {r["name"] for r in self._db.execute("PRAGMA table_info(sessions)").fetchall()}
            if "owner_id" not in cols:
                self._db.execute(
                    "ALTER TABLE sessions ADD COLUMN owner_id TEXT NOT NULL DEFAULT 'legacy'"
                )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_owner_seq ON sessions(owner_id, updated_seq)"
            )
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('conversation_store', 2)"
            )
            self._db.commit()
        if version < 3:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS session_shares (
                    token TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    owner_id TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_shares_session ON session_shares(session_id)"
            )
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('conversation_store', 3)"
            )
            self._db.commit()

    def schema_version(self) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT version FROM schema_meta WHERE component = 'conversation_store'"
            ).fetchone()
        return int(row["version"]) if row else 0

    def _owned_session(self, session_id: str, owner_id: str | None) -> sqlite3.Row | None:
        row = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        if owner_id is not None and row["owner_id"] != owner_id:
            return None
        return row

    def create_session(self, title: str = "", owner_id: str = "legacy") -> dict:
        sid = uuid.uuid4().hex[:12]
        now = _now()
        with self._lock:
            seq = self._db.execute(
                "SELECT COALESCE(MAX(updated_seq), 0) + 1 FROM sessions"
            ).fetchone()[0]
            self._db.execute(
                "INSERT INTO sessions(id, title, created_at, updated_at, updated_seq, owner_id) VALUES (?,?,?,?,?,?)",
                (sid, title or "新对话", now, now, seq, owner_id or "legacy"),
            )
            self._db.commit()
            row = self._db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return _row_session(row)

    def list_sessions(self, owner_id: str | None = None) -> list[dict]:
        with self._lock:
            if owner_id is None:
                rows = self._db.execute(
                    "SELECT * FROM sessions ORDER BY updated_seq DESC, updated_at DESC, id DESC"
                ).fetchall()
            else:
                rows = self._db.execute(
                    "SELECT * FROM sessions WHERE owner_id = ? "
                    "ORDER BY updated_seq DESC, updated_at DESC, id DESC",
                    (owner_id,),
                ).fetchall()
        return [_row_session(r) for r in rows]

    def get_session(self, session_id: str, owner_id: str | None = None) -> dict | None:
        with self._lock:
            row = self._owned_session(session_id, owner_id)
        return _row_session(row) if row else None

    def rename_session(self, session_id: str, title: str, owner_id: str | None = None) -> dict | None:
        clean = re.sub(r"\s+", " ", title).strip()
        if not clean:
            raise ValueError("会话标题不能为空")
        with self._lock:
            session = self._owned_session(session_id, owner_id)
            if session is None:
                return None
            seq = self._db.execute(
                "SELECT COALESCE(MAX(updated_seq), 0) + 1 FROM sessions"
            ).fetchone()[0]
            self._db.execute(
                "UPDATE sessions SET title = ?, updated_at = ?, updated_seq = ? WHERE id = ?",
                (clean[:60], _now(), seq, session_id),
            )
            self._db.commit()
            row = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return _row_session(row)

    def delete_session(self, session_id: str, owner_id: str | None = None) -> bool:
        with self._lock:
            session = self._owned_session(session_id, owner_id)
            if session is None:
                return False
            self._db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._db.execute("DELETE FROM session_shares WHERE session_id = ?", (session_id,))
            self._db.commit()
        return True

    def claim_legacy_sessions(self, owner_id: str) -> int:
        """首个账号接管升级前/默认的 legacy 会话。"""
        with self._lock:
            cur = self._db.execute(
                "UPDATE sessions SET owner_id = ? WHERE owner_id = 'legacy'", (owner_id,)
            )
            self._db.commit()
        return cur.rowcount

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        rewritten_query: str | None = None,
        doc_id: str | None = None,
        sources: list[dict] | None = None,
        owner_id: str | None = None,
    ) -> tuple[dict, dict]:
        """一次事务写入 user/assistant 两条消息，并刷新会话标题与 updated_at。"""
        now = _now()
        sources_json = json.dumps(sources or [], ensure_ascii=False)
        with self._lock:
            session = self._owned_session(session_id, owner_id)
            if session is None:
                raise KeyError(session_id)
            cur = self._db.execute(
                """INSERT INTO messages(session_id, role, content, rewritten_query, doc_id, sources_json, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (session_id, "user", question, rewritten_query, doc_id, "[]", now),
            )
            user_id = cur.lastrowid
            cur = self._db.execute(
                """INSERT INTO messages(session_id, role, content, rewritten_query, doc_id, sources_json, created_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (session_id, "assistant", answer, None, doc_id, sources_json, now),
            )
            assistant_id = cur.lastrowid
            title = session["title"]
            if title in ("", "新对话"):
                clean = re.sub(r"\s+", " ", question).strip()
                title = (clean[:24] + "…") if len(clean) > 24 else clean or "新对话"
            seq = self._db.execute(
                "SELECT COALESCE(MAX(updated_seq), 0) + 1 FROM sessions"
            ).fetchone()[0]
            self._db.execute(
                "UPDATE sessions SET title = ?, updated_at = ?, updated_seq = ? WHERE id = ?",
                (title, now, seq, session_id),
            )
            self._db.commit()
            urow = self._db.execute("SELECT * FROM messages WHERE id = ?", (user_id,)).fetchone()
            arow = self._db.execute("SELECT * FROM messages WHERE id = ?", (assistant_id,)).fetchone()
        return _row_message(urow), _row_message(arow)

    def list_messages(
        self, session_id: str, limit: int | None = None, before_id: int | None = None
    ) -> list[dict]:
        sql = "SELECT * FROM messages WHERE session_id = ?"
        params: list = [session_id]
        if before_id is not None:
            sql += " AND id < ?"
            params.append(before_id)
        with self._lock:
            if limit is None:
                rows = self._db.execute(sql + " ORDER BY id ASC", params).fetchall()
            else:
                rows = self._db.execute(sql + " ORDER BY id DESC LIMIT ?", [*params, limit]).fetchall()
                rows = list(reversed(rows))
        return [_row_message(r) for r in rows]

    def recent_history(self, session_id: str, max_messages: int = 6) -> list[dict]:
        messages = self.list_messages(session_id, limit=max_messages)
        return [{"role": m["role"], "content": m["content"]} for m in messages]

    def create_share(self, session_id: str, owner_id: str) -> str | None:
        with self._lock:
            session = self._owned_session(session_id, owner_id)
            if session is None:
                return None
            token = secrets.token_urlsafe(18)
            self._db.execute(
                "INSERT INTO session_shares(token, session_id, owner_id, created_at) VALUES (?,?,?,?)",
                (token, session_id, owner_id, _now()),
            )
            self._db.commit()
        return token

    def revoke_share(self, token: str, owner_id: str) -> bool:
        with self._lock:
            cur = self._db.execute(
                "DELETE FROM session_shares WHERE token = ? AND owner_id = ?", (token, owner_id)
            )
            self._db.commit()
        return cur.rowcount > 0

    def get_shared(self, token: str) -> tuple[dict, list[dict]] | None:
        with self._lock:
            row = self._db.execute(
                "SELECT s.* FROM session_shares sh JOIN sessions s ON s.id = sh.session_id WHERE sh.token = ?",
                (token,),
            ).fetchone()
            if row is None:
                return None
            session = _row_session(row)
            messages = self.list_messages(session["id"])
        return session, messages

    def ping(self) -> bool:
        with self._lock:
            self._db.execute("SELECT 1").fetchone()
        return True

    def close(self) -> None:
        with self._lock:
            try:
                self._db.close()
            except sqlite3.Error:
                pass
