import base64
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import threading
import time
import uuid
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

from config import settings
from proclock import cross_process_lock

logger = logging.getLogger("docqa.auth")

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
PASSWORD_MIN = 8
PASSWORD_MAX = 128
PBKDF2_ITERATIONS = 210_000
TOKEN_TTL_SECONDS = 7 * 24 * 3600
MAX_LOGIN_FAILURES = 5
LOCKOUT_SECONDS = 300


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def validate_password(password: str) -> str:
    pwd = password or ""
    if len(pwd) < PASSWORD_MIN:
        raise ValueError(f"密码至少 {PASSWORD_MIN} 位")
    if len(pwd) > PASSWORD_MAX:
        raise ValueError(f"密码不能超过 {PASSWORD_MAX} 位")
    return pwd


def hash_password(password: str, *, iterations: int = PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        alg, iter_s, salt_hex, digest_hex = stored.split("$", 3)
        if alg != "pbkdf2_sha256":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(digest_hex)
        actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iter_s))
        return hmac.compare_digest(actual, expected)
    except Exception:
        return False


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def _load_secret(path: str) -> bytes:
    if settings.auth_secret:
        return settings.auth_secret.encode("utf-8")
    if path == ":memory:":
        return _MEMORY_SECRET
    secret_path = Path(path).parent / ".auth_secret"
    try:
        if secret_path.is_file():
            data = secret_path.read_bytes().strip()
            if len(data) >= 32:
                return data
    except OSError:
        logger.warning("读取 AUTH secret 失败: %s", secret_path, exc_info=True)
    secret = secrets.token_hex(32).encode("ascii")
    try:
        secret_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(secret_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(fd, secret)
        finally:
            os.close(fd)
        return secret
    except FileExistsError:
        # 另一个 worker 刚创建文件可能尚未写完，短暂重试读取避免各自生成不同密钥
        for _ in range(20):
            try:
                data = secret_path.read_bytes().strip()
                if len(data) >= 32:
                    return data
            except OSError:
                pass
            time.sleep(0.05)
    except OSError:
        logger.warning("写入 AUTH secret 失败，使用进程临时密钥: %s", secret_path, exc_info=True)
    return secrets.token_hex(32).encode("ascii")


_MEMORY_SECRET = secrets.token_hex(32).encode("ascii")


def _row_user(row: sqlite3.Row) -> dict:
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "created_at": row["created_at"],
        "token_version": int(row["token_version"]) if "token_version" in row.keys() else 0,
        "disabled": bool(row["disabled"]) if "disabled" in row.keys() else False,
    }


class RateLimiter:
    """进程内滑动窗口限流（多 worker 时每进程独立计数，配合账号锁定兜底）。"""

    def __init__(self, max_events: int, window_seconds: float) -> None:
        self.max_events = max(1, int(max_events))
        self.window_seconds = max(1.0, float(window_seconds))
        self._events: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        current = time.time() if now is None else now
        cutoff = current - self.window_seconds
        with self._lock:
            events = [t for t in self._events.get(key, []) if t > cutoff]
            if len(events) >= self.max_events:
                self._events[key] = events
                return False
            events.append(current)
            self._events[key] = events
            return True

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


class UserStore:
    """用户账户与签名令牌（SQLite，与文档/会话库共用 WAL 注册表数据库）。"""

    def __init__(self, path: str | None = None, secret: str | bytes | None = None) -> None:
        raw = path or settings.docqa_registry
        self.path = raw
        if secret is not None:
            self.secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        else:
            self.secret = _load_secret(raw)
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
            "SELECT version FROM schema_meta WHERE component = 'user_store'"
        ).fetchone()
        version = int(row["version"]) if row else 0
        if version < 1:
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'user',
                    created_at TEXT NOT NULL,
                    token_version INTEGER NOT NULL DEFAULT 0,
                    failed_attempts INTEGER NOT NULL DEFAULT 0,
                    locked_until REAL NOT NULL DEFAULT 0,
                    disabled INTEGER NOT NULL DEFAULT 0
                )"""
            )
            version = 2
        elif version < 2:
            cols = {
                str(r["name"])
                for r in self._db.execute("PRAGMA table_info(users)").fetchall()
            }
            if "token_version" not in cols:
                self._db.execute(
                    "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 0"
                )
            if "failed_attempts" not in cols:
                self._db.execute(
                    "ALTER TABLE users ADD COLUMN failed_attempts INTEGER NOT NULL DEFAULT 0"
                )
            if "locked_until" not in cols:
                self._db.execute(
                    "ALTER TABLE users ADD COLUMN locked_until REAL NOT NULL DEFAULT 0"
                )
            version = 2
        if version < 3:
            cols = {
                str(r["name"])
                for r in self._db.execute("PRAGMA table_info(users)").fetchall()
            }
            if "disabled" not in cols:
                self._db.execute(
                    "ALTER TABLE users ADD COLUMN disabled INTEGER NOT NULL DEFAULT 0"
                )
            self._db.execute(
                """CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    event TEXT NOT NULL,
                    actor_id TEXT NOT NULL DEFAULT '',
                    actor_username TEXT NOT NULL DEFAULT '',
                    target_id TEXT NOT NULL DEFAULT '',
                    target_username TEXT NOT NULL DEFAULT '',
                    ip TEXT NOT NULL DEFAULT '',
                    detail TEXT NOT NULL DEFAULT ''
                )"""
            )
            version = 3
        if version:
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('user_store', ?)",
                (version,),
            )
            self._db.commit()

    def schema_version(self) -> int:
        with self._lock:
            row = self._db.execute(
                "SELECT version FROM schema_meta WHERE component = 'user_store'"
            ).fetchone()
        return int(row["version"]) if row else 0

    def count_users(self) -> int:
        with self._lock:
            row = self._db.execute("SELECT COUNT(*) AS c FROM users").fetchone()
        return int(row["c"])

    def get_user(self, user_id: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _row_user(row) if row else None

    def get_by_username(self, username: str) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE username = ?", (username.strip(),)).fetchone()
        return _row_user(row) if row else None

    def list_users(self) -> list[dict]:
        with self._lock:
            rows = self._db.execute("SELECT * FROM users ORDER BY created_at, id").fetchall()
        return [_row_user(r) for r in rows]

    def first_admin(self) -> dict | None:
        with self._lock:
            row = self._db.execute(
                "SELECT * FROM users WHERE role = 'admin' ORDER BY created_at, id LIMIT 1"
            ).fetchone()
        return _row_user(row) if row else None

    def register(self, username: str, password: str, *, role: str | None = None) -> tuple[dict, bool]:
        name = (username or "").strip()
        if not USERNAME_RE.match(name):
            raise ValueError("用户名需为 3-32 位字母、数字、下划线、点或短横线")
        if role is not None and role not in ("admin", "user"):
            raise ValueError("角色只能是 admin 或 user")
        pwd = validate_password(password)
        user_id = "u" + uuid.uuid4().hex[:12]
        first = False
        with self._lock:
            existing = self._db.execute("SELECT 1 FROM users WHERE username = ?", (name,)).fetchone()
            if existing:
                raise ValueError("用户名已存在")
            count = int(self._db.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"])
            first = count == 0
            assigned_role = role or ("admin" if first else "user")
            try:
                self._db.execute(
                    "INSERT INTO users(id, username, password_hash, role, created_at) VALUES (?,?,?,?,?)",
                    (user_id, name, hash_password(pwd), assigned_role, _now_iso()),
                )
                self._db.commit()
            except sqlite3.IntegrityError as exc:
                self._db.rollback()
                raise ValueError("用户名已存在") from exc
        user = self.get_user(user_id)
        if user is None:
            raise RuntimeError("创建用户后读取失败")
        return user, first

    def login_lock_remaining(self, username: str) -> int:
        name = (username or "").strip()
        with self._lock:
            row = self._db.execute(
                "SELECT locked_until FROM users WHERE username = ?", (name,)
            ).fetchone()
        if row is None:
            return 0
        remaining = float(row["locked_until"] or 0) - time.time()
        return max(0, math.ceil(remaining))

    def authenticate(self, username: str, password: str) -> dict | None:
        name = (username or "").strip()
        now = time.time()
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE username = ?", (name,)).fetchone()
            if row is None:
                # 仍做一次哈希，降低按用户名探测的时序差异
                verify_password(password or "", hash_password("dummy-password", iterations=1000))
                return None
            if float(row["locked_until"] or 0) > now:
                return None
            if not verify_password(password or "", row["password_hash"]):
                failed = int(row["failed_attempts"] or 0) + 1
                locked_until = 0.0
                if failed >= MAX_LOGIN_FAILURES:
                    locked_until = now + LOCKOUT_SECONDS
                    failed = 0
                self._db.execute(
                    "UPDATE users SET failed_attempts = ?, locked_until = ? WHERE id = ?",
                    (failed, locked_until, row["id"]),
                )
                self._db.commit()
                return None
            if int(row["disabled"] or 0):
                return None
            if int(row["failed_attempts"] or 0) or float(row["locked_until"] or 0):
                self._db.execute(
                    "UPDATE users SET failed_attempts = 0, locked_until = 0 WHERE id = ?",
                    (row["id"],),
                )
                self._db.commit()
                row = self._db.execute("SELECT * FROM users WHERE id = ?", (row["id"],)).fetchone()
        return _row_user(row)

    def issue_token(self, user: dict, ttl_seconds: int = TOKEN_TTL_SECONDS) -> str:
        now = int(time.time())
        version = user.get("token_version")
        if version is None:
            fresh = self.get_user(str(user.get("id", "")))
            version = fresh.get("token_version", 0) if fresh else 0
        payload = {
            "sub": user["id"],
            "username": user["username"],
            "iat": now,
            "exp": now + int(ttl_seconds),
            "ver": int(version),
        }
        body = _b64e(json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        sig = hmac.new(self.secret, body.encode("ascii"), hashlib.sha256).digest()
        return f"{body}.{_b64e(sig)}"

    def verify_token(self, token: str) -> dict | None:
        if not token or "." not in token:
            return None
        body, sig_text = token.rsplit(".", 1)
        expected = hmac.new(self.secret, body.encode("ascii"), hashlib.sha256).digest()
        try:
            actual = _b64d(sig_text)
            if not hmac.compare_digest(actual, expected):
                return None
            payload = json.loads(_b64d(body).decode("utf-8"))
            if int(payload.get("exp", 0)) < int(time.time()):
                return None
            sub = str(payload.get("sub", ""))
            version = payload.get("ver")
            if not isinstance(version, int):
                return None
        except Exception:
            return None
        user = self.get_user(sub)
        if user is None or user.get("disabled"):
            return None
        if int(user.get("token_version", 0)) != version:
            return None
        return user

    def revoke_tokens(self, user_id: str) -> bool:
        """吊销用户所有已签发令牌（登出/改密/重置时递增 token_version）。"""
        with self._lock:
            cur = self._db.execute(
                "UPDATE users SET token_version = token_version + 1 WHERE id = ?",
                (user_id,),
            )
            self._db.commit()
        return cur.rowcount > 0

    def change_password(self, user_id: str, old_password: str, new_password: str) -> dict:
        pwd = validate_password(new_password)
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise ValueError("用户不存在")
            if not verify_password(old_password or "", row["password_hash"]):
                raise ValueError("当前密码错误")
            self._db.execute(
                "UPDATE users SET password_hash = ?, token_version = token_version + 1, "
                "failed_attempts = 0, locked_until = 0 WHERE id = ?",
                (hash_password(pwd), user_id),
            )
            self._db.commit()
        updated = self.get_user(user_id)
        if updated is None:
            raise RuntimeError("修改密码后读取用户失败")
        return updated

    def reset_password(self, user_id: str, new_password: str | None = None) -> tuple[dict, str]:
        """管理员重置密码：未提供新密码时生成一次性随机密码并返回。"""
        pwd = validate_password(new_password) if new_password else secrets.token_urlsafe(9)
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise ValueError("用户不存在")
            self._db.execute(
                "UPDATE users SET password_hash = ?, token_version = token_version + 1, "
                "failed_attempts = 0, locked_until = 0 WHERE id = ?",
                (hash_password(pwd), user_id),
            )
            self._db.commit()
        updated = self.get_user(user_id)
        if updated is None:
            raise RuntimeError("重置密码后读取用户失败")
        return updated, pwd

    def set_role(self, user_id: str, role: str) -> dict:
        if role not in ("admin", "user"):
            raise ValueError("角色只能是 admin 或 user")
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise ValueError("用户不存在")
            if row["role"] == "admin" and role != "admin":
                admins = int(
                    self._db.execute(
                        "SELECT COUNT(*) AS c FROM users WHERE role = 'admin' AND disabled = 0"
                    ).fetchone()["c"]
                )
                if admins <= 1:
                    raise ValueError("不能降级最后一个管理员（需保留至少一个活跃管理员）")
            self._db.execute("UPDATE users SET role = ? WHERE id = ?", (role, user_id))
            self._db.commit()
        updated = self.get_user(user_id)
        if updated is None:
            raise RuntimeError("更新角色后读取用户失败")
        return updated

    def delete_user(self, user_id: str) -> bool:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise ValueError("用户不存在")
            if row["role"] == "admin" and not int(row["disabled"] or 0):
                admins = int(
                    self._db.execute(
                        "SELECT COUNT(*) AS c FROM users WHERE role = 'admin' AND disabled = 0"
                    ).fetchone()["c"]
                )
                if admins <= 1:
                    raise ValueError("不能删除最后一个管理员（需保留至少一个活跃管理员）")
            self._db.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self._db.commit()
        return True

    def set_disabled(self, user_id: str, disabled: bool) -> dict:
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if row is None:
                raise ValueError("用户不存在")
            if disabled and row["role"] == "admin":
                admins = int(
                    self._db.execute(
                        "SELECT COUNT(*) AS c FROM users WHERE role = 'admin' AND disabled = 0"
                    ).fetchone()["c"]
                )
                if admins <= 1:
                    raise ValueError("不能禁用最后一个管理员")
            self._db.execute(
                "UPDATE users SET disabled = ? WHERE id = ?", (1 if disabled else 0, user_id)
            )
            if disabled:
                self._db.execute(
                    "UPDATE users SET token_version = token_version + 1 WHERE id = ?", (user_id,)
                )
            self._db.commit()
        updated = self.get_user(user_id)
        if updated is None:
            raise RuntimeError("更新禁用状态后读取用户失败")
        return updated

    def add_audit(
        self,
        event: str,
        *,
        actor_id: str = "",
        actor_username: str = "",
        target_id: str = "",
        target_username: str = "",
        ip: str = "",
        detail: str = "",
    ) -> int:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO audit_log(ts, event, actor_id, actor_username, target_id, target_username, ip, detail) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (_now_iso(), event, actor_id, actor_username, target_id, target_username, ip, detail),
            )
            self._db.commit()
            return int(cur.lastrowid or 0)

    def list_audit(self, limit: int = 200) -> list[dict]:
        capped = max(1, min(int(limit), 1000))
        with self._lock:
            rows = self._db.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (capped,)
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "ts": r["ts"],
                "event": r["event"],
                "actor_id": r["actor_id"],
                "actor_username": r["actor_username"],
                "target_id": r["target_id"],
                "target_username": r["target_username"],
                "ip": r["ip"],
                "detail": r["detail"],
            }
            for r in rows
        ]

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
