import base64
import hashlib
import hmac
import json
import logging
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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
    }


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
                    created_at TEXT NOT NULL
                )"""
            )
            self._db.execute(
                "INSERT OR REPLACE INTO schema_meta(component, version) VALUES ('user_store', 1)"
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
        pwd = password or ""
        if len(pwd) < PASSWORD_MIN:
            raise ValueError(f"密码至少 {PASSWORD_MIN} 位")
        if len(pwd) > PASSWORD_MAX:
            raise ValueError(f"密码不能超过 {PASSWORD_MAX} 位")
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

    def authenticate(self, username: str, password: str) -> dict | None:
        name = (username or "").strip()
        with self._lock:
            row = self._db.execute("SELECT * FROM users WHERE username = ?", (name,)).fetchone()
        if row is None:
            # 仍做一次哈希，降低按用户名探测的时序差异
            verify_password(password or "", hash_password("dummy-password", iterations=1000))
            return None
        if not verify_password(password or "", row["password_hash"]):
            return None
        return _row_user(row)

    def issue_token(self, user: dict, ttl_seconds: int = TOKEN_TTL_SECONDS) -> str:
        now = int(time.time())
        payload = {
            "sub": user["id"],
            "username": user["username"],
            "iat": now,
            "exp": now + int(ttl_seconds),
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
        except Exception:
            return None
        return self.get_user(sub)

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
