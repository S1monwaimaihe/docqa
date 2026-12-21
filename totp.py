"""纯标准库 TOTP（RFC 6238，HMAC-SHA1，30 秒窗口），用于两步验证。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import struct
import time
from urllib.parse import quote


def generate_secret() -> str:
    return base64.b32encode(secrets.token_bytes(20)).decode("ascii").rstrip("=")


def _normalize_secret(secret: str) -> bytes:
    padded = secret.upper().strip()
    padded += "=" * (-len(padded) % 8)
    return base64.b32decode(padded)


def hotp(secret: str, counter: int, digits: int = 6) -> str:
    key = _normalize_secret(secret)
    msg = struct.pack(">Q", int(counter))
    digest = hmac.new(key, msg, hashlib.sha1).digest()
    offset = digest[-1] & 0x0F
    code = struct.unpack(">I", digest[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(code % (10**digits)).zfill(digits)


def totp_now(secret: str, *, timestamp: float | None = None, step: int = 30, digits: int = 6) -> str:
    current = time.time() if timestamp is None else timestamp
    return hotp(secret, int(current // step), digits)


def verify_totp(secret: str, code: str, *, timestamp: float | None = None, window: int = 1) -> bool:
    if not secret or not code:
        return False
    cleaned = "".join(ch for ch in str(code).strip() if ch.isdigit())
    if len(cleaned) != 6:
        return False
    current = time.time() if timestamp is None else timestamp
    counter = int(current // 30)
    for offset in range(-max(0, window), max(0, window) + 1):
        if hmac.compare_digest(hotp(secret, counter + offset), cleaned):
            return True
    return False


def provisioning_uri(secret: str, username: str, issuer: str = "docqa") -> str:
    label = quote(f"{issuer}:{username}")
    return (
        f"otpauth://totp/{label}?secret={secret}&issuer={quote(issuer)}"
        f"&algorithm=SHA1&digits=6&period=30"
    )
