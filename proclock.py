import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


@contextmanager
def cross_process_lock(path: str, timeout: float = 60.0, stale: float = 120.0) -> Iterator[None]:
    """基于 O_CREAT|O_EXCL 锁文件的跨进程互斥（Windows/Linux 通用，适合共享数据目录）。

    用于 SQLite 首次建库/迁移等短临界区；进程异常退出留下的锁在 stale 秒后可被接管。
    """
    lock_path = Path(f"{path}.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + timeout
    acquired = False
    while time.time() < deadline:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            try:
                os.write(fd, str(os.getpid()).encode("ascii"))
            finally:
                os.close(fd)
            acquired = True
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > stale:
                    lock_path.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.05)
        except OSError:
            time.sleep(0.05)
    if not acquired:
        raise TimeoutError(f"等待跨进程锁超时: {lock_path}")
    try:
        yield
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
