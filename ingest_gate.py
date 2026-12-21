"""上传解析并发闸门：限制同时排队/执行的入库请求，避免大量上传占满线程池。"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from typing import Iterator


class IngestBusyError(RuntimeError):
    """入库队列已满或等待超时。"""


class IngestGate:
    """单进程内限制并行入库数，并限制等待队列长度与等待时间。"""

    def __init__(self, max_active: int = 1, max_waiting: int = 2, wait_timeout: float = 30.0) -> None:
        self.max_active = max(1, int(max_active))
        self.max_waiting = max(0, int(max_waiting))
        self.wait_timeout = max(0.0, float(wait_timeout))
        self._cond = threading.Condition()
        self._active = 0
        self._waiting = 0

    @property
    def active(self) -> int:
        with self._cond:
            return self._active

    @property
    def waiting(self) -> int:
        with self._cond:
            return self._waiting

    def reset(self) -> None:
        with self._cond:
            self._active = 0
            self._waiting = 0
            self._cond.notify_all()

    @contextmanager
    def slot(self) -> Iterator[None]:
        deadline = time.monotonic() + self.wait_timeout
        with self._cond:
            if self._active >= self.max_active and self._waiting >= self.max_waiting:
                raise IngestBusyError("入库队列繁忙，请稍后重试")
            while self._active >= self.max_active:
                self._waiting += 1
                try:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not self._cond.wait(timeout=remaining):
                        raise IngestBusyError("等待入库超时，请稍后重试")
                finally:
                    self._waiting -= 1
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active = max(0, self._active - 1)
                self._cond.notify_all()
