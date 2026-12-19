import os
import time

import pytest

from proclock import cross_process_lock


def test_cross_process_lock_excludes_and_releases(tmp_path):
    target = tmp_path / "registry.sqlite"
    with cross_process_lock(str(target), timeout=1.0):
        lock_file = tmp_path / "registry.sqlite.lock"
        assert lock_file.is_file()
        with pytest.raises(TimeoutError, match="等待跨进程锁超时"):
            with cross_process_lock(str(target), timeout=0.15):
                pass
    assert not (tmp_path / "registry.sqlite.lock").exists()


def test_cross_process_lock_takes_over_stale_lock(tmp_path):
    target = tmp_path / "db"
    lock_file = tmp_path / "db.lock"
    lock_file.write_text("old", encoding="utf-8")
    old = time.time() - 300
    os.utime(lock_file, (old, old))
    with cross_process_lock(str(target), timeout=1.0, stale=60.0):
        assert lock_file.is_file()
    assert not lock_file.exists()


def test_cross_process_lock_creates_parent_directory(tmp_path):
    target = tmp_path / "nested" / "dir" / "file.sqlite"
    with cross_process_lock(str(target), timeout=1.0):
        assert (target.parent / "file.sqlite.lock").is_file()
