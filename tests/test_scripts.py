import json
import os
import sys
from pathlib import Path

import pytest

from scripts import backup as backup_mod
from scripts import prune_images as prune_mod
from scripts import restore as restore_mod


def _make_cache(root: Path) -> None:
    for doc, page, when, size in (
        ("docA", "1", 1_700_000_000, 200),
        ("docA", "2", 1_700_100_000, 200),
        ("docB", "1", 1_700_200_000, 200),
    ):
        d = root / doc / page
        d.mkdir(parents=True)
        f = d / "image.jpg"
        f.write_bytes(b"x" * size)
        os.utime(f, (when, when))


def test_prune_images_cli_requires_limit(tmp_path, monkeypatch):
    argv = ["prune_images.py"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        prune_mod.main()


def test_prune_images_cli_dry_run_and_actual(tmp_path, capsys, monkeypatch):
    cache = tmp_path / "images"
    _make_cache(cache)
    argv = [
        "prune_images.py",
        "--cache-dir",
        str(cache),
        "--max-mb",
        "0",
        "--dry-run",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    prune_mod.main()
    out = json.loads(capsys.readouterr().out)
    assert out["dry_run"] is True
    assert out["removed_pages"] == 3
    assert (cache / "docA" / "1" / "image.jpg").is_file()

    argv.remove("--dry-run")
    monkeypatch.setattr(sys, "argv", argv)
    prune_mod.main()
    out2 = json.loads(capsys.readouterr().out)
    assert out2["dry_run"] is False and out2["removed_pages"] == 3
    assert not (cache / "docA").exists()


def test_restore_data_missing_manifest_and_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        restore_mod.restore_data(tmp_path / "missing", tmp_path / "data", include_qdrant=False)

    bk = tmp_path / "bk"
    bk.mkdir()
    (bk / "manifest.json").write_text(
        json.dumps({"sqlite_files": [{"name": "registry.sqlite"}], "uploads": [], "source_pdfs": []}),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError):
        restore_mod.restore_data(bk, tmp_path / "data", include_qdrant=False)


def test_backup_skips_qdrant_and_creates_empty_manifest(tmp_path):
    data = tmp_path / "empty_data"
    data.mkdir()
    manifest = backup_mod.backup_data(data, tmp_path / "out", include_qdrant=False)
    assert manifest["sqlite_files"] == []
    assert manifest["uploads"] == []
    assert manifest["source_pdfs"] == []
    assert (tmp_path / "out" / "manifest.json").is_file()


def test_dedupe_uploads_keeps_canonical_and_archives(tmp_path):
    from scripts import dedupe_uploads as dedupe_mod

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "doc1.pdf").write_bytes(b"%PDF-same-content")
    (uploads / "original-name.pdf").write_bytes(b"%PDF-same-content")
    (uploads / "other.pdf").write_bytes(b"%PDF-other")
    archive = tmp_path / "archive"

    dry = dedupe_mod.dedupe_uploads(uploads, tmp_path / "missing.sqlite")
    assert dry["applied"] is False and len(dry["duplicates"]) == 1
    assert (uploads / "original-name.pdf").is_file()

    result = dedupe_mod.dedupe_uploads(
        uploads, tmp_path / "missing.sqlite", apply=True, archive_dir=archive
    )
    assert result["applied"] is True
    assert result["duplicates"][0]["name"] == "original-name.pdf"
    assert not (uploads / "original-name.pdf").exists()
    assert (archive / "original-name.pdf").is_file()
    assert (uploads / "doc1.pdf").is_file() and (uploads / "other.pdf").is_file()


def test_backup_restore_with_separate_sqlite_dir(tmp_path):
    import sqlite3

    from scripts import backup as backup_mod
    from scripts import restore as restore_mod

    data = tmp_path / "data"
    sqlite_dir = tmp_path / "sqlite"
    (data / "uploads").mkdir(parents=True)
    sqlite_dir.mkdir()
    conn = sqlite3.connect(sqlite_dir / "registry.sqlite")
    conn.execute("CREATE TABLE t (x TEXT)")
    conn.execute("INSERT INTO t VALUES ('ok')")
    conn.commit()
    conn.close()
    (data / "uploads" / "a.pdf").write_bytes(b"%PDF-a")

    out = tmp_path / "bk"
    manifest = backup_mod.backup_data(
        data, out, include_qdrant=False, sqlite_dir=sqlite_dir
    )
    assert [f["name"] for f in manifest["sqlite_files"]] == ["registry.sqlite"]

    target_data = tmp_path / "restored_data"
    target_sqlite = tmp_path / "restored_sqlite"
    result = restore_mod.restore_data(
        out, target_data, include_qdrant=False, sqlite_dir=target_sqlite
    )
    assert result["sqlite_files"] == ["registry.sqlite"]
    conn = sqlite3.connect(target_sqlite / "registry.sqlite")
    try:
        assert conn.execute("SELECT x FROM t").fetchone()[0] == "ok"
    finally:
        conn.close()
    assert (target_data / "uploads" / "a.pdf").is_file()

    assert backup_mod.prune_backups(tmp_path, keep=0) == []


def test_migrate_to_named_volume_plan_and_apply(tmp_path):
    from scripts import migrate_to_named_volume as mig

    data = tmp_path / "data"
    (data / "uploads").mkdir(parents=True)
    (data / "images" / "doc").mkdir(parents=True)
    (data / "registry.sqlite").write_bytes(b"db")
    (data / ".auth_secret").write_text("secret", encoding="utf-8")
    (data / "uploads" / "a.pdf").write_bytes(b"%PDF")

    plans = mig.build_plan(data)
    assert [p.volume for p in plans] == [mig.VOL_SQLITE, mig.VOL_UPLOADS, mig.VOL_IMAGES]
    assert plans[0].labels == ["registry.sqlite", ".auth_secret"]

    logged: list[str] = []
    cmds = mig.migrate(plans, apply=False, log=logged.append)
    assert len(cmds) == 3 and any("[dry-run]" in x for x in logged)

    calls: list[list[str]] = []

    def fake_runner(cmd: list[str]) -> int:
        calls.append(cmd)
        return 0

    mig.migrate(plans, apply=True, runner=fake_runner, log=lambda _: None)
    assert sum(1 for c in calls if c[:3] == ["docker", "volume", "create"]) == 3
    runs = [c for c in calls if c[:2] == ["docker", "run"]]
    assert len(runs) == 3
    assert any("1000:1000" in " ".join(c) for c in runs)


def test_load_test_summarize_and_run(monkeypatch):
    from scripts import load_test as lt

    summary = lt.summarize([10.0, 20.0, 30.0, 40.0], [200, 200, 500, "error:TimeoutError"], 2.0, ["x"])
    assert summary["requests"] == 4
    assert summary["errors"] == 2 and summary["error_rate"] == 0.5
    assert summary["status_counts"] == {"200": 2, "500": 1, "error:TimeoutError": 1}
    assert summary["latency_ms"]["p50"] == 25.0
    assert summary["latency_ms"]["max"] == 40.0
    assert lt.percentile([], 95) == 0.0
    assert lt.percentile([5.0], 95) == 5.0

    calls: list[str] = []

    def fake_request(url, **kwargs):
        calls.append(url)
        return 200, 3.5

    monkeypatch.setattr(lt, "_request_once", fake_request)
    result = lt.run_load("http://example.test", "/health", concurrency=4, count=20, duration=0)
    assert result["requests"] == 20 and result["errors"] == 0
    assert result["status_counts"] == {"200": 20}
    assert len(calls) == 20 and all(c.endswith("/health") for c in calls)
