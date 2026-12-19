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
