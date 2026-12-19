import json
import sqlite3

from scripts import backup as backup_mod
from scripts import restore as restore_mod


def test_backup_restore_roundtrip(tmp_path, monkeypatch):
    data = tmp_path / "data"
    (data / "uploads").mkdir(parents=True)
    db = sqlite3.connect(data / "registry.sqlite")
    db.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, filename TEXT)")
    db.execute("INSERT INTO documents VALUES ('d1', 'a.pdf')")
    db.commit()
    db.close()
    (data / "uploads" / "a.pdf").write_bytes(b"%PDF-restore-me")
    (data / "builtin.pdf").write_bytes(b"%PDF-builtin")
    (data / "images").mkdir()
    (data / "images" / "junk.jpg").write_bytes(b"rebuildable")

    monkeypatch.setattr(
        backup_mod,
        "export_qdrant_snapshot",
        lambda url, collection: ("snap-1.snapshot", b"SNAPBYTES"),
    )
    out = tmp_path / "bk"
    manifest = backup_mod.backup_data(
        data, out, qdrant_url="http://q", collection="docqa_chunks", include_qdrant=True
    )
    assert manifest["qdrant_snapshot"]["file"] == "qdrant.snapshot"
    assert manifest["qdrant_snapshot"]["size"] == 9
    assert [u["name"] for u in manifest["uploads"]] == ["a.pdf"]
    assert [f["name"] for f in manifest["sqlite_files"]] == ["registry.sqlite"]
    assert [p["name"] for p in manifest["source_pdfs"]] == ["builtin.pdf"]
    assert (out / "qdrant.snapshot").read_bytes() == b"SNAPBYTES"
    assert not (out / "images").exists()

    monkeypatch.setattr(
        restore_mod,
        "restore_qdrant_snapshot",
        lambda base_url, collection, snapshot_path, recreate=False: {
            "collection": collection,
            "file": snapshot_path.name,
            "recreate": recreate,
        },
    )
    target = tmp_path / "restored"
    result = restore_mod.restore_data(
        out, target, qdrant_url="http://q", recreate_qdrant=True, clean_uploads=True
    )
    assert result["sqlite_files"] == ["registry.sqlite"] and result["uploads"] == 1
    assert result["qdrant"] == {"collection": "docqa_chunks", "file": "qdrant.snapshot", "recreate": True}
    conn = sqlite3.connect(target / "registry.sqlite")
    try:
        rows = conn.execute("SELECT id, filename FROM documents").fetchall()
    finally:
        conn.close()
    assert rows == [("d1", "a.pdf")]
    assert (target / "uploads" / "a.pdf").read_bytes() == b"%PDF-restore-me"
    assert (target / "builtin.pdf").read_bytes() == b"%PDF-builtin"
    assert result["source_pdfs"] == 1
    assert not (target / "images").exists()


def test_backup_without_qdrant(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    out = tmp_path / "bk2"
    manifest = backup_mod.backup_data(data, out, include_qdrant=False)
    assert manifest["qdrant_snapshot"] is None
    assert (out / "manifest.json").is_file()
    target = tmp_path / "restored2"
    result = restore_mod.restore_data(out, target, include_qdrant=False)
    assert result["sqlite_files"] == [] and result["uploads"] == 0


def test_prune_backups_keeps_newest(tmp_path):
    root = tmp_path / "backups"
    for i in range(5):
        d = root / f"b{i}"
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(
            json.dumps({"created_at": f"2026-12-19T0{i}:00:00+00:00"}), encoding="utf-8"
        )
    (root / "not-a-backup").mkdir()
    removed = backup_mod.prune_backups(root, keep=2)
    assert sorted(removed) == ["b0", "b1", "b2"]
    assert sorted(p.name for p in root.iterdir()) == ["b3", "b4", "not-a-backup"]
    assert backup_mod.prune_backups(root, keep=0) == []
