import os
import time

from PIL import Image, ImageDraw

import images
from tests.helpers import make_pdf_from_pil, make_pdf_with_image


def test_page_images_extracts_caches_and_cleans(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    cache = tmp_path / "images"
    uploads.mkdir()
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", cache)

    pdf = make_pdf_with_image("CT-001 sample", size=(320, 180))
    (uploads / "d1.pdf").write_bytes(pdf)
    doc = {"id": "d1", "filename": "x.pdf"}

    entries = images.page_images(doc, 1)
    assert len(entries) == 1
    assert entries[0]["width"] == 320 and entries[0]["height"] == 180
    assert entries[0]["thumb"].endswith("_thumb.webp")
    cached = images.get_image_file(doc, 1, 0)
    assert cached is not None and cached.read_bytes()[:2] == b"\xff\xd8"
    thumb = images.get_image_file(doc, 1, 0, thumb=True)
    assert thumb is not None
    data = thumb.read_bytes()
    assert data[:4] == b"RIFF" and b"WEBP" in data[:16]
    assert len(data) < len(cached.read_bytes())
    # 第二次直接读缓存清单
    assert images.page_images(doc, 1) == entries
    assert images.page_images(doc, 2) == []
    assert images.get_image_file(doc, 1, 99) is None

    # 源文件不存在时返回空（不报错）
    missing = {"id": "nope", "filename": "nope.pdf"}
    assert images.page_images(missing, 1) == []

    # 删除文档图片缓存
    images.remove_document_images("d1")
    assert not (cache / "d1").exists()


def test_page_images_trims_uniform_border(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    im = Image.new("RGB", (320, 180), (255, 255, 255))
    draw = ImageDraw.Draw(im)
    draw.rectangle([20, 20, 299, 159], fill=(30, 80, 160))
    draw.rectangle([50, 50, 130, 120], fill=(220, 180, 40))
    (uploads / "trim.pdf").write_bytes(make_pdf_from_pil(im, "CT-001 trim"))
    entries = images.page_images({"id": "trim", "filename": "trim.pdf"}, 1)
    assert len(entries) == 1
    # JPEG 压缩会让边缘有 1~3px 渗色，裁剪后应接近 280×140 且明显小于原图
    assert 270 <= entries[0]["width"] < 320
    assert 130 <= entries[0]["height"] < 180


def test_page_images_crops_desktop_screenshot_chrome(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    # 1600x900 模拟桌面截图：顶部 90px 浅色浏览器栏、右侧 60px 任务栏、底部 90px 深色控制条
    import numpy as np
    from PIL import Image
    arr = np.zeros((900, 1600, 3), dtype=np.uint8)
    arr[:, :] = (30, 35, 45)
    arr[:90, :, :] = (235, 235, 235)
    arr[:90:15, :, :] = (180, 180, 180)
    arr[810:, :, :] = (20, 20, 20)
    arr[810:814, :, :] = (60, 60, 60)
    arr[:, 1540:1541, :] = (245, 245, 245)
    arr[400:405, :, :] = (200, 120, 40)  # 避免内容区完全均匀
    arr[:, 700:705, :] = (200, 120, 40)
    screenshot = Image.fromarray(arr, "RGB")
    (uploads / "desk.pdf").write_bytes(make_pdf_from_pil(screenshot, "CT-001 desktop"))
    entries = images.page_images({"id": "desk", "filename": "desk.pdf"}, 1)
    assert len(entries) == 1
    # 顶部浏览器栏裁掉约 90px；底部裁到 90% 高度；右侧任务栏裁到 x=1540
    assert entries[0]["height"] <= 720
    assert entries[0]["width"] == 1540


def test_page_images_multiple_images(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    (uploads / "multi.pdf").write_bytes(make_pdf_with_image("CT-001 multi", two_images=True))
    entries = images.page_images({"id": "multi", "filename": "multi.pdf"}, 1)
    assert len(entries) == 2
    assert [e["index"] for e in entries] == [0, 1]
    assert {e["width"] for e in entries} == {320}


def test_page_images_falls_back_to_data_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "demo.pdf").write_bytes(make_pdf_with_image())
    monkeypatch.setattr(images, "UPLOAD_DIR", tmp_path / "data" / "uploads")
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "data" / "images")
    entries = images.page_images({"id": "demo-id", "filename": "demo.pdf"}, 1)
    assert len(entries) == 1


def test_page_images_invalid_pdf_returns_empty(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "bad.pdf").write_bytes(b"not a pdf")
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    assert images.page_images({"id": "bad", "filename": "bad.pdf"}, 1) == []


def test_remove_document_images_missing_is_noop(tmp_path, monkeypatch):
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", tmp_path / "images")
    images.remove_document_images("not-exist")


def test_resolve_source_pdf_prefers_source_path_and_falls_back(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "d1.pdf").write_bytes(b"%PDF-fake")
    (tmp_path / "custom.pdf").write_bytes(b"%PDF-fake")
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)

    doc = {"id": "d1", "filename": "x.pdf", "source_path": str(tmp_path / "custom.pdf")}
    assert images.resolve_source_pdf(doc) == tmp_path / "custom.pdf"
    # source_path 失效时回退旧约定路径
    doc_bad = {"id": "d1", "filename": "x.pdf", "source_path": str(tmp_path / "missing.pdf")}
    assert images.resolve_source_pdf(doc_bad) == uploads / "d1.pdf"


def test_backfill_source_paths(tmp_path, monkeypatch):
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "d1.pdf").write_bytes(b"%PDF-fake")
    monkeypatch.setattr(images, "UPLOAD_DIR", uploads)

    class FakeStore:
        def __init__(self):
            self.docs = [
                {"id": "d1", "filename": "a.pdf", "source_path": None},
                {"id": "d2", "filename": "missing.pdf", "source_path": None},
            ]

        def list_documents(self):
            return self.docs

        def set_source_path(self, doc_id, path):
            for d in self.docs:
                if d["id"] == doc_id:
                    d["source_path"] = path
                    return True
            return False

    store = FakeStore()
    assert images.backfill_source_paths(store) == 1
    assert store.docs[0]["source_path"] == (uploads / "d1.pdf").as_posix()
    assert store.docs[1]["source_path"] is None
    assert images.backfill_source_paths(store) == 0


def test_prune_image_cache_lru_dry_run_and_age(tmp_path, monkeypatch):
    root = tmp_path / "images"
    monkeypatch.setattr(images, "IMAGE_CACHE_DIR", root)
    now = time.time()
    for rel, size, age_s in (("d1/1", 100, 300), ("d1/2", 200, 200), ("d2/1", 300, 100)):
        page = root / rel
        page.mkdir(parents=True)
        f = page / "0.jpg"
        f.write_bytes(b"x" * size)
        mtime = now - age_s
        os.utime(f, (mtime, mtime))

    dry = images.prune_image_cache(max_mb=350 / 1024 / 1024, dry_run=True)
    assert dry["removed_pages"] == 2 and dry["freed_bytes"] == 300 and dry["kept_pages"] == 1
    assert (root / "d1" / "1").exists() and (root / "d1" / "2").exists()

    res = images.prune_image_cache(max_mb=350 / 1024 / 1024)
    assert res["removed_pages"] == 2 and res["kept_pages"] == 1 and res["remaining_bytes"] == 300
    assert not (root / "d1").exists() and (root / "d2" / "1" / "0.jpg").exists()

    old = root / "d3" / "9"
    old.mkdir(parents=True)
    f = old / "0.jpg"
    f.write_bytes(b"y" * 50)
    old_time = time.time() - 10 * 86400
    os.utime(f, (old_time, old_time))
    r_dry = images.prune_image_cache(max_age_days=1, dry_run=True)
    assert r_dry["removed_pages"] == 1 and old.exists()
    r_age = images.prune_image_cache(max_age_days=1)
    assert r_age["removed_pages"] == 1 and not (root / "d3").exists()
    assert images.prune_image_cache(max_mb=1, max_age_days=1)["kept_pages"] == 1
