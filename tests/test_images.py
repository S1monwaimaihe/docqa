
import images
from tests.helpers import make_pdf_with_image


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
    cached = images.get_image_file(doc, 1, 0)
    assert cached is not None and cached.read_bytes()[:2] == b"\xff\xd8"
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
