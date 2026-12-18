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
