import io
import os

import pytest
from PIL import Image

import ocr


def test_ocr_pil_image_formats_lines_and_handles_errors(monkeypatch):
    class FakeEngine:
        def __call__(self, image):
            assert image.mode == "RGB"
            return ([[[0, 0, 1, 1], " CT-001 手枪局 "], [[0, 0, 1, 1], "A 爆弹"], ["bad"]], None)

    monkeypatch.setattr(ocr, "_engine", FakeEngine())
    monkeypatch.setattr(ocr, "_failed", False)
    img = Image.new("RGBA", (8, 8), (255, 0, 0, 0))
    assert ocr.ocr_pil_image(img) == "CT-001 手枪局\nA 爆弹"

    class BrokenEngine:
        def __call__(self, image):
            raise RuntimeError("boom")

    monkeypatch.setattr(ocr, "_engine", BrokenEngine())
    assert ocr.ocr_pil_image(img) == ""


def test_get_engine_failure_is_latched(monkeypatch):
    monkeypatch.setattr(ocr, "_engine", None)
    monkeypatch.setattr(ocr, "_failed", False)

    class BrokenRapidOCR:
        def __init__(self):
            raise RuntimeError("missing model")

    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "rapidocr_onnxruntime":
            return type("Mod", (), {"RapidOCR": BrokenRapidOCR})
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert ocr._get_engine() is None
    assert ocr._failed is True
    assert ocr._get_engine() is None


def test_ocr_image_bytes_uses_pil(monkeypatch):
    class FakeEngine:
        def __call__(self, image):
            return ([[[0, 0, 1, 1], "T-001 扫描页"]], None)

    monkeypatch.setattr(ocr, "_engine", FakeEngine())
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), "white").save(buf, format="PNG")
    assert ocr.ocr_image_bytes(buf.getvalue()) == "T-001 扫描页"


@pytest.mark.skipif(os.environ.get("OCR_REAL_TEST") != "1", reason="设置 OCR_REAL_TEST=1 才运行真实 OCR 引擎")
def test_real_ocr_engine_reads_rendered_text():
    from PIL import ImageDraw

    img = Image.new("RGB", (640, 180), "white")
    draw = ImageDraw.Draw(img)
    draw.text((30, 60), "CT-001 TACTICAL", fill="black")
    text = ocr.ocr_pil_image(img)
    assert "CT" in text.upper() or "001" in text
