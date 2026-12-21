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


def _real_ocr_enabled() -> bool:
    return os.environ.get("OCR_REAL_TEST") == "1"


def _find_font_path() -> str | None:
    for cand in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        r"C://Windows//Fonts//arialbd.ttf",
        r"C://Windows//Fonts//arial.ttf",
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _render_text_image(text: str):
    from PIL import ImageDraw, ImageFont

    font_path = _find_font_path()
    if font_path is None:
        pytest.skip("未找到可用系统字体，跳过真实 OCR 渲染测试")
    img = Image.new("RGB", (960, 240), "white")
    draw = ImageDraw.Draw(img)
    draw.text((40, 70), text, fill="black", font=ImageFont.truetype(font_path, 56))
    return img


def _image_only_pdf(img) -> bytes:
    import io

    from pypdf import PdfWriter
    from pypdf.generic import (
        DecodedStreamObject,
        DictionaryObject,
        NameObject,
        NumberObject,
        StreamObject,
    )

    writer = PdfWriter()
    page = writer.add_blank_page(width=420, height=300)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    stream_obj = StreamObject()
    stream_obj._data = buf.getvalue()
    stream_obj[NameObject("/Type")] = NameObject("/XObject")
    stream_obj[NameObject("/Subtype")] = NameObject("/Image")
    stream_obj[NameObject("/Width")] = NumberObject(img.size[0])
    stream_obj[NameObject("/Height")] = NumberObject(img.size[1])
    stream_obj[NameObject("/ColorSpace")] = NameObject("/DeviceRGB")
    stream_obj[NameObject("/BitsPerComponent")] = NumberObject(8)
    stream_obj[NameObject("/Filter")] = NameObject("/DCTDecode")
    xobjects = DictionaryObject()
    xobjects[NameObject("/Im0")] = writer._add_object(stream_obj)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/XObject"): xobjects}
    )
    content = DecodedStreamObject()
    content.set_data(b"q 420 0 0 300 0 0 cm /Im0 Do Q")
    page[NameObject("/Contents")] = writer._add_object(content)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


@pytest.mark.skipif(not _real_ocr_enabled(), reason="设置 OCR_REAL_TEST=1 才运行真实 OCR 引擎")
def test_real_ocr_engine_reads_rendered_text():
    img = _render_text_image("CT-001 TACTICAL 9000")
    text = ocr.ocr_pil_image(img)
    upper = text.upper()
    assert "CT" in upper or "9000" in upper, text


@pytest.mark.skipif(not _real_ocr_enabled(), reason="设置 OCR_REAL_TEST=1 才运行真实 OCR 引擎")
def test_real_ocr_scanned_pdf_ingest_parse():
    from ingest import parse_pdf

    img = _render_text_image("CT-001 TACTICAL 9000")
    data = _image_only_pdf(img)
    chunks = parse_pdf(data)
    assert len(chunks) >= 1
    text = "".join(c["text"] for c in chunks).upper()
    assert "CT" in text or "9000" in text, text
