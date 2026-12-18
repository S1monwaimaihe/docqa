import io

import numpy as np
from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    StreamObject,
)


class FakeEmbedModel:
    def encode(self, texts, normalize_embeddings=True, show_progress_bar=False):
        return np.array([[1.0] + [0.0] * 511 for _ in texts], dtype=float)


def make_pdf(text: str) -> bytes:
    w = PdfWriter()
    page = w.add_blank_page(width=300, height=200)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})}
    )
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode("ascii"))
    page[NameObject("/Contents")] = w._add_object(stream)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def _pattern_image(size: tuple[int, int], shift: int = 0):
    width, height = size
    xs = ((np.arange(width) * 3 + shift) % 256).astype(np.uint8)
    ys = ((np.arange(height) * 4 + shift) % 256).astype(np.uint8)
    arr = np.stack(
        [np.tile(xs, (height, 1)), np.tile(ys[:, None], (1, width)), np.full((height, width), 80, dtype=np.uint8)],
        axis=-1,
    )
    return Image.fromarray(arr, "RGB")


def make_pdf_from_pil(im: Image.Image, text: str = "CT-001 sample", two_images: bool = False) -> bytes:
    """把 PIL Image（可选第二张）与可提取文字放进单页 PDF。"""
    w = PdfWriter()
    page = w.add_blank_page(width=420, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): w._add_object(font)})}
    )
    images = [im]
    if two_images:
        images.append(_pattern_image(im.size, shift=90))
    xobjects = DictionaryObject()
    draw_ops = []
    for idx, pil in enumerate(images):
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=80)
        img = StreamObject()
        img._data = buf.getvalue()
        img[NameObject("/Type")] = NameObject("/XObject")
        img[NameObject("/Subtype")] = NameObject("/Image")
        img[NameObject("/Width")] = NumberObject(pil.size[0])
        img[NameObject("/Height")] = NumberObject(pil.size[1])
        img[NameObject("/ColorSpace")] = NameObject("/DeviceRGB")
        img[NameObject("/BitsPerComponent")] = NumberObject(8)
        img[NameObject("/Filter")] = NameObject("/DCTDecode")
        ref = w._add_object(img)
        xobjects[NameObject(f"/Im{idx}")] = ref
        x = 40 + idx * 190
        draw_ops.append(f"q 170 0 0 110 {x} 70 cm /Im{idx} Do Q")
    page[NameObject("/Resources")][NameObject("/XObject")] = xobjects
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 270 Td ({text}) Tj ET ".encode("ascii") + " ".join(draw_ops).encode("ascii"))
    page[NameObject("/Contents")] = w._add_object(stream)
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()


def make_pdf_with_image(
    text: str = "CT-001 sample", size: tuple[int, int] = (320, 180), two_images: bool = False
) -> bytes:
    """生成一页同时含可提取文字与 1~2 张内嵌 JPEG 的 PDF，图片铺满非纯色内容（无边框可裁）。"""
    return make_pdf_from_pil(_pattern_image(size), text=text, two_images=two_images)
