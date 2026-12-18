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


def make_pdf_with_image(text: str = "CT-001 sample", size: tuple[int, int] = (320, 180)) -> bytes:
    """生成一页同时含可提取文字与一张内嵌 JPEG 的 PDF，用于图片接口测试。"""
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
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 100, 180)).save(buf, format="JPEG", quality=80)
    jpg = buf.getvalue()
    img = StreamObject()
    img._data = jpg
    img[NameObject("/Type")] = NameObject("/XObject")
    img[NameObject("/Subtype")] = NameObject("/Image")
    img[NameObject("/Width")] = NumberObject(size[0])
    img[NameObject("/Height")] = NumberObject(size[1])
    img[NameObject("/ColorSpace")] = NameObject("/DeviceRGB")
    img[NameObject("/BitsPerComponent")] = NumberObject(8)
    img[NameObject("/Filter")] = NameObject("/DCTDecode")
    img_ref = w._add_object(img)
    page[NameObject("/Resources")][NameObject("/XObject")] = DictionaryObject({NameObject("/Im0"): img_ref})
    stream = DecodedStreamObject()
    stream.set_data(
        f"BT /F1 12 Tf 20 270 Td ({text}) Tj ET q {size[0]} 0 0 {size[1]} 50 60 cm /Im0 Do Q".encode("ascii")
    )
    page[NameObject("/Contents")] = w._add_object(stream)
    out = io.BytesIO()
    w.write(out)
    return out.getvalue()
