import io
import logging
import threading
from typing import Any

from PIL import Image

logger = logging.getLogger("docqa.ocr")
_engine: Any = None
_failed = False
_lock = threading.RLock()


def _get_engine():
    global _engine, _failed
    if _engine is not None or _failed:
        return _engine
    with _lock:
        if _engine is None and not _failed:
            try:
                from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-untyped]

                _engine = RapidOCR()
                logger.info("RapidOCR 已初始化")
            except Exception:
                _failed = True
                logger.warning("RapidOCR 不可用，扫描版 PDF 将无法识别", exc_info=True)
    return _engine


def ocr_pil_image(image: Image.Image) -> str:
    """对 PIL Image 做 OCR，返回按行拼接文本；不可用/失败返回空字符串。"""
    engine = _get_engine()
    if engine is None:
        return ""
    try:
        result, _ = engine(image.convert("RGB"))
    except Exception:
        logger.warning("OCR 识别失败", exc_info=True)
        return ""
    lines: list[str] = []
    for item in result or []:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            text = str(item[1]).strip()
            if text:
                lines.append(text)
    return "\n".join(lines)


def ocr_image_bytes(data: bytes) -> str:
    image = Image.open(io.BytesIO(data))
    image.load()
    return ocr_pil_image(image)
