"""生成无版权风险的 Demo 示例 PDF（虚构内容，内置中文 CID 字体，可被 pypdf 提取文本）。

用法：uv run python scripts/generate_demo_docs.py [--out deploy/demo/docs]
"""

from __future__ import annotations

import argparse
import io
from pathlib import Path

from PIL import Image, ImageDraw
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
    NumberObject,
    StreamObject,
)


def _font_objects(writer: PdfWriter):
    cid = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/CIDFontType0"),
            NameObject("/BaseFont"): NameObject("/STSong-Light"),
            NameObject("/CIDSystemInfo"): DictionaryObject(
                {
                    NameObject("/Registry"): NameObject("/Adobe"),
                    NameObject("/Ordering"): NameObject("/GB1"),
                    NameObject("/Supplement"): NumberObject(4),
                }
            ),
            NameObject("/DW"): NumberObject(1000),
        }
    )
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type0"),
            NameObject("/BaseFont"): NameObject("/STSong-Light"),
            NameObject("/Encoding"): NameObject("/UniGB-UCS2-H"),
            NameObject("/DescendantFonts"): ArrayObject([writer._add_object(cid)]),
        }
    )
    return writer._add_object(font)


def make_demo_image(width: int = 480, height: int = 220) -> bytes:
    """生成演示用示意图（JPEG 字节），用于展示引用页图片/缩略图能力。"""
    img = Image.new("RGB", (width, height), (238, 244, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, width - 20, height - 20], outline=(59, 130, 246), width=3)
    draw.rectangle([40, 70, 180, 170], fill=(219, 234, 254), outline=(37, 99, 235), width=2)
    draw.rectangle([200, 55, 330, 185], fill=(224, 242, 254), outline=(14, 116, 144), width=2)
    draw.rectangle([350, 90, 450, 150], fill=(220, 252, 231), outline=(22, 163, 74), width=2)
    draw.text((78, 112), "A SITE", fill=(30, 64, 175))
    draw.text((235, 112), "MID", fill=(21, 94, 117))
    draw.text((376, 112), "B SITE", fill=(21, 128, 61))
    draw.text((40, 34), "NOVA tactical schematic (synthetic demo)", fill=(30, 41, 59))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def build_pdf(
    pages: list[list[str]],
    title: str,
    author: str = "docqa demo",
    page_images: dict[int, bytes] | None = None,
) -> bytes:
    """把每页若干行文本渲染成可提取中文文本的 PDF；可选在指定页（0 基）嵌入示意图。"""
    writer = PdfWriter()
    font_ref = _font_objects(writer)
    images = page_images or {}
    for page_idx, lines in enumerate(pages):
        page = writer.add_blank_page(width=595, height=842)
        resources = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
        ops: list[str] = []
        y = 790
        for idx, line in enumerate(lines):
            size = 18 if idx == 0 else 12
            hex_text = line.encode("utf-16-be").hex().upper()
            ops.append(f"BT /F1 {size} Tf 50 {y} Td <{hex_text}> Tj ET")
            y -= 30 if idx == 0 else 22
        image_bytes = images.get(page_idx)
        if image_bytes:
            img = StreamObject()
            img._data = image_bytes
            img[NameObject("/Type")] = NameObject("/XObject")
            img[NameObject("/Subtype")] = NameObject("/Image")
            img[NameObject("/Width")] = NumberObject(480)
            img[NameObject("/Height")] = NumberObject(220)
            img[NameObject("/ColorSpace")] = NameObject("/DeviceRGB")
            img[NameObject("/BitsPerComponent")] = NumberObject(8)
            img[NameObject("/Filter")] = NameObject("/DCTDecode")
            resources[NameObject("/XObject")] = DictionaryObject(
                {NameObject("/Im0"): writer._add_object(img)}
            )
            # 图片放在页面下方（文本行只占上方区域），避免遮挡文本
            ops.append("q 495 0 0 220 50 180 cm /Im0 Do Q")
        page[NameObject("/Resources")] = resources
        stream = DecodedStreamObject()
        stream.set_data("\n".join(ops).encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
    writer.add_metadata({"/Title": title, "/Author": author, "/Subject": "synthetic demo document"})
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


NOVA_PAGES = [
    [
        "NOVA 战术手册 · 星港行动",
        "虚构演示文档（非真实赛事/战队资料）",
        "版本 2026.12 · 示例知识库",
        "内容包含：目录、CT 防守条目与 T 进攻条目",
        "用于演示 docqa 的上传、检索、引用与条目级多页上下文。",
    ],
    [
        "战术目录",
        "防守条目：北极星 双边架枪 / 潮汐 A点回防",
        "进攻条目：彗星 B点快攻 / 极光 中路夹击",
        "按分类与区域排列，正文见后续页面。",
    ],
    [
        "CT-001 手枪局 | 北极星 双边架枪",
        "分类：手枪局",
        "区域：A区",
        "要点：两名防守队员分别卡住 A 大与中路入口，利用烟雾拖延时间，等待队友回防。",
        "原始笔记：星港行动虚构条目，用于演示引用与关键词检索。",
    ],
    [
        "CT-002 长枪局 | 潮汐 A点回防",
        "分类：长枪局",
        "区域：A区",
        "要点：A 点失守后从 CT 出生点集合，先清近点再反清高台，保留一颗闪光弹用于残局。",
        "原始笔记：星港行动虚构条目。",
    ],
    [
        "T-001 手枪局 | 彗星 B点快攻",
        "分类：手枪局",
        "区域：B区",
        "要点：开局五人集中 B 通道，先用两颗烟雾封住回防路线，再快速下包。",
        "原始笔记：星港行动虚构条目。",
    ],
    [
        "T-002 长枪局 | 极光 中路夹击",
        "分类：长枪局",
        "区域：中路",
        "要点：B 点两人佯攻吸引回防，A 点三人沿中路同步推进，形成交叉火力。",
        "原始笔记：星港行动虚构条目。",
    ],
]

ORBIT_PAGES = [
    [
        "ORBIT 战术手册 · 轨道站行动",
        "虚构演示文档（非真实赛事/战队资料）",
        "与 NOVA 手册同编号但不同地图，用于演示跨文档检索防串位。",
    ],
    [
        "CT-001 手枪局 | 轨道站 铁壁双卡",
        "分类：手枪局",
        "区域：B区",
        "要点：B 区双人叠卡入口，听到脚步后一人后撤一人报点，不主动前压。",
    ],
    [
        "CT-002 长枪局 | 轨道站 静音回防",
        "分类：长枪局",
        "区域：A区",
        "要点：回防前先集合静步，利用道具封锁连接通道，再同步进点。",
    ],
    [
        "T-001 手枪局 | 轨道站 穿梭快攻",
        "分类：手枪局",
        "区域：中路",
        "要点：三人中路变速推进，两人在侧道待命，发现回防后立刻转点。",
    ],
]

HANDBOOK_PAGES = [
    [
        "星港平台使用与安全规范（虚构演示）",
        "适用对象：演示账号与外部访客",
        "版本：2026.12",
    ],
    [
        "一、账号与登录",
        "1. 演示账号仅用于功能体验，请勿填写真实个人信息。",
        "2. 管理员不会通过邮件索要密码或验证码。",
        "3. 连续输错密码会触发账号锁定与 IP 限流。",
        "4. 如需开启两步验证，请在账号设置中扫码绑定。",
    ],
    [
        "二、数据与隐私",
        "1. 演示环境每天自动清理上传文件与会话记录。",
        "2. 上传文件仅用于本次问答检索，不会用于模型训练。",
        "3. 请勿上传包含商业秘密、个人隐私或违禁内容的文件。",
        "4. 文档默认仅上传者可见，可通过只读共享授权给其他用户。",
    ],
    [
        "三、常见问题",
        "问：如何提升引用准确率？",
        "答：提问时带上条目编号或文档名称，并开启混合检索与引用校验。",
        "问：为什么回答提示无法找到资料？",
        "答：请确认已上传对应文档，或换用更具体的关键词重新提问。",
        "问：如何导出对话？",
        "答：在会话栏使用导出 Markdown / JSON / PDF 或创建只读分享链接。",
    ],
]


def generate_all(out_dir: Path | str) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    docs = [
        ("nova-tactical-demo.pdf", NOVA_PAGES, "NOVA 战术手册（虚构演示）", {2: make_demo_image()}),
        ("orbit-tactical-demo.pdf", ORBIT_PAGES, "ORBIT 战术手册（虚构演示）", None),
        ("platform-handbook-demo.pdf", HANDBOOK_PAGES, "星港平台使用与安全规范（虚构演示）", None),
    ]
    written: list[Path] = []
    for filename, pages, title, page_images in docs:
        path = out / filename
        path.write_bytes(build_pdf(pages, title, page_images=page_images))
        written.append(path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="生成无版权风险的 Demo 示例 PDF")
    parser.add_argument("--out", default="deploy/demo/docs")
    args = parser.parse_args()
    for path in generate_all(args.out):
        print(path)


if __name__ == "__main__":
    main()
