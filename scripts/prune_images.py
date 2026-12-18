import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import images  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="按 LRU/容量/年龄清理 data/images 图片缓存（可随时重建）")
    parser.add_argument("--max-mb", type=float, default=None, help="缓存容量上限（MB）；超出时优先淘汰最久未访问的页目录")
    parser.add_argument("--max-age-days", type=float, default=None, help="最大未访问天数；超过则淘汰")
    parser.add_argument("--dry-run", action="store_true", help="只统计将清理的内容，不实际删除")
    parser.add_argument("--cache-dir", default=None, help="覆盖缓存目录（默认 data/images）")
    args = parser.parse_args()
    if args.max_mb is None and args.max_age_days is None:
        parser.error("至少指定 --max-mb 或 --max-age-days 之一")
    if args.cache_dir:
        images.IMAGE_CACHE_DIR = Path(args.cache_dir)
    result = images.prune_image_cache(
        max_mb=args.max_mb,
        max_age_days=args.max_age_days,
        dry_run=args.dry_run,
    )
    result["cache_dir"] = str(images.IMAGE_CACHE_DIR)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
