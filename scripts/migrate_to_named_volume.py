"""把本地 data/ 迁移到生产 compose 的命名卷（SQLite / uploads / images）。

默认仅打印计划（dry-run）；--apply 才会创建命名卷并通过临时容器复制文件
（复制后 chown 1000:1000 以匹配 docqa 容器 appuser）。不删除源文件。

用法（仓库根目录）：
    uv run python scripts/migrate_to_named_volume.py --dry-run
    uv run python scripts/migrate_to_named_volume.py --apply
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

DEFAULT_IMAGE = "docqa:0.4.1"
VOL_SQLITE = "docqa_prod_sqlite"
VOL_UPLOADS = "docqa_prod_uploads"
VOL_IMAGES = "docqa_prod_images"


@dataclass
class CopyPlan:
    volume: str
    source: str
    labels: list[str]
    copy: bool = True


def build_plan(
    data_dir: Path | str = "data",
    *,
    include_images: bool = True,
) -> list[CopyPlan]:
    data = Path(data_dir)
    plans: list[CopyPlan] = []
    sqlite_files = []
    for name in ("registry.sqlite", "metrics.sqlite", ".auth_secret"):
        if (data / name).is_file():
            sqlite_files.append(name)
    if sqlite_files:
        plans.append(CopyPlan(VOL_SQLITE, str(data), sqlite_files))
    uploads = data / "uploads"
    if uploads.is_dir():
        plans.append(CopyPlan(VOL_UPLOADS, str(uploads), ["uploads files"]))
    images = data / "images"
    if include_images and images.is_dir():
        plans.append(CopyPlan(VOL_IMAGES, str(images), ["images cache"]))
    return plans


def _run(cmd: list[str], runner: Callable[[list[str]], int]) -> None:
    code = runner(cmd)
    if code != 0:
        raise RuntimeError(f"命令失败 (exit={code}): {' '.join(cmd)}")


def migrate(
    plan: list[CopyPlan],
    *,
    image: str = DEFAULT_IMAGE,
    apply: bool = False,
    runner: Callable[[list[str]], int] | None = None,
    log: Callable[[str], None] = print,
) -> list[list[str]]:
    cmds = [["docker", "volume", "create", item.volume] for item in plan]
    if not apply:
        for item in plan:
            log(f"[dry-run] volume={item.volume} source={item.source} items={item.labels}")
        for cmd in cmds:
            log("[dry-run] " + " ".join(cmd))
        return cmds
    real_runner = runner or (lambda c: subprocess.run(c, check=False).returncode)
    for item in plan:
        _run(["docker", "volume", "create", item.volume], real_runner)
        if item.volume == VOL_SQLITE:
            tmp = Path(tempfile.mkdtemp(prefix="docqa-migrate-"))
            try:
                for name in item.labels:
                    src = Path(item.source) / name
                    if src.is_file():
                        shutil.copy2(src, tmp / name)
                cmd = [
                    "docker", "run", "--rm",
                    "--entrypoint", "sh",
                    "-u", "root",
                    "-v", f"{item.volume}:/dst",
                    "-v", f"{tmp}:/src:ro",
                    image,
                    "-c",
                    "mkdir -p /dst && cp -a /src/. /dst/ && chown -R 1000:1000 /dst",
                ]
                _run(cmd, real_runner)
                log(f"[apply] {item.volume} <- {item.source} ({', '.join(item.labels)})")
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
        else:
            cmd = [
                "docker", "run", "--rm",
                "--entrypoint", "sh",
                "-u", "root",
                "-v", f"{item.volume}:/dst",
                "-v", f"{Path(item.source).resolve()}:/src:ro",
                image,
                "-c",
                "mkdir -p /dst && cp -a /src/. /dst/ && chown -R 1000:1000 /dst",
            ]
            _run(cmd, real_runner)
            log(f"[apply] {item.volume} <- {item.source} ({', '.join(item.labels)})")
    return cmds


def main() -> None:
    parser = argparse.ArgumentParser(description="迁移 data/ 到生产 compose 命名卷")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--image", default=DEFAULT_IMAGE)
    parser.add_argument("--no-images", action="store_true", help="不迁移可重建的 data/images")
    parser.add_argument("--apply", action="store_true", help="实际创建卷并复制（默认 dry-run）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印计划（默认行为）")
    args = parser.parse_args()
    if args.apply and args.dry_run:
        parser.error("--apply 与 --dry-run 不能同时使用")
    plans = build_plan(args.data_dir, include_images=not args.no_images)
    print(json.dumps([p.__dict__ for p in plans], ensure_ascii=False, indent=2))
    migrate(plans, image=args.image, apply=args.apply)


if __name__ == "__main__":
    main()
