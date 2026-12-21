"""生产定时备份入口：在 docqa 生产容器内执行 backup.py 并轮转旧备份。

可用 cron（deploy/cron.example）或 Windows 任务计划（scripts/install_windows_backup_task.ps1）调度。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def build_backup_command(
    *,
    compose_file: str = "deploy/docker-compose.prod.yml",
    env_file: str = ".env",
    service: str = "docqa",
    stamp: str | None = None,
    keep: int = 7,
    data_dir: str = "/app/data",
    sqlite_dir: str = "/app/data/sqlite",
    qdrant_url: str = "http://qdrant:6333",
) -> list[str]:
    date_stamp = stamp or datetime.now(timezone.utc).strftime("%Y%m%d")
    return [
        "docker", "compose", "-f", compose_file, "--env-file", env_file,
        "exec", "-T", service,
        "uv", "run", "--no-sync", "python", "scripts/backup.py",
        "--data-dir", data_dir,
        "--sqlite-dir", sqlite_dir,
        "--qdrant-url", qdrant_url,
        "--out", f"{data_dir}/backups/{date_stamp}",
        "--keep", str(max(1, int(keep))),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description="执行生产容器备份并保留最近 N 份")
    parser.add_argument("--compose-file", default="deploy/docker-compose.prod.yml")
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--service", default="docqa")
    parser.add_argument("--keep", type=int, default=7)
    parser.add_argument("--data-dir", default="/app/data")
    parser.add_argument("--sqlite-dir", default="/app/data/sqlite")
    parser.add_argument("--qdrant-url", default="http://qdrant:6333")
    parser.add_argument("--stamp", default=None)
    parser.add_argument("--cwd", default=None, help="仓库根目录（默认脚本上级目录）")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    cmd = build_backup_command(
        compose_file=args.compose_file,
        env_file=args.env_file,
        service=args.service,
        stamp=args.stamp,
        keep=args.keep,
        data_dir=args.data_dir,
        sqlite_dir=args.sqlite_dir,
        qdrant_url=args.qdrant_url,
    )
    if args.dry_run:
        print(json.dumps({"command": cmd}, ensure_ascii=False, indent=2))
        return 0
    cwd = Path(args.cwd) if args.cwd else Path(__file__).resolve().parents[1]
    proc = subprocess.run(cmd, cwd=str(cwd), check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    sys.exit(main())
