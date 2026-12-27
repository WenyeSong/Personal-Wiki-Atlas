"""手动检查指定范围内待编译的原文，沿用每日同步报告。"""

import argparse
import asyncio
import logging

from app.models import Scope
from app.scheduler import sync_scope


# 从命令行读取用户和知识库 ID，执行文档变更检查并生成同步报告。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--kb-id", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    asyncio.run(sync_scope(Scope(user_id=args.user_id, kb_id=args.kb_id)))


if __name__ == "__main__":
    main()
