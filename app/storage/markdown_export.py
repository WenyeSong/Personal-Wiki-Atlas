"""预留 Wiki Markdown 页面、目录与全量导出接口。"""

from pathlib import Path

from app.models import Scope, WikiPage


# 接收单个页面和目标路径，当前抛出 NotImplementedError，不写入磁盘。
# 预留将单个 Wiki 页面导出为 Markdown 的入口。
# 接入前需确定文件命名、版本和目录布局。
def export_page(page: WikiPage, destination: Path) -> Path:
    raise NotImplementedError("TODO：定义安全的文件名称、版本和输出布局")


# 接收页面列表和目标路径，当前抛出 NotImplementedError，不生成索引。
# 预留将页面列表导出为 Markdown 索引的入口。
# 标题、相对链接和关系导航的格式仍待确定。
def export_index(pages: list[WikiPage], destination: Path) -> Path:
    raise NotImplementedError("TODO：导出标题、相对链接及关系导航")


# 接收知识库范围和目标目录，当前抛出 NotImplementedError，不会生成文件。
# 预留导出当前访问范围内全部 Wiki 页面的入口。
# 具体页面加载和文件生成流程仍待实现。
async def export_wiki(scope: Scope, destination: Path) -> list[Path]:
    raise NotImplementedError("TODO：从当前范围加载页面并组织导出")
