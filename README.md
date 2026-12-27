Your personal wiki knowledge base. Make a collection of your own files like a Wikipedia.

# Personal Wiki

把散落在 PDF、笔记和网页里的知识整理成一部个人百科。从一个词条出发，可以查看它来自哪些文档，沿着关系找到相关概念，或直接提问并回到原文核对答案。

## 1. 下载与快速体验

[下载 ZIP](https://github.com/WenyeSong/Personal-Wiki-Public/archive/refs/heads/main.zip) · [浏览代码](app/) · [查看界面](#screenshots)

**这是部分源码公开的展示版。** 下方截图来自完整版本。这个仓库可以独立体验文档解析、运行前端测试和阅读代码。提示词、候选排序、页面编译及评测内容未公开，相关路径保留空文件。完整 Wiki 服务和依赖这些模块的测试无法直接运行。

使用 Git 下载项目，在 macOS 或 Linux 上用 Python 3.11 创建环境。下载 ZIP 的用户可直接在解压后的目录中从第三行开始执行。

```bash
git clone https://github.com/WenyeSong/Personal-Wiki-Public.git
cd Personal-Wiki-Public
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

试着把这份 README 拆成带标题路径的段落。示例只读取本地文件，无需模型密钥或数据库。

```bash
python - <<'PY'
from pathlib import Path
from mock_service.document_parser import parse_sections

doc = Path("README.md")
for section in parse_sections(doc.name, doc.read_bytes()):
    print(" / ".join(section.heading_path) or "前言", section.text[:60])
PY
```

将 `README.md` 换成本地文档路径，即可查看自己的文件如何分段。使用 Node.js 的开发者还可以执行 `npm ci` 和 `node --test tests/*.mjs`，验证图谱布局和巡检页面交互。

<a id="screenshots"></a>

## 2. 界面与功能

### Wiki 浏览

搜索词条，按来源数和关联数浏览知识库。每张卡片都显示摘要、版本和来源数量，方便从一个主题继续阅读。

[![个人知识库首页，展示搜索框与按关联数排列的词条](docs/images/wiki.png)](docs/images/wiki.png)

### 知识库问答

从一个具体问题出发，例如「哪些研报提到了人工智能产业链？」。问答会同时检索 Wiki 词条和原文片段，回答中的引用可以带你回到对应证据。

[![知识库问答页，展示问题输入框和推荐问题](docs/images/chat.jpg)](docs/images/chat.jpg)

### 知识图谱

按主题查看知识对象的分布，选择节点探索相邻对象，点击连线查看关系和依据。也可以从某个产品或技术出发追踪产业链上下游。

[![知识图谱按主题聚集节点，左右两侧提供筛选和关系详情](docs/images/graph.jpg)](docs/images/graph.jpg)

### 文档管理与巡检

支持 PDF、DOCX、Markdown、HTML 和纯文本。完整版本可以从多份资料更新同一词条，检查重复页和孤立页，审核合并建议，并将页面导出为 Markdown。

## 3. 代码目录树

```text
Personal-Wiki-Public/
├── app/
│   ├── main.py            # Wiki 应用入口
│   ├── config.py          # 运行环境与模型配置
│   ├── wiki_config.py     # 编译、检索和巡检参数
│   ├── models.py          # 文档、知识对象和页面的数据结构
│   ├── scheduler.py       # 定时任务
│   ├── clients/           # 模型、文档与数据库连接
│   ├── documents/         # 上传与文档摘要
│   ├── ingest/            # 知识抽取与去重，ranking.py、compiler.py 留空
│   ├── retrieval/         # 关键词检索、向量检索与结果融合
│   ├── query/             # 问题分析、证据筛选、回答与引用
│   ├── graph/             # 图谱快照、聚类和产业链
│   ├── lint/              # 巡检、修复与增量同步
│   ├── storage/           # 索引、状态存储和 Markdown 导出
│   ├── page_browser/      # 词条浏览与页面渲染
│   ├── prompts/           # 提示词占位文件
│   ├── templates/         # HTML 模板
│   ├── static/            # 样式、图谱与页面交互
│   └── utils/             # 日志、性能统计和通用工具
├── docs/images/           # 界面截图
├── eval/                  # 评测目录与空脚本
├── mock_service/          # 本地文档管理、解析和原文检索
│   └── fixtures/          # 示例文档
├── scripts/               # 初始化数据库、补建索引等工具
├── tests/                 # Python 和前端测试
├── .env.example           # 本地配置模板
├── requirements.txt       # Python 依赖
├── requirements-mineru-macos.txt
└── package.json           # 图谱前端构建依赖
```
