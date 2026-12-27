Your personal wiki knowledge base. Make a collection of your own files like a Wikipedia.

# Personal Wiki Atlas

把散落在 PDF、笔记和网页里的知识整理成一部个人百科。从一个词条出发，可以查看它来自哪些文档，沿着关系找到相关概念，或直接提问并回到原文核对答案。

## 1. 下载与快速体验

[下载 ZIP](https://github.com/WenyeSong/Personal-Wiki-Atlas/archive/refs/heads/main.zip) · [浏览代码](app/) · [查看界面](#screenshots)

**运行范围**　这个仓库可以独立体验文档解析、运行前端测试和阅读代码。提示词、候选排序、页面编译及评测内容未公开，相关路径保留空文件。完整 Wiki 服务和依赖这些模块的测试无法直接运行。

使用 Git 下载项目，在 macOS 或 Linux 上用 Python 3.11 创建环境。下载 ZIP 的用户可直接在解压后的目录中从第三行开始执行。

```bash
git clone https://github.com/WenyeSong/Personal-Wiki-Atlas.git
cd Personal-Wiki-Atlas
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

## 2. 功能介绍

Personal Wiki 把散落在研报、读书笔记和网页里的资料整理成一部可以持续更新的个人百科。多份文档提到同一家公司时，你可以在一个词条里读到它的业务、产品和发展历程，沿着图谱了解上下游，也能随时回到原文核实细节。

### 文档解析

在文档工作台上传 PDF、Word（DOCX）、Markdown、HTML 或纯文本文件。系统按文档结构拆分正文，保留章节标题和片段顺序。你可以检查表格和正文的解析结果，发现内容缺失时单独重新解析那份文件。

### Wiki 编译

系统从文档中提取人物、公司、产品和概念，核对名称与别名，再决定新建词条还是补充已有页面。例如，第二份研报介绍了某家公司的新产品，编译后你可以在公司词条中查看新增信息，并通过引用找到对应的研报段落。

### Wiki 浏览

在首页搜索词条，或按关联数量浏览知识库。卡片上可以直接看到摘要、版本、来源数和关联数。打开词条后，沿目录跳到感兴趣的章节，点击文中链接阅读相关概念，也可以将整页导出为 Markdown，继续整理自己的笔记。

[![个人知识库首页，展示搜索框与按关联数排列的词条](docs/images/wiki.png)](docs/images/wiki.png)

### 知识库问答

既可以问「哪些研报提到了硅光芯片？」，也可以追问更具体的问题，例如「硅光芯片有哪些封装方案，各自的限制是什么？」。系统结合 Wiki 词条和原文片段组织回答，保留引用和历史记录，方便逐条核对依据。

[![知识库问答页，展示问题输入框和推荐问题](docs/images/chat.jpg)](docs/images/chat.jpg)

### 知识图谱

图谱把相关词条按主题聚集，帮助你从全库概览逐步聚焦到某个对象。选择一个节点，可以查看它与周围词条的联系，点击连线还能了解关系依据。研究产业链时，可以从一款产品出发，沿图谱追踪上游组件和下游应用。

[![知识图谱按主题聚集节点，左右两侧提供筛选和关系详情](docs/images/graph.jpg)](docs/images/graph.jpg)

### 知识巡检

随着资料增多，同一概念可能出现多个名称，也可能有词条一直没有关联到其他页面。巡检会列出疑似重复页和孤立页，并提供可供审核的合并建议。你可以对照历史报告查看变化，确认哪些页面需要合并，哪些应当独立保留。

### 性能统计

当一份长研报编译得特别慢时，可以先查看文档解析、知识编译等环节的耗时，再结合模型调用量、CPU 和内存使用情况排查原因。调整解析方式或编译参数后，可以对照多次运行记录，观察处理时间和资源消耗的变化。

## 3. 代码目录树

```text
Personal-Wiki-Atlas/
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
