"""定义文档、原文切块、Wiki 页面、编译结果和问答等数据结构，以及接口请求和响应的校验规则。"""

from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_serializer


# ID 和名称去除首尾空白后须非空。正文保留原有空白和排版。
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Markdown = Annotated[str, StringConstraints(min_length=1)]


class Scope(BaseModel):
    """内部访问范围，由入口的授权步骤建立。"""

    model_config = ConfigDict(frozen=True)
    user_id: NonEmpty
    kb_id: NonEmpty


# 原文引用。用知识库、文档和 Chunk 三个 ID 定位证据。
class SourceRef(BaseModel):
    model_config = ConfigDict(frozen=True)
    kb_id: NonEmpty
    doc_id: NonEmpty
    chunk_id: NonEmpty

    @field_validator("chunk_id", mode="before")
    @classmethod
    def normalize_chunk_id(cls, value: object) -> object:
        """兼容模型将纯数字 Chunk ID 输出为整数，随后仍按完整来源标识校验。"""
        return str(value) if type(value) is int else value


class ChartPoint(BaseModel):
    """图例系列在一个时期的读数。无法确认的读数保留为空。"""

    indicator: Annotated[NonEmpty, StringConstraints(max_length=100)]
    period: Annotated[NonEmpty, StringConstraints(max_length=32)]
    value: float | None = Field(strict=True, allow_inf_nan=False)
    unit: Annotated[NonEmpty, StringConstraints(max_length=30)]
    axis: Literal["left", "right", "none"]


class ChartEvidence(BaseModel):
    page_number: int = Field(ge=1)
    figure_number: int | None = Field(ge=1)
    title: NonEmpty
    points: list[ChartPoint] = Field(default_factory=list, max_length=120)
    table_rows: list[list[str]] = Field(default_factory=list, max_length=120)
    has_preview: bool = True


# 在来源 ID 的基础上保存原文片段、文档内顺序和章节路径。
class Chunk(SourceRef):
    content: Markdown
    order: int = 0
    chunk_type: str = "text"
    heading_path: list[str] = Field(default_factory=list)
    chart: ChartEvidence | None = None
    resource_url: str | None = None
    score: float | None = None

    # 用知识库、文档和片段 ID 构造来源标识。
    # 这个标识可用于回查和去重引用。
    @property
    def source_ref(self) -> SourceRef:
        return SourceRef(kb_id=self.kb_id, doc_id=self.doc_id, chunk_id=self.chunk_id)


class TaskProgress(BaseModel):
    """阶段进度；有可计数工作项时同时提供实际完成数量。"""

    stage: str
    label: str
    percent: int | None = Field(None, ge=0, le=100)
    completed: int | None = Field(None, ge=0)
    total: int | None = Field(None, ge=0)


_PARSE_STAGE_DEFAULTS: dict[str, tuple[str, str, int | None]] = {
    "PENDING": ("pending", "正在排队解析", 0),
    "PARSING": ("parsing", "正在解析文档", 20),
    "CLEANING": ("cleaning", "正在清洗正文", 35),
    "CHUNKING": ("chunking", "正在切块", 50),
    "CHUNK_STORING": ("chunk_storing", "正在入库切块", 65),
    "SUMMARIZING": ("summarizing", "正在生成摘要", 80),
    "SUMMARY_STORING": ("summary_storing", "正在保存摘要", 90),
    "PAUSED": ("paused", "处理已暂停", None),
}


# 上游文档在服务内部的统一表示，包含所属范围、处理状态和可选的切块。
class Document(Scope):
    original_available: bool = False
    doc_id: NonEmpty
    doc_name: NonEmpty
    doc_url: str | None = None
    doc_visibility_type: str = "PRIVATE"
    content_time: str | None = None
    expire_time: str | None = None
    chunk_count: int | None = Field(None, ge=0)
    source_type: str = "owned"
    doc_summary: str = ""
    doc_tags: list[dict | str] = Field(default_factory=list)
    uploaded_at: datetime | None = None
    status: str
    chunks: list[Chunk] = Field(default_factory=list)
    archived_chunks: list[Chunk] = Field(default_factory=list)
    parse_revision: int = Field(0, ge=0)
    processing_error: str | None = None
    parse_progress: TaskProgress | None = None
    profile_status: Literal["pending", "completed", "failed"] | None = None
    file_size_bytes: int | None = Field(None, ge=0)
    page_count: int | None = Field(None, ge=1)
    page_count_source: str | None = None

    @property
    def citation_chunks(self) -> list[Chunk]:
        return [*self.chunks, *self.archived_chunks]

    # 根据当前文档状态和已记录的解析进度，返回界面可展示的任务进度。
    @property
    def effective_parse_progress(self) -> TaskProgress:
        if self.status == "COMPLETED":
            return TaskProgress(stage="completed", label="解析完成", percent=100)
        if self.status == "FAILED":
            return TaskProgress(stage="failed", label="解析失败",
                                percent=self.parse_progress.percent if self.parse_progress else 0)
        if self.parse_progress is not None:
            return self.parse_progress
        if self.status in _PARSE_STAGE_DEFAULTS:
            stage, label, percent = _PARSE_STAGE_DEFAULTS[self.status]
            return TaskProgress(stage=stage, label=label, percent=percent)
        return TaskProgress(stage="pending", label="正在解析")


# 上传和查询处理进度接口的响应，包含切块数量和失败原因。
class DocumentProgress(BaseModel):
    doc_id: NonEmpty
    doc_name: NonEmpty
    status: str
    chunk_count: int
    processing_error: str | None = None
    parse_progress: TaskProgress | None = None
    file_size_bytes: int | None = Field(None, ge=0)
    page_count: int | None = Field(None, ge=1)
    page_count_source: str | None = None


class WorkspaceDocumentProgress(BaseModel):
    parse_status: str
    parse_progress: TaskProgress
    compile_status: str
    compile_progress: TaskProgress
    processing_error: str | None = None
    doc_summary: str = ""


class RawSearchHit(BaseModel):
    """P01 本地 Mock 返回的原文片段及余弦相似度。"""

    chunk: Chunk
    score: float = Field(ge=-1, le=1, allow_inf_nan=False)


# 时间精度由日期字符串保留，排序键不用于展示。
class TimelineEvent(BaseModel):
    date: NonEmpty
    title: NonEmpty
    kind: NonEmpty
    status: Literal["occurred", "planned", "forecast"]
    important: bool = False

    @field_validator("date")
    @classmethod
    def valid_date(cls, value: str) -> str:
        import re
        if not re.fullmatch(r"[0-9]{4}(?:-Q[1-4]|-[0-9]{2}(?:-[0-9]{2})?)?", value):
            raise ValueError("事件日期格式错误")
        parts = value.split("-Q")[0].split("-")
        datetime(*map(int, parts + ["1"] * (3 - len(parts))))
        return value

    @property
    def sort_key(self) -> tuple[int, int, int]:
        if "-Q" in self.date:
            year, quarter = self.date.split("-Q")
            return int(year), int(quarter) * 3 - 2, 0
        year, month, day = (self.date + "-0-0").split("-")[:3]
        return int(year), int(month), int(day)


class Fact(BaseModel):
    statement: NonEmpty
    sources: list[SourceRef] = Field(min_length=1)
    event: TimelineEvent | None = None

    @model_serializer(mode="wrap")
    def serialize_fact(self, handler):
        data = handler(self)
        if self.event is None:
            data.pop("event", None)
        return data

    @field_validator("event", mode="wrap")
    @classmethod
    def optional_event(cls, value, handler):
        try:
            return handler(value)
        except ValueError:
            # 可选的时间标注错误不应导致整份原文编译失败。
            return None


# 模型从原文抽取的主题及证据，交给编译器决定是否建页或更新。
class KnowledgeObject(BaseModel):
    name: NonEmpty
    page_type: NonEmpty = "concept"
    subtype: str | None = None
    aliases: list[str] = Field(default_factory=list)
    summary: str = ""
    facts: list[Fact] = Field(default_factory=list)
    sources: list[SourceRef] = Field(min_length=1)
    important: bool = False
    # 普通行为、属性等补充知识可标记为非独立对象，并给出有原文支持的归属主体。
    independent: bool = True
    owner_name: NonEmpty | None = None
    section_hints: list[NonEmpty] = Field(default_factory=list)


# 两个 Wiki 页面之间的有向关系，记录关系类型、理由、来源和权重。
class Relation(BaseModel):
    from_page_id: NonEmpty
    to_page_id: NonEmpty
    relation_type: NonEmpty
    reason: NonEmpty
    sources: list[SourceRef] = Field(default_factory=list)
    weight: int = 0  #关系权重


# Wiki 页面的存储与查询模型，包含正文、证据、关系和版本。
class WikiPage(Scope):
    page_id: NonEmpty
    title: NonEmpty
    normalized_name: str
    page_type: NonEmpty
    aliases: list[str] = Field(default_factory=list)
    summary: str = ""
    content: Markdown
    facts: list[Fact] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    embedding_model: str = ""
    content_hash: str = ""
    version: int = 1
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class GraphPage(Scope):
    """图谱计算需要的页面元数据，省去完整正文和向量。"""

    page_id: NonEmpty
    title: NonEmpty
    page_type: NonEmpty
    aliases: list[str] = Field(default_factory=list)
    summary: str = ""
    facts: list[Fact] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)


# 检索结果中允许出现的通道名。RRF 表示按各路排名融合后的结果。
Channel = Literal["title_dense", "summary_bm25", "content_bm25", "dense", "bm25", "rrf", "source_keyword"]


# 一条检索命中，记录条目标识、通道、从 1 开始的排名和分数。
class RetrievalResult(BaseModel):
    page_id: NonEmpty
    channel: Channel
    rank: int = Field(ge=1)
    score: float


# 待比较的 Wiki 页面，以及各通道召回该页的记录。
class CandidatePage(BaseModel):
    page: WikiPage
    hits: list[RetrievalResult] = Field(default_factory=list)


# 编译器的页面匹配结果。唯一精确命中走 exact_page，否则提供检索候选。
class PageMatch(BaseModel):
    update_only: bool = False
    exact_page: WikiPage | None = None
    candidates: list[CandidatePage] = Field(default_factory=list)


# 局部更新指令。index 是编译上下文中章节的编号，从 0 开始。
class SectionEdit(BaseModel):
    index: int = Field(ge=0)
    content: Markdown


class CompileBatchReview(BaseModel):
    """中间轮只整理证据。最终归属与正文由编译轮决定。"""

    model_config = ConfigDict(extra="forbid")
    summary: str
    facts: list[Fact] = Field(default_factory=list)


# 模型输出的新建、更新或跳过决定，后端会校验目标页面和证据。
class CompileDecision(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model_config = ConfigDict(extra="forbid")
    action: Literal["update", "create", "skip"]
    target_page_id: NonEmpty | None = None
    reason: NonEmpty
    title: NonEmpty | None = None
    same_identity: bool = False
    summary: str = ""
    content: Markdown | None = None
    section_edits: list[SectionEdit] = Field(default_factory=list)
    facts: list[Fact] = Field(default_factory=list)


# 后端执行编译后的结果。跳过时 page 为空，仍保留抽取对象和来源。
class CompileResult(BaseModel):
    action: Literal["update", "create", "skip"]
    reason: NonEmpty
    page: WikiPage | None = None
    knowledge: KnowledgeObject
    # 本轮归属召回可供关系生成复用，仅在导入进程内传递。
    related_page_ids: list[str] = Field(default_factory=list, exclude=True)


# 内部检索记录，关联用户、知识库、问题、命中结果和来源。
class RetrievalLog(Scope):
    query: str
    hits: list[RetrievalResult]
    sources: list[SourceRef] = Field(default_factory=list)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


# 导入状态记录。正文指纹用于识别文档是否发生变化。
DedupStatus = Literal["completed", "disabled", "exact_match", "timeout", "upstream_error"]


class IngestState(Scope):
    doc_id: NonEmpty
    content_hash: str
    parse_revision: int = Field(0, ge=0)
    status: Literal["pending", "failed", "completed"]
    dedup_status: DedupStatus | None = None
    page_ids: list[str] = Field(default_factory=list)
    skipped: list[CompileResult] = Field(default_factory=list)
    merge_review_report_id: UUID | None = None


# 同步检查发现的待处理文档，区分未编译、正文修改和待重试。
class DocumentChange(BaseModel):
    doc_id: NonEmpty
    doc_name: NonEmpty
    reason: Literal["uncompiled", "content_changed", "retry"]
    previous_status: Literal["pending", "failed", "completed"] | None = None


# 后端为 LLM 判断为重复的页面生成合并方案。
# 保存两页在巡检时的版本，供人工执行时检查。
class PageMergeProposal(BaseModel):
    proposal_id: UUID
    page_versions: dict[str, int]


# 一条巡检发现，可附处理建议、相关页面或人工确认用的合并方案。
class LintIssue(BaseModel):
    code: NonEmpty
    message: NonEmpty
    page_id: str | None = None
    severity: Literal["warning", "error"] = "warning"
    suggestion: NonEmpty | None = None
    related_page_id: NonEmpty | None = None
    suggested_primary_page_id: NonEmpty | None = None
    merge_proposal: PageMergeProposal | None = None


# 一轮巡检的结果。报告 ID 可用于回看报告及确认其中的合并方案。
class LintReport(BaseModel):
    issues: list[LintIssue] = Field(default_factory=list)
    report_id: UUID | None = None


# HTTP 请求公共字段。接口接收 userId 和 kbId，Python 中用 user_id 和 kb_id。
class ScopedRequest(BaseModel):
    user_id: NonEmpty = Field(alias="userId")
    kb_id: NonEmpty = Field(alias="kbId")


# POST /wiki/ingest 的入参，请求体，在公共范围字段上增加待编译文档 ID。
class IngestRequest(ScopedRequest):
    doc_id: NonEmpty = Field(alias="docId")
    force: bool = False


# 编译接口的响应，记录处理状态、结果页面 ID 和可选的浏览链接。
class IngestResponse(BaseModel):
    status: str
    page_ids: list[str] = Field(default_factory=list)
    browse_url: str | None = None
    merge_review_report_id: UUID | None = None


# POST /wiki/query 的入参，请求体，在公共范围字段上增加用户问题。
class QueryRequest(ScopedRequest):
    query: NonEmpty


class ChatRequest(QueryRequest):
    job_id: UUID = Field(alias="jobId")


# POST /wiki/query 的出参。pages 为 Wiki 查找结果或问答上下文候选，sources 为经回查的原文引用。
class QuerySource(SourceRef):
    """经 A01 回查的引用，附带原文文档名称。"""

    doc_name: NonEmpty


class QueryDocument(BaseModel):
    doc_id: str
    doc_name: str
    summary: str
    browse_url: str
    download_url: str | None
    view_url: str | None = None


class QueryResponse(BaseModel):
    documents: list[QueryDocument] = Field(default_factory=list)
    mode: Literal["documents", "lookup", "wiki", "answer"] = "answer"
    answer: str
    pages: list[WikiPage]
    sources: list[QuerySource]
    # 服务端渲染的答复用于浏览器显示，answer 保留 Markdown 原文供其他客户端使用。
    answer_html: str | None = None


# POST /wiki/lint 的请求体，enableSemantic 控制是否启用语义巡检。
class LintRequest(ScopedRequest):
    enable_semantic: bool = Field(False, alias="enableSemantic")


class LintResponse(LintReport):
    """HTTP 巡检响应。"""


# 人工确认时提交原始报告和合并方案 ID。
# 可在方案涉及的两页中改选主页面。
class LintMergeRequest(ScopedRequest):
    report_id: UUID = Field(alias="reportId")
    proposal_id: UUID = Field(alias="proposalId")
    primary_page_id: NonEmpty | None = Field(None, alias="primaryPageId")


# 返回主页面和已归档页面的 ID。
# 状态区分首次执行和重复确认。
class LintMergeResponse(BaseModel):
    status: Literal["merged", "already_merged"]
    primary_page_id: str
    merged_page_id: str
