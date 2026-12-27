"""集中配置知识抽取粒度、建页条件、检索数量和编译时匹配已有页面的规则。"""

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, PositiveFloat, PositiveInt, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class WikiConfig(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    extraction_granularity: Literal["focused", "standard", "exhaustive"] = "standard"
    # 单批抽取的模型输出上限，单位为 token。
    extract_input_max_bytes: PositiveInt = 128000
    extract_concurrency: PositiveInt = 4
    extract_output_max_tokens: PositiveInt = 32000
    # None 时省略供应商扩展参数，使用接入模型的默认思考模式。
    ingest_llm_enable_thinking: bool | None = None
    ingest_llm_reasoning_effort: Literal["low", "high", "max"] | None = None
    min_source_chunks: PositiveInt = 2
    allow_important_single_source: bool = True
    max_pages_per_ingest: PositiveInt = 25  # 匹配后可进入新建编译的候选上限
    # 单篇文档同时编译的知识对象数。模型限流时设为 1，恢复串行处理。
    compile_concurrency: PositiveInt = 1
    retrieval_mode: Literal["hybrid"] = Field("hybrid", validation_alias="WIKI_RETRIEVAL_MODE")
    enable_source_retrieval: bool = True
    source_search_backend: Literal["local", "local_hybrid", "rag"] = "local"
    lookup_title_min_score: float = Field(0.75, ge=0, le=1)
    keyword_top_k: PositiveInt = 20
    dense_top_k: PositiveInt = 20
    wiki_top_k: PositiveInt = 5
    source_top_k: PositiveInt = 10
    rrf_k: PositiveInt = 60
    context_max_tokens: PositiveInt = 8000
    # Query 可单独提高输入字节预算。未配置时沿用原来的共享预算。
    query_input_max_bytes: PositiveInt | None = None
    query_dynamic_budget: bool = True
    query_multihop: bool = True
    query_graph: bool = True
    query_graph_depth: int = Field(2, ge=1, le=2)
    query_followup_limit: int = Field(2, ge=0, le=2)
    query_followup_timeout: PositiveFloat = 4.0
    query_llm_model: str = ""
    query_llm_reasoning_effort: Literal["low", "high", "max"] | None = None
    context_overlap_chunks: int = Field(1, ge=0)
    title_match_top_k: int = Field(5, ge=1, le=5)
    content_match_top_k: int = Field(5, ge=1, le=5)
    # 编译按两路排名取常规候选，余下名额只补入标题余弦高分候选。
    match_candidate_top_k: int = Field(6, ge=1, le=10)
    max_match_candidates: int = Field(8, ge=1, le=10)
    match_title_min_score: float = Field(0.60, ge=-1, le=1)
    match_extra_title_min_score: float = Field(0.80, ge=0, le=1)
    enable_exact_name_match: bool = True
    enable_title_dense_match: bool = True
    enable_content_bm25_match: bool = True
    # Ingest 匹配路3：用摘要 BM25 替代正文 BM25，命中更聚焦于页面主题。
    enable_summary_bm25_match: bool = True
    summary_match_top_k: int = Field(5, ge=1, le=10)
    # 候选融合后，用知识对象名称与 Wiki 标题的余弦相似度过滤，0 表示关闭。
    match_dense_similarity_threshold: float = Field(0.55, ge=0, le=1)
    # 关系生成可保留归属阈值以下的摘要命中，限制每个对象及整篇文档的候选数量。
    relation_candidate_top_k: PositiveInt = 3
    relation_max_candidates: PositiveInt = 24
    relation_input_max_bytes: PositiveInt = 48000
    # 关系回查历史文档和原文证据的上限，避免每个候选都读一份完整文档。
    relation_history_max_docs: PositiveInt = 6
    relation_history_max_chunks: PositiveInt = 24
    # 单轮编译输入使用 UTF-8 字节。旧配置名继续按字节读取。
    compile_input_max_bytes: PositiveInt = Field(
        96000, validation_alias=AliasChoices("compile_input_max_bytes", "compile_input_max_tokens"),
    )
    compile_output_max_tokens: PositiveInt = 8000
    compile_batch_max_bytes: PositiveInt = 32000
    compile_batch_summary_max_bytes: int = Field(2000, ge=2)
    compile_batch_output_max_tokens: PositiveInt = 4000
    enable_semantic_dedup: bool = False
    
    #语义去重
    semantic_dedup_top_k: PositiveInt = 5
    # 每篇文档的 P01 并发上限，以及含向量生成和候选验证的查重时限。
    semantic_dedup_concurrency: PositiveInt = 4
    semantic_dedup_timeout_seconds: PositiveFloat = 45
    semantic_dedup_similarity_threshold: float = Field(0.85, gt=0, le=1)
    semantic_dedup_min_coverage: float = Field(0.8, gt=0, le=1)
    enable_sparse_retrieval: bool = False
    lint_after_ingest: bool = True
    daily_structural_lint: bool = True
    daily_semantic_lint: bool = False

    @field_validator("source_search_backend", mode="before")
    @classmethod
    def normalize_source_search_backend(cls, value: str) -> str:
        # 兼容旧部署的 aggregator 配置，统一改用本地召回。
        return "local" if value == "aggregator" else value


# 加载 Wiki 的抽取、编译、检索和巡检配置。
# 缓存配置实例供后续调用复用。
# 从当前配置构建并返回 Wiki 编译与检索所用的参数对象。
@lru_cache
def get_wiki_config() -> WikiConfig:
    return WikiConfig()
