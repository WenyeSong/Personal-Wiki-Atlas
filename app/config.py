"""从环境变量和 .env 文件读取服务地址、认证信息、模型参数、数据库连接和定时任务设置。"""

from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.models import Scope


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")  #加载env配置，LLM、知识库ID、userID等

    app_env: str = "local"
    app_port: int = 8000

    # 本地模拟上有接口
    mock_port: int = 8001
    # 兼容备用配置名和现有本地配置，二者同时填写时优先使用骨架名称。
    mock_mode: bool = Field(True, validation_alias=AliasChoices("use_mock", "mock_mode"))
    mock_ocr_backend: Literal["disabled", "macos_vision"] = "disabled"
    mock_enable_pdf_charts: bool = False
    mock_parse_backend: Literal["builtin", "mineru", "hybrid"] = "builtin"
    mineru_base_url: str = "http://127.0.0.1:8002"
    mineru_backend: Literal["hybrid-engine", "pipeline", "vlm-engine"] = "hybrid-engine"
    # medium 使用轻量布局路径，high 额外支持图片内容分析。
    mineru_effort: Literal["medium", "high"] = "medium"
    mineru_formula_enable: bool = True
    mineru_cache_revision: str = "3.3.1"
    mineru_parse_timeout_seconds: float = Field(900.0, gt=0, allow_inf_nan=False)
    parsing_base_url: str = "http://127.0.0.1:8002"
    aggregator_base_url: str = Field("http://localhost:8001", validation_alias=AliasChoices("agg_base_url", "aggregator_base_url"))
    aggregator_bearer_token: SecretStr = SecretStr("")
    file_upload_url: str = ""
    rag_base_url: str = "http://localhost:8001"
    rag_bearer_token: SecretStr = SecretStr("")
    pressure_base_url: str = "http://localhost:8001"
    pressure_api_key: SecretStr = SecretStr("")
    enable_pressure: bool = False

    # Milvus 连接地址由部署环境或 .env 提供。
    milvus_uri: str = ""
    milvus_token: SecretStr = SecretStr("")
    performance_milvus_containers: list[str] = Field(default_factory=lambda: [
        "milvus-standalone", "milvus-minio", "milvus-etcd",
    ])
    source_collection: str = "kb_chunks"
    wiki_collection: str = "wiki_pages"
    llm_base_url: str = ""
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = ""
    # 抽取阶段可单独指定更快模型；留空则沿用 llm_model。
    extract_llm_model: str = ""
    llm_read_timeout_seconds: float = Field(120.0, gt=0, allow_inf_nan=False)
    llm_length_retry_max_tokens: PositiveInt = 32000
    # 启用视觉模型时填写该部署每张图可能消耗的最大 token 数。
    vision_image_max_tokens: PositiveInt | None = None
    vision_base_url: str = ""
    vision_api_key: SecretStr = SecretStr("")
    vision_model: str = ""
    embedding_backend: Literal["mock", "local", "api"] = "mock"
    embedding_base_url: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    embedding_model: str = ""
    embedding_dim: PositiveInt = 4096
    embedding_batch_size: PositiveInt = 20
    enable_scheduler: bool = False
    scheduler_scopes: list[Scope] = Field(default_factory=list)
    scheduler_timezone: str = "Asia/Shanghai"
    scheduler_hour: int = Field(8, ge=0, le=23, validation_alias=AliasChoices("daily_report_hour", "scheduler_hour"))
    scheduler_minute: int = Field(0, ge=0, le=59)
    scheduler_auto_ingest: bool = False
    timeout_seconds: float = Field(15.0, gt=0, allow_inf_nan=False)

    # 用后端、模型名和维度组成向量标识。
    # 存储和检索用它区分不同配置生成的向量。
    @property
    def embedding_identity(self) -> str:
        return f"{self.embedding_backend}:{self.embedding_model}:{self.embedding_dim}"


# 从环境变量和配置文件加载服务设置。
# 缓存实例供进程内的调用复用。
# 修改 .env 后重启服务，避免复用进程中缓存的旧配置。
# 读取环境配置并校验各项参数，返回服务共用的设置对象。
@lru_cache
def get_settings() -> Settings:
    return Settings()
