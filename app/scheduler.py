"""按设定时间检查知识库的文档变更，根据配置触发重新编译和 Wiki 质量巡检。

当前仅调度本地 Mock 环境中明确配置的用户和知识库。
"""

from zoneinfo import ZoneInfo

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from app.config import get_settings
from app.ingest.pipeline import ingest
from app.lint.pipeline import full_lint
from app.lint.sync import sync_documents
from app.models import Scope
from app.storage.state_store import save_sync_report
from app.utils.logger import log_event, timed_event
from app.wiki_config import get_wiki_config


# 检查指定知识库的文档变化并保存报告，按 auto_ingest 决定是否触发编译，无返回值。
async def sync_scope(scope: Scope, *, auto_ingest: bool = False) -> None:
    """扫描文档变更，按配置执行重编译，并保存检查报告。"""
    with timed_event("sync.documents", **scope.model_dump(), auto_ingest=auto_ingest) as event:
        changes = await sync_documents(scope)
        event["changes"] = [change.model_dump() for change in changes]
    processed = []
    failed = []
    if auto_ingest:
        for change in changes:
            doc_id = change.doc_id
            try:
                result = await ingest(scope.user_id, scope.kb_id, doc_id)
            except Exception as exc:
                failed.append(doc_id)
                log_event("sync.ingest_failed", **scope.model_dump(), doc_id=doc_id, error_type=type(exc).__name__)
                continue
            if result.status in {"completed", "unchanged"}:
                processed.append(doc_id)

    report = await save_sync_report(scope, changes, processed, failed, auto_ingest=auto_ingest)
    log_event("sync.report", **scope.model_dump(), report_path=str(report),
              processed_doc_ids=processed, failed_doc_ids=failed)
    if failed:
        raise RuntimeError(f"有 {len(failed)} 份文档重编译失败，详情已记录在同步报告")


#
async def run_daily_maintenance(scope: Scope, *, auto_ingest: bool) -> None:
    """检查上游变更，按配置编译，然后检查该范围的已发布页面。"""
    config = get_wiki_config()
    failures = []
    try:
        await sync_scope(scope, auto_ingest=auto_ingest)
    except Exception as exc:
        failures.append(f"原文同步（{type(exc).__name__}）")

    if config.daily_structural_lint or config.daily_semantic_lint:
        try:
            await full_lint(scope.user_id, scope.kb_id, enable_semantic=config.daily_semantic_lint)
        except Exception as exc:
            failures.append(f"Wiki 巡检（{type(exc).__name__}）")

    if failures:
        raise RuntimeError("每日维护有步骤失败：" + "、".join(failures))


# 为每个配置的用户和知识库，注册每日巡检
# 根据服务配置注册定时任务，返回供应用启动和关闭的调度器。
def create_scheduler() -> AsyncIOScheduler:
    """每个去重后的授权范围注册一个每日任务，跳过重叠的同范围任务。"""
    settings = get_settings()
    if settings.app_env != "local" or not settings.mock_mode:
        raise ValueError("每日调度目前仅支持本地 Mock，其他环境需配置服务身份和授权清单")
    if not settings.scheduler_scopes:
        raise ValueError("启用每日调度需要在 SCHEDULER_SCOPES 配置至少一个用户和知识库")
    #注册时区、时间
    timezone = ZoneInfo(settings.scheduler_timezone)
    scheduler = AsyncIOScheduler(timezone=timezone)
    for index, scope in enumerate(dict.fromkeys(settings.scheduler_scopes), 1):
        scheduler.add_job(
            run_daily_maintenance,
            trigger=CronTrigger(hour=settings.scheduler_hour, minute=settings.scheduler_minute, timezone=timezone),
            id=f"wiki-daily-{index}",
            kwargs={"scope": scope, "auto_ingest": settings.scheduler_auto_ingest},
            max_instances=1,
            coalesce=True,
            misfire_grace_time=3600,
        )
    return scheduler
