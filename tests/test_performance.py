"""验证任务耗时的并发统计、资源记录和按知识库展示。"""

import asyncio
import json

import httpx
from bs4 import BeautifulSoup

from app import main
from app.config import Settings
from app.models import Document, Scope
from app.storage import state_store
from app.utils import performance, service_resources
from app.page_browser.browser import render_performance


def test_parse_display_only_uses_complete_effective_times():

    scope = Scope(user_id="user001", kb_id="kb001")
    legacy = {
        "operation": "parse", "status": "completed", "service": "mock_service",
        "started_at": "2026-12-22T04:02:10+08:00", "doc_id": "old", "doc_name": "old.pdf",
        "document_page_count": 10, "elapsed_seconds": 100,
        "cpu_seconds": 10, "cpu_percent": 10, "rss_peak_mib": 20,
        "tokens": {"prompt_tokens": None, "completion_tokens": None},
        "stages": {
            "document.fast_pdf": {"seconds": 30, "calls": 1},
            "document.mineru_queue": {"seconds": 50, "calls": 1},
        },
    }
    current = {
        **legacy, "doc_id": "new", "doc_name": "new.pdf", "parse_queue_measured": True,
        "stages": {**legacy["stages"], "document.pdfium_queue": {"seconds": 20, "calls": 1}},
    }

    def display(records):
        return BeautifulSoup(render_performance(scope, records).body, "html.parser")

    old_page = display([legacy])
    assert old_page.select_one(".metric-card strong").get_text() == "—"
    page = display([current, legacy])
    card = page.select_one(".metric-card")
    assert card.strong.get_text() == "30.00 s"
    assert "解析有效耗时中位数" in card.get_text()
    assert "最近一次 30.00 s" in card.get_text()
    question = {**current, "operation": "query", "stages": {"llm.chat": {"calls": 1, "seconds": 2}},
                "tokens": {"prompt_tokens": 10, "completion_tokens": 4},
                "token_samples": {"prompt_tokens": 1, "completion_tokens": 1}}
    lookup = {**current, "operation": "query", "stages": {}, "mode": "documents"}
    questions = display([question, lookup, {**question, "status": "failed"}, {**question, "token_samples": {}}])
    query_card = questions.select(".metric-card")[2]
    assert query_card.select("h2 + strong")[1].text == "7.00"
    assert "每问总 Token 中位数 7.00 2 次" in query_card.get_text(" ", strip=True)
    assert "1 次用量不完整" in query_card.text
    compiled = [{**current, "operation": "compile", "elapsed_seconds": n} for n in (40, 20)]
    report = BeautifulSoup(render_performance(scope, compiled, reused_parse_times=[5, None, 9]).body, "html.parser")
    parsed, built = report.select(".metric-card")[:2]
    assert parsed.strong.text == "7.00 s" and "原库" in parsed.text and "最近一次 5.00 s" in parsed.text
    assert built.strong.text == "30.00 s" and "最近一次 40.00 s · 2 次" in built.text
    local = BeautifulSoup(render_performance(scope, [current], reused_parse_times=[5]).body, "html.parser")
    assert local.select_one(".metric-card strong").text == "30.00 s"
    assert "1 条历史记录缺少有效耗时" in card.get_text()
    points = json.loads(page.select_one('[data-performance-scatter="pages"]')["data-points"])
    assert [point["seconds"] for point in points] == [30]
    assert "等待 MinerU 名额" not in page.get_text()
    assert "等待 PDFium 名额" not in page.get_text()
    assert "100.00 s" not in page.get_text()
    assert "PDF 预扫描 10.00 s" in page.get_text(" ", strip=True)


def test_compile_summary_combines_input_output_and_flags_partial_usage():
    from app.page_browser.browser import _token_summary

    row = {"tokens": {"prompt_tokens": 100, "completion_tokens": 20},
           "token_samples": {"prompt_tokens": 2, "completion_tokens": 2},
           "stages": {"llm.chat": {"calls": 2}}}
    partial = {**row, "tokens": {"prompt_tokens": 60, "completion_tokens": 10},
               "token_samples": {"prompt_tokens": 2, "completion_tokens": 1}}
    markup = BeautifulSoup(_token_summary([row, partial], "每篇编译"), "html.parser")
    assert markup.select_one("h2 + strong").text == "120.00"
    summary = markup.get_text(" ", strip=True)
    assert "每篇编译总 Token 中位数 120.00 1 次" in summary
    assert "1 次用量不完整" in summary and "已上报中位数 95.00 Token · 2 次" in summary
    assert "每篇编译总 Token 暂无数据" in _token_summary([{}], "每篇编译")


def test_performance_selects_lower_stat_per_group():
    from app.page_browser.browser import _token_summary, _duration_stat

    assert _duration_stat([1, 7, 7]) == "5.0 s（平均数）"
    assert _duration_stat([1, 1, 7]) == "1.0 s（中位数）"
    assert _duration_stat([]) == "—"
    rows = [{"tokens": {"prompt_tokens": n, "completion_tokens": 2},
             "token_samples": {"prompt_tokens": 1, "completion_tokens": 1},
             "stages": {"llm.chat": {"calls": 1}}} for n in (1, 7, 7)]
    assert "总 Token 平均数 7.00" in BeautifulSoup(_token_summary(rows, "每问"), "html.parser").get_text(" ", strip=True)
    assert "总 Token 中位数 3.00" in BeautifulSoup(_token_summary([rows[0], *rows[:2]], "每问"), "html.parser").get_text(" ", strip=True)


def test_token_scatter_uses_complete_compiles_and_available_axis():
    from app.page_browser.browser import _performance_scatter

    row = {"operation": "compile", "status": "completed", "document_page_count": 12,
           "file_size_bytes": 1024, "tokens": {"prompt_tokens": 101, "completion_tokens": 20},
           "stages": {"llm.chat": {"calls": 1}}, "token_samples": {"prompt_tokens": 1, "completion_tokens": 1}}
    rows = [row, {**row, "document_page_count": None}, {**row, "token_samples": {}},
            {**row, "status": "failed"}, {**row, "operation": "parse"}]
    for axis, field, count in (("pages", "document_page_count", 1), ("size", "file_size_bytes", 2)):
        html = _performance_scatter(rows, axis, "Token", field, tokens=True)
        chart = BeautifulSoup(html, "html.parser").select_one(f'[data-performance-scatter="tokens-{axis}"]')
        points = json.loads(chart["data-points"])
        assert len(points) == count and points[0]["tokens"] == 121 and points[0]["x"] == row[field]


def test_performance_scoped_history(monkeypatch, tmp_path):
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    scope = Scope(user_id="user001", kb_id="kb001")
    other_scope = Scope(user_id="user001", kb_id="kb002")
    with performance.performance_run(scope, "compile", doc_id="doc004") as run:
        performance.record_document_metadata(Document(
            **scope.model_dump(), doc_id="doc004", doc_name="测试文档", status="COMPLETED",
            file_size_bytes=2 * 1024 * 1024, page_count=12, page_count_source="pdf",
        ))
        performance.record_timing("ingest.extract", 1, 4, {})
        performance.record_timing("ingest.extract", 2, 5, {})
        performance.record_timing("llm.chat", 1, 4, {"usage": {"prompt_tokens": 100, "completion_tokens": 20}})
        performance.record_timing("llm.chat", 2, 5, {"usage": {"prompt_tokens": 200, "completion_tokens": 50}})
        performance.record_timing("llm.chat", 5, 6, {})
    row, = performance.read_performance(scope)
    assert row["stages"]["ingest.extract"] == {"seconds": 4.0, "calls": 2}
    assert row["tokens"] == {"prompt_tokens": 300, "completion_tokens": 70}
    assert row["token_samples"] == {"prompt_tokens": 2, "completion_tokens": 2}
    assert row["elapsed_seconds"] >= 0 and row["cpu_seconds"] >= 0
    assert row["document_page_count"] == 12 and row["file_size_bytes"] == 2 * 1024 * 1024
    assert row["lifetime_peak_mib"] > 0
    assert "related_resources" in row
    assert "host_cpu_percent" not in row
    assert performance.read_performance(other_scope) == []

    async def authorized(requested):
        return None

    monkeypatch.setattr(main, "get_kb_config", authorized)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            for requested in (scope, other_scope):
                response = await client.get("/wiki/performance", params={
                    "userId": requested.user_id, "kbId": requested.kb_id,
                })
                assert response.status_code == 200
                assert ("测试文档" in response.text) == (requested == scope)
                if requested == scope:
                    assert "知识抽取" in response.text and "300 / 70" in response.text
                    assert "部分未报告" not in response.text and "输入、输出均 2/3 次" not in response.text
                    assert 'class="performance-page"' in response.text
                    assert "任务相关服务资源" in response.text and "服务明细" in response.text
                    assert "耗时 vs. 页数" in response.text and "耗时 vs. 文件大小" in response.text
                    assert "12 页 · 2.00 MiB" in response.text
                    import json
                    soup = BeautifulSoup(response.text, "html.parser")
                    pages = json.loads(soup.select_one('[data-performance-scatter="pages"]')["data-points"])
                    sizes = json.loads(soup.select_one('[data-performance-scatter="size"]')["data-points"])
                    assert pages[0]["x"] == 12 and sizes[0]["x"] == 2 * 1024 * 1024
                    assert "本机整体资源" not in response.text

    asyncio.run(check())


def test_related_resources_use_simultaneous_memory_peak(monkeypatch):
    settings = Settings(_env_file=None, mock_parse_backend="builtin")
    monkeypatch.setattr(service_resources, "get_settings", lambda: settings)
    mib = 2**20

    def snapshot(pid, cpu, memory, timestamp):
        return service_resources.Snapshot({(pid, 1): cpu}, memory * mib, timestamp, 10 + timestamp)

    readings = iter([
        {"wiki": snapshot("1", 5, 100, 0), "mock_service": snapshot("2", 10, 50, 0)},
        {"wiki": snapshot("1", 6, 140, 1), "mock_service": snapshot("2", 10.5, 20, 1)},
        {"wiki": snapshot("1", 7, 100, 2), "mock_service": snapshot("2", 11, 70, 2)},
    ])
    monkeypatch.setattr(service_resources, "_process_snapshots", lambda *args: next(readings))
    monitor = service_resources.ServiceResourceMonitor("parse", "mock_service")
    monitor.sample(initial=True)
    monitor.sample()
    monitor.sample()
    result = monitor.finish()
    assert result["status"] == "complete"
    assert result["cpu_seconds"] == 3
    assert result["cpu_percent"] == 150
    assert result["memory_peak_mib"] == 170
    assert result["memory_increase_peak_mib"] == 20
    assert result["services"]["wiki"]["memory_peak_mib"] == 140
    assert result["services"]["mock_service"]["memory_peak_mib"] == 70


def test_unavailable_container_is_not_reported_as_zero(monkeypatch):
    settings = Settings(_env_file=None, milvus_uri="http://localhost:19530")
    monkeypatch.setattr(service_resources, "get_settings", lambda: settings)
    monkeypatch.setattr(service_resources, "_docker_socket", lambda: None)
    monkeypatch.setattr(service_resources, "_process_snapshots", lambda *args: {})
    monitor = service_resources.ServiceResourceMonitor("compile", "wiki")
    monitor.sample(initial=True)
    monitor.sample()
    result = monitor.finish()
    assert result["status"] == "unavailable"
    assert result["memory_peak_mib"] is None
    assert result["services"]["docker:milvus-standalone"]["cpu_seconds"] is None


def test_compile_comparison_pairs_only_identical_inputs(monkeypatch, tmp_path):

    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    scope = Scope(user_id="user001", kb_id="baseline")
    other = Scope(user_id=scope.user_id, kb_id="glm")
    third = Scope(user_id="other", kb_id="glm")

    config = {"model": "qwen4-max", "extract_model": "qwen3.8-flash", "compile_concurrency": 4,
              "settings_hash": "config", "prompt_hash": "prompt", "embedding_model": "embedding",
              "thinking": False, "reasoning_effort": None}
    row = {"operation": "compile", "status": "completed", "doc_id": "doc", "doc_name": "共同样本.pdf",
           "input_fingerprint": "same", "compile_config": config, "elapsed_seconds": 20,
           "published_count": 2, "skipped": 1, "compile_errors": 0, "tokens": {"prompt_tokens": 100, "completion_tokens": 20},
           "token_samples": {"prompt_tokens": 1, "completion_tokens": 1}, "stages": {"llm.chat": {"calls": 1, "seconds": 10}},
           "started_at": "2026-12-22T10:00:00+08:00", "service": "wiki",
           "cpu_percent": 1, "cpu_seconds": 1, "rss_peak_mib": 20}
    comparison = {**row, "compile_config": {**config, "model": "glm-test", "thinking": True, "reasoning_effort": "low"}, "elapsed_seconds": 10}
    for target, records in [(scope, [row]), (other, [comparison, {**comparison, "doc_name": "额外文档", "input_fingerprint": "different"}]),
                            (third, [{**comparison, "doc_name": "其他用户资料"}])]:
        for index, record in enumerate(records):
            state_store._write_json(state_store._scope_dir(target) / "performance" / f"{index}.json", json.dumps(record))

    authorized = []

    async def authorize(requested):
        authorized.append(requested)

    monkeypatch.setattr(main, "get_kb_config", authorize)

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as client:
            response = await client.get("/wiki/performance", params={"userId": scope.user_id, "kbId": scope.kb_id, "compareKbId": other.kb_id})
            assert response.status_code == 200
            section = BeautifulSoup(response.text, "html.parser").select_one(".compile-comparison")
            assert "共有 1 篇相同输入文档" in section.text
            assert "qwen4-max" in section.text and "glm-test" in section.text
            assert "20.0 s" in section.text and "10.0 s" in section.text
            assert "关闭 / —" in section.text and "开启 / low" in section.text
            assert "其他用户资料" not in response.text
            assert "额外文档" not in section.text
            assert authorized == [scope, other]

    asyncio.run(check())


def test_paired_snapshot_ignores_newer_tasks():

    scope = Scope(user_id="u", kb_id="reports_ab_qwen")
    names = [f"样本{i}.pdf" for i in range(10)]
    row = dict(doc_name=names[0], operation="compile", elapsed_seconds=12, status="completed",
               input_fingerprint="same", started_at="2026-12-22T10:00:00+08:00", stages={},
               tokens={"prompt_tokens": None, "completion_tokens": None}, service="wiki",
               rss_peak_mib=20, cpu_percent=1, cpu_seconds=1)
    left = dict(peer="reports_ab_glm", frozen=True, names=names, rows=[row])
    right = dict(peer=scope.kb_id, frozen=True, names=names, rows=[dict(row, elapsed_seconds=20)])
    later = dict(row, elapsed_seconds=999, doc_name="追加.pdf")
    page = BeautifulSoup(render_performance(scope, [later], paired=(left, right)).body, "html.parser")
    chart = page.select_one("#paired10")
    assert "已锁定" in chart.text and "12.0 s" in chart.text and "20.0 s" in chart.text
    assert "追加.pdf" not in chart.text and "追加.pdf" in page.text
    assert len(chart.select("li")) == 20
    right["rows"][0]["input_fingerprint"] = "other"
    page = BeautifulSoup(render_performance(scope, [], paired=(right, left)).body, "html.parser")
    assert "切块不一致" in page.select_one("#paired10").text
    assert "配对样本（0/10）" in page.select_one("#paired10").text


def test_token_stages_isolate_concurrent_decisions_and_retries(monkeypatch, tmp_path):
    monkeypatch.setattr(state_store, "STATE_DIR", tmp_path)
    scope = Scope(user_id="user001", kb_id="kb001")

    async def sample(stage, amount, **fields):
        with performance.token_stage(stage):
            await asyncio.sleep(0)
            performance.record_timing("llm.chat", 1, 2, {
                "usage": {"prompt_tokens": amount, "completion_tokens": 10}, **fields,
            })

    async def run():
        await asyncio.gather(sample("extract", 100), sample("compile", 200, decision="update"),
                             sample("compile", 50, decision="create", attempt=2))
        performance.record_timing("llm.chat", 3, 4, {})

    with performance.performance_run(scope, "compile"):
        asyncio.run(run())
    row, = performance.read_performance(scope)
    stages = row["token_stages"]
    assert stages["extract"]["prompt_tokens"] == 100
    assert stages["update"]["prompt_tokens"] == 200
    assert stages["retry"]["prompt_tokens"] == 50
    assert stages["other"]["incomplete"] == 1
    assert sum(s["calls"] for s in stages.values()) == row["stages"]["llm.chat"]["calls"]
    for key in row["tokens"]:
        assert sum(s[key] for s in stages.values()) == row["tokens"][key]
    assert "编译各阶段 Token 分布" not in render_performance(scope, [row]).body.decode()
