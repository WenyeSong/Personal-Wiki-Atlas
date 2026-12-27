"""用 HTTP Mock 验证模型提前结束和长度重试。"""

import asyncio
import json
from functools import partial

import httpx
import pytest

from app.clients import llm_client
from app.config import Settings


@pytest.mark.parametrize(("content", "unwrap", "accepted"), [
    ([{"action": "skip", "reason": "证据不足"}], True, True),
    ([{"action": "skip"}], False, False),
    ([], True, False),
    ([{"action": "create"}, {"action": "skip"}], True, False),
    (["skip"], True, False),
])
def test_single_object_array_recovery(monkeypatch, caplog, content, unwrap, accepted):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="test")
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps(content)},
        }]})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    if accepted:
        assert asyncio.run(llm_client.call_llm("规则", "证据", unwrap_single_object=unwrap)) == content[0]
        assert "json_unwrapped=True" in caplog.text
    else:
        with pytest.raises(llm_client.LLMJSONShapeError):
            asyncio.run(llm_client.call_llm("规则", "证据", unwrap_single_object=unwrap))
    assert len(calls) == 1


@pytest.mark.parametrize("content", [[], [{"from_page_id": "a"}, {"from_page_id": "b"}],
                                     [{"relations": [{"from_page_id": "a"}]}]])
def test_relation_array_recovery(monkeypatch, content):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="test")
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"choices": [{
        "finish_reason": "stop", "message": {"content": json.dumps(content)},
    }]}))
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    result = asyncio.run(llm_client.call_llm("规则", "证据", array_result_key="relations"))
    expected = content[0]["relations"] if len(content) == 1 and "relations" in content[0] else content
    assert result == {"relations": expected}


@pytest.mark.parametrize(("reasons", "expected_limits"), [
    (["length", "stop"], [4000, 8000]),
    (["length", "length"], [4000, 8000]),
    (["content_filter"], [4000]),
])
def test_llm_retries_only_truncation_once(monkeypatch, caplog, reasons, expected_limits):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="test",
                        llm_api_key="test-key", llm_length_retry_max_tokens=8000)
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")
    limits = []

    def respond(request):
        reason = reasons[len(limits)]
        payload = json.loads(request.content)
        assert payload["enable_thinking"] is False
        limits.append(payload["max_completion_tokens"])
        content = '{"action": "create"}' if reason == "stop" else '{"action":'
        return httpx.Response(200, json={"choices": [{
            "finish_reason": reason, "message": {"content": content},
        }]})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))

    async def call():
        return await llm_client.call_llm("规则", "证据", max_output_tokens=4000, enable_thinking=False)

    if reasons[-1] == "stop":
        assert asyncio.run(call()) == {"action": "create"}
    else:
        with pytest.raises(llm_client.LLMResponseError):
            asyncio.run(call())
    assert limits == expected_limits
    assert f"finish_reason={reasons[-1]}" in caplog.text


def test_llm_http_error_logs_provider_diagnostics_without_request_content(monkeypatch, caplog):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="test",
                        llm_api_key="secret-test-key")
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    caplog.set_level("INFO", logger="uvicorn.error.personal_wiki")

    def respond(request):
        assert "enable_thinking" not in json.loads(request.content)
        return httpx.Response(400, headers={"X-Request-ID": "provider-123"}, json={
            "error": {"code": "InvalidParameter", "message": "Invalid response_format: secret-test-key 待验证的原文"},
        })

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))

    with pytest.raises(httpx.HTTPStatusError) as failure:
        asyncio.run(llm_client.call_llm("规则", "待验证的原文"))
    assert failure.value.response.status_code == 400
    assert "provider-123" in caplog.text and "code=InvalidParameter" in caplog.text
    assert "Invalid response_format" in caplog.text
    assert "secret-test-key" not in caplog.text and "待验证的原文" not in caplog.text


def test_input_guard_and_output_ceiling(monkeypatch):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="test",
                        llm_length_retry_max_tokens=100000)
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)
    limits = []

    def respond(request):
        limits.append(json.loads(request.content)["max_completion_tokens"])
        reason = "length" if len(limits) == 1 else "stop"
        return httpx.Response(200, json={"choices": [{"finish_reason": reason, "message": {"content": "{}"}}]})

    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=transport))
    with pytest.raises(llm_client.LLMResponseError, match="128000"):
        asyncio.run(llm_client.call_llm("规" * 30000, "文" * 15000))
    for limit in (20000, 64000, None):
        asyncio.run(llm_client.call_llm("规则", "证据", max_output_tokens=limit))
    assert limits == [20000, 32000, 32000, 32000]


@pytest.mark.parametrize("system", ["规则", "只输出 json 对象"])
def test_json_mode_instruction(monkeypatch, system):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="test")
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)

    def respond(request):
        payload = json.loads(request.content)
        assert payload["messages"][0]["content"].lower().count("json") == 1
        assert payload["messages"][1]["content"] == "原文"
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]})

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)))
    asyncio.run(llm_client.call_llm(system, "原文"))


@pytest.mark.parametrize("thinking,effort", [(False, None), (True, "low")])
def test_reasoning_effort_request(monkeypatch, thinking, effort):
    settings = Settings(_env_file=None, llm_base_url="https://llm.example/v1", llm_model="glm-5.3")
    monkeypatch.setattr(llm_client, "get_settings", lambda: settings)

    def respond(request):
        payload = json.loads(request.content)
        assert payload["enable_thinking"] is thinking
        if effort is None:
            assert "reasoning_effort" not in payload
        else:
            assert payload["reasoning_effort"] == effort
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]})

    monkeypatch.setattr(llm_client.httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)))
    asyncio.run(llm_client.call_llm("规则", "证据", enable_thinking=thinking, reasoning_effort=effort))
