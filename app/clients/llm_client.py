"""调用兼容 OpenAI Chat Completions 的语言模型，读取和校验模型返回的 JSON 结果。"""

import base64
import json
from typing import Any

import httpx

from app.config import get_settings
from app.utils.logger import timed_event


INPUT_TOKEN_LIMIT = 128_000
OUTPUT_TOKEN_LIMIT = 32_000
# 两条文本消息按 UTF-8 字节保守计量，另为服务端 chat 模板预留余量。
CHAT_TEMPLATE_RESERVE = 4096


class LLMResponseError(ValueError):
    """模型服务返回了中断或无法解析的响应。"""


class LLMJSONShapeError(LLMResponseError):
    """模型成功返回 JSON，但顶层结构不是对象。"""


def _error_details(response: httpx.Response, redactions: tuple[str, ...]) -> dict[str, str]:
    """提取上游错误字段，省略完整响应和请求内容。"""
    details = {
        "content_type": response.headers.get("content-type"),
        "request_id": response.headers.get("x-request-id") or response.headers.get("x-dashscope-request-id"),
    }
    try:
        body = response.json()
    except ValueError:
        body = None
    if isinstance(body, dict):
        details["request_id"] = details["request_id"] or body.get("request_id")
        error = body.get("error")
        fields = error if isinstance(error, dict) else body
        for key in ("code", "type", "param", "message"):
            details[key] = fields.get(key)

    result = {}
    for key, value in details.items():
        if type(value) not in (str, int) or value == "":
            continue
        text = str(value)
        for redaction in redactions:
            if redaction:
                text = text.replace(redaction, "[已省略]")
        result[key] = " ".join(text.split())[:300]
    return result


# 将系统提示、用户输入和可选图片提交给模型，解析响应并返回 JSON 对象。
# 向兼容 Chat Completions 的接口发送系统提示和用户输入。
# 校验生成完整性，并将响应解析成 JSON 对象。
async def call_llm(
    system_prompt: str, user_prompt: str, *, max_output_tokens: int | None = None,
    enable_thinking: bool | None = None, reasoning_effort: str | None = None, image_png: bytes | None = None,
    model: str | None = None, unwrap_single_object: bool = False,
    array_result_key: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    # JSON 模式要求消息显式提及 JSON。补充指令也计入输入预算。
    if "json" not in system_prompt.lower():
        system_prompt += "\n只返回一个 JSON 对象。"
    input_bytes = len(system_prompt.encode("utf-8")) + len(user_prompt.encode("utf-8"))
    input_bound = input_bytes + CHAT_TEMPLATE_RESERVE
    if image_png is not None:
        # 视觉 token 取决于部署的图像编码器，不能根据 PNG 或 Base64 的长度换算。
        if settings.vision_image_max_tokens is None:
            raise LLMResponseError("请配置视觉部署的单图 token 上界 VISION_IMAGE_MAX_TOKENS")
        input_bound += settings.vision_image_max_tokens
    if input_bound > INPUT_TOKEN_LIMIT:
        raise LLMResponseError(f"输入超出单轮保守预算（文本 {input_bytes} 字节，含预留上界 {input_bound}，限额 128000）")
    max_output_tokens = min(max_output_tokens if max_output_tokens is not None else OUTPUT_TOKEN_LIMIT,
                            OUTPUT_TOKEN_LIMIT)
    if max_output_tokens <= 0:
        raise ValueError("单轮输出 token 预算须大于零")
    retry_limit = min(settings.llm_length_retry_max_tokens, OUTPUT_TOKEN_LIMIT)
    image_base64 = ""
    if image_png is None:
        model = model or settings.llm_model
        base_url = settings.llm_base_url
        api_key = settings.llm_api_key.get_secret_value()
        if not model or not base_url:
            raise NotImplementedError("请配置 LLM 地址和模型")
        user_content = user_prompt
    else:
        model, base_url = settings.vision_model, settings.vision_base_url
        api_key = settings.vision_api_key.get_secret_value()
        if not model or not base_url:
            raise NotImplementedError("请配置视觉模型地址和模型")
        image_base64 = base64.b64encode(image_png).decode("ascii")
        user_content = [
            {"type": "text", "text": user_prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
        ]
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "response_format": {"type": "json_object"},
    }
    if enable_thinking is not None:
        # 由调用方选择是否发送供应商扩展字段，抽取和编译可以减少思考占用的输出预算。
        payload["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    # 模型生成可能较慢，读取响应单独延长，连接和写入沿用共享超时。
    timeout = httpx.Timeout(settings.timeout_seconds, read=settings.llm_read_timeout_seconds)
    attempt = 1
    async with httpx.AsyncClient(timeout=timeout) as client:
        while True:
            payload["max_completion_tokens"] = max_output_tokens
            with timed_event("llm.chat", model=model, read_timeout_seconds=timeout.read,
                             attempt=attempt, max_output_tokens=max_output_tokens, input_bytes=input_bytes,
                             enable_thinking=enable_thinking, reasoning_effort=reasoning_effort) as event:
                # 模型接口 POST /chat/completions：按配置的模型地址发送请求。
                response = await client.post(
                    f"{base_url.rstrip('/')}/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {api_key}"},
                )
                event["status_code"] = response.status_code
                if response.is_error:
                    # 把上游的具体拒绝原因记入终端，便于定位对外 502 对应的原始错误。
                    event["upstream_error"] = _error_details(response, (api_key, system_prompt, user_prompt, image_base64))
                response.raise_for_status()
                try:
                    body = response.json()
                    choice = body["choices"][0]
                    finish_reason = choice["finish_reason"]
                except (ValueError, KeyError, IndexError, TypeError) as exc:
                    raise LLMResponseError("模型响应缺少有效的生成结果") from exc
                event.update(usage=body.get("usage"), finish_reason=finish_reason)

                if finish_reason == "length":
                    # 只为明确截断的请求提高一次已知预算，避免重复解析截断 JSON 或无限重试。
                    if attempt == 1 and max_output_tokens < retry_limit:
                        max_output_tokens = min(max_output_tokens * 2, retry_limit)
                        event["retry_max_output_tokens"] = max_output_tokens
                        attempt += 1
                        continue
                    raise LLMResponseError("模型输出达到长度限制，未返回完整 JSON")
                if finish_reason != "stop":
                    raise LLMResponseError("模型提前结束生成，具体结束原因见后端日志")
                try:
                    result = json.loads(choice["message"]["content"])
                except (ValueError, KeyError, TypeError) as exc:
                    event["raw_content_type"] = type(choice["message"].get("content")).__name__
                    event["raw_content_preview"] = str(choice["message"].get("content"))[:200]
                    raise LLMResponseError("模型输出无法解析为 JSON") from exc
                # 单对象编译允许修复模型多包的一层数组。保留对象内容，交给调用方校验字段与引用。
                if isinstance(result, list):
                    event["json_array_length"] = len(result)
                    if array_result_key is not None:
                        # 关系生成允许多条结果，兼容裸数组及单元素外层包装。
                        if len(result) == 1 and isinstance(result[0], dict) and array_result_key in result[0]:
                            result = result[0]
                        else:
                            result = {array_result_key: result}
                        event["json_array_wrapped"] = array_result_key
                    elif unwrap_single_object and len(result) == 1 and isinstance(result[0], dict):
                        result = result[0]
                        event["json_unwrapped"] = True
                if not isinstance(result, dict):
                    event["parsed_json_type"] = type(result).__name__
                    raise LLMJSONShapeError("模型响应必须为 JSON 对象")
                if result.get("action") in ("create", "update", "skip"):
                    event["decision"] = result["action"]
                return result
