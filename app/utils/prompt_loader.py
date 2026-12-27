"""从 app/prompts 加载 Markdown 系统提示词。"""

from pathlib import Path

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"


# 解析提示词文件的路径，并确认文件位于提示词目录内。
# 通过路径和扩展名检查后按 UTF-8 读取 Markdown。
def load_prompt(filename: str) -> str:
    path = (PROMPTS / filename).resolve()
    if not path.is_relative_to(PROMPTS) or path.suffix != ".md":
        raise ValueError("Prompt 路径必须指向 prompts 下的 Markdown 文件")
    return path.read_text(encoding="utf-8")


# 保持本轮精简前的证据预算。新版规则增长时以实际长度为准。
_INGEST_PROMPT_RESERVE = {"extract.md": 15114, "compile.md": 9427}


# 根据模板文件名和抽取粒度拼装提示词，返回完整文本及需预留的字节数。
def ingest_prompt(filename: str, granularity: str) -> tuple[str, int]:
    """返回实际发送的提示词和分批时预留的 UTF-8 字节数。"""
    rules = load_prompt(filename)
    suffix = "\n" + load_prompt(f"granularity/{granularity}.md")
    reserve = max(len(rules.encode()), _INGEST_PROMPT_RESERVE[filename])
    return rules + suffix, reserve + len(suffix.encode())
