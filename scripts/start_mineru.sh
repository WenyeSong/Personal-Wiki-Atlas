#!/usr/bin/env bash
set -euo pipefail

# 根据项目路径和环境变量启动 MinerU，提供文档解析服务。
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mineru_dir="$project_dir/.venv-mineru"
mineru_api="$mineru_dir/bin/mineru-api"

if [[ ! -x "$mineru_api" ]]; then
  echo "找不到 ${mineru_api}，请先按 README 安装 MinerU 3.3.1。" >&2
  exit 1
fi

# 使用绝对路径，从其他目录运行时也能复用现有模型缓存。
export MINERU_MODEL_SOURCE="${MINERU_MODEL_SOURCE:-modelscope}"
export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-$mineru_dir/model-cache}"
export MINERU_API_OUTPUT_ROOT="${MINERU_API_OUTPUT_ROOT:-$mineru_dir/output}"

# MinerU 3.3.1 的 get_vram() 未单独识别 Apple Silicon (MPS)，默认按 1GB 显存回退会导致
# batch_ratio=1 且每步频繁触发 GC 清缓存；显式声明虚拟内存容量与批处理倍率以释放本机吞吐。
export MINERU_VIRTUAL_VRAM_SIZE="${MINERU_VIRTUAL_VRAM_SIZE:-16}"
export MINERU_HYBRID_BATCH_RATIO="${MINERU_HYBRID_BATCH_RATIO:-4}"

# MinerU 3.3.1 的 PDF 分类仍使用 get_pos，pypdfium2 5.x 已将其改名为 get_bounds。
# requirements-mineru-macos.txt 固定 pdftext==0.6.3（配套 pypdfium2 4.30），
# 这里保留补丁，误装 5.x 时也不会崩。
exec "$mineru_dir/bin/python" -c '
import pypdfium2

if not hasattr(pypdfium2.PdfImage, "get_pos") and hasattr(pypdfium2.PdfImage, "get_bounds"):
    pypdfium2.PdfImage.get_pos = pypdfium2.PdfImage.get_bounds

from mineru.cli.fast_api import main
main()
' --host 127.0.0.1 --port 8002 --enable-vlm-preload "${MINERU_VLM_PRELOAD:-true}"
