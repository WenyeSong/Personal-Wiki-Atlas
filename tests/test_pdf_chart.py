"""验证单图上传证据、模型请求和经授权的预览。"""

import asyncio
import base64
import json
from functools import partial
from io import BytesIO

import httpx
from PIL import Image
from pypdf import PdfWriter

from app import main
from app.clients import knowledge_client
from app.config import Settings
from app.models import Scope, WikiPage
from mock_service import pdf_charts, uploads
from mock_service.main import app as mock_app


def test_pdf_chart_upload_and_scoped_preview(monkeypatch, tmp_path):
    settings = Settings(_env_file=None, mock_parse_backend="builtin", mock_enable_pdf_charts=True,
                        vision_base_url="http://vision/v1", vision_model="vl", vision_image_max_tokens=4096)
    for module in (main, knowledge_client, uploads, pdf_charts):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    monkeypatch.setattr("app.clients.llm_client.get_settings", lambda: settings)
    monkeypatch.setattr(uploads, "UPLOADS", tmp_path)

    image = BytesIO()
    Image.new("RGB", (2, 2), "white").save(image, format="PNG")
    png = image.getvalue()
    chart = pdf_charts.ChartCrop(1, 22, "现金及同比", "2025 现金 100 同比未知", png)
    other = pdf_charts.ChartCrop(1, 23, "另一张图", "2025 利润 200", png)
    monkeypatch.setattr(pdf_charts, "crop_pdf_charts", lambda _: ([chart, other], {1: "绪论"}))

    def vision(request):
        payload = json.loads(request.content)
        assert payload["model"] == "vl" and request.url.path == "/v1/chat/completions"
        prompt, picture = payload["messages"][1]["content"]
        assert base64.b64decode(picture["image_url"]["url"].split(",", 1)[1]) == png
        evidence = json.loads(prompt["text"])
        if evidence["figure_number"] == 23:
            return httpx.Response(400)
        assert evidence["pdf_text"] == chart.text
        points = [
            {"indicator": "现金", "period": "2025", "value": 100, "unit": "百万元", "axis": "left"},
            {"indicator": "同比", "period": "2025", "value": None, "unit": "%", "axis": "right"},
        ]
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": json.dumps({"points": points})},
        }]})

    client = httpx.AsyncClient

    def upstream(*args, **kwargs):
        mock = httpx.ASGITransport(app=mock_app)

        class Transport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                if request.url.host == "vision":
                    return vision(request)
                return await mock.handle_async_request(request)

        return client(*args, **kwargs, transport=Transport())

    monkeypatch.setattr(knowledge_client.httpx, "AsyncClient", upstream)
    scope = Scope(user_id="user001", kb_id="kb001")
    params = {"userId": scope.user_id, "kbId": scope.kb_id}
    pdf = BytesIO()
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(pdf)

    async def check():
        async with client(transport=httpx.ASGITransport(app=main.app), base_url="http://wiki") as wiki:
            response = await wiki.post("/wiki/documents", params=params, files={"file": ("测试.pdf", pdf.getvalue())})
            assert response.status_code == 202
            doc_id = response.json()["doc_id"]
            document = await knowledge_client.get_document(scope, doc_id)
            assert document.status == "COMPLETED"
            prose, evidence, unparsed = document.chunks
            assert prose.content == "绪论" and evidence.chunk_id == "chart-p1-n22"
            assert evidence.chart.points[1].value is None and evidence.chart.points[1].axis == "right"
            assert unparsed.chart.points == [] and other.text in unparsed.content

            async def resolve(requested, page_id):
                return WikiPage(**requested.model_dump(), page_id=page_id, title="资金", normalized_name="资金",
                                page_type="concept", content="现金为 100 百万元。", sources=[evidence.source_ref])

            async def connections(*args):
                return []

            monkeypatch.setattr(main, "resolve_page", resolve)
            monkeypatch.setattr(main, "list_page_connections", connections)
            page = await wiki.get("/wiki/pages/cash", params=params)
            assert page.status_code == 200 and "百万元</td>" in page.text and "右轴</td>" in page.text
            assert 'src="/wiki/documents/' in page.text and "chart-p1-n23" not in page.text

            path = f"/wiki/documents/{doc_id}/chunks/{evidence.chunk_id}/preview.png"
            preview = await wiki.get(path, params=params)
            assert preview.status_code == 200 and preview.content == png and "no-store" in preview.headers["Cache-Control"]
            assert (await wiki.get(path, params={**params, "userId": "other"})).status_code == 404
            async with client(transport=httpx.ASGITransport(app=mock_app), base_url="http://mock") as mock:
                forbidden = await mock.post("/api/knowledgecorpus/docmanage/chart-preview.png",
                                            params={"chunkId": evidence.chunk_id},
                                            json={**params, "userId": "other", "docId": doc_id})
                assert forbidden.status_code == 404

    asyncio.run(check())
