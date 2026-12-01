from unittest.mock import Mock

import httpx
import pytest
from langchain_core.documents import Document
from openai import RateLimitError

from frontend.app import build_app, render_result
from frontend.hr_policy import answer_policy, format_hr_error, main
from asisten_hr.generation import GenerationBudgetExceeded
from asisten_hr.vector_store import create_hr_vector_store


@pytest.mark.parametrize("question", [
    "Umur berapa yang paling banyak resign?",
    "Pada usia berapa karyawan paling sering resign?",
])
def test_attrition_age_paraphrases_stay_local(question, tmp_path):
    dataset = tmp_path / "attrition.csv"
    dataset.write_text("Age,Attrition\n29,Yes\n31,Yes\n29,Yes\n31,Yes\n40,No\n", encoding="utf-8")
    rag = Mock()
    result = answer_policy(question, rag, dataset)
    assert result["mode"] == "local_statistics"
    assert "29 dan 31 tahun" in result["answer"]
    assert "masing-masing 2 kasus" in result["answer"]
    rag.assert_not_called()


@pytest.mark.parametrize("question", [
    "Berapa jumlah karyawan yang resign karena gaji rendah?",
    "Berapa persentase karyawan yang resign karena gaji rendah?",
])
def test_attrition_count_or_rate_by_reason_returns_a_renderable_abstention(question, tmp_path):
    rag = Mock()
    result = answer_policy(question, rag, tmp_path / "unused.csv")
    assert result["mode"] == "local_statistics"
    assert result["status"] == "insufficient_evidence"
    assert "CSV tidak mencatat alasan karyawan keluar" in render_result(result)
    rag.assert_not_called()


def test_attrition_reason_comparison_and_policy_question_keep_their_routes(tmp_path):
    dataset = tmp_path / "attrition.csv"
    dataset.write_text("Age,MonthlyIncome,Attrition\n29,2000,Yes\n31,3000,No\n", encoding="utf-8")
    rag = Mock()
    result = answer_policy("Kenapa resign, apakah karena umur sudah tua atau gaji sedikit?", rag, dataset)
    assert result["status"] == "answered"
    assert "1/1 kasus" in result["answer"] and "0/1 kasus" in result["answer"]
    rag.assert_not_called()
    question = "Apa syarat mengundurkan diri?"
    assert answer_policy(question, rag, dataset) is rag.return_value
    rag.assert_called_once_with(question)


@pytest.mark.parametrize("question", [
    "Pasal berapa tentang pensiun?",
    "Berapa hari pemberitahuan sebelum mengundurkan diri?",
    "Berapa jumlah hari pemberitahuan sebelum mengundurkan diri?",
])
def test_regulatory_question_uses_rag(question, tmp_path):
    rag = Mock()
    assert answer_policy(question, rag, tmp_path / "unused.csv") is rag.return_value
    rag.assert_called_once_with(question)


def test_hr_cloud_store_rejects_external_host_and_closes_on_setup_error(monkeypatch):
    client = Mock()
    connect = Mock(return_value=client)
    monkeypatch.setattr("qdrant_client.QdrantClient", connect)
    with pytest.raises(ValueError, match="endpoint HTTPS Qdrant Cloud"):
        create_hr_vector_store("https://example.org", "test-key", None, [])
    connect.assert_not_called()

    client.collection_exists.side_effect = RuntimeError("setup failed")
    with pytest.raises(RuntimeError, match="setup failed"):
        create_hr_vector_store("demo.cloud.qdrant.io", "test-key", None, [])
    connect.assert_called_once_with(url="https://demo.cloud.qdrant.io", api_key="test-key", timeout=15)
    client.close.assert_called_once()


@pytest.mark.parametrize("name, value, expected", [
    ("QDRANT_API_KEY", " ", "QDRANT_API_KEY"),
    ("OPENROUTER_API_KEY", "", "OPENROUTER_API_KEY"),
    ("RUN_LIVE", "false", "RUN_LIVE (setel ke true)"),
])
def test_startup_names_only_incorrect_setting(monkeypatch, name, value, expected):
    monkeypatch.setattr("dotenv.load_dotenv", Mock())
    settings = {
        "HR_HANDBOOK_PDF": "demo.pdf",
        "HR_ADDITIONAL_PDFS": "",
        "QDRANT_HOST": "demo.cloud.qdrant.io",
        "QDRANT_API_KEY": "qdrant-test-key",
        "OPENROUTER_API_KEY": "openrouter-test-key",
        "LLM_MODEL": "demo/model",
        "RUN_LIVE": "true",
    }
    for setting, configured in {**settings, name: value}.items():
        monkeypatch.setenv(setting, configured)

    with pytest.raises(SystemExit) as error:
        main()
    assert str(error.value) == f"Periksa pengaturan .env berikut: {expected}."


def test_hr_rate_limit_and_demo_budget_have_different_messages():
    response = httpx.Response(429, request=httpx.Request("POST", "https://openrouter.ai"))
    rate = RateLimitError("detail provider", response=response, body=None)
    assert "Tunggu sebentar" in format_hr_error(rate)
    assert "Jalankan ulang Gradio" in format_hr_error(GenerationBudgetExceeded())


def test_hr_chat_shows_examples_and_cited_sources_before_details():
    cited = Document(page_content="Syarat THR", metadata={
        "chunk_id": "hr/1", "title": "Permenaker 6/2016", "source_url": "Permenaker 6/2016, halaman 4",
    })
    retrieved = Document(page_content="<script>alert(1)</script>", metadata={
        "chunk_id": "hr/2", "title": "Dokumen lain", "source_url": "Dokumen lain, halaman 3",
    })
    demo = build_app(lambda _: {
        "mode": "live", "status": "answered", "answer": "Jawaban THR.",
        "citations": [cited.metadata], "evidence": [retrieved, cited],
    }, None, examples=["Kapan THR dibayar?"], compact_sources=True)
    try:
        assert demo.examples == ["Kapan THR dibayar?"]
        answer, details = demo.fn("Kapan THR dibayar?", []).split("<details>", 1)
        assert "Permenaker 6/2016, halaman 4" in answer
        assert "Dokumen lain" not in answer and "hr/1" not in answer
        assert "Dokumen lain" in details and "<script>" not in details
        assert "</details>" in details
    finally:
        demo.close()
