# Pengujian Asisten Kebijakan HR

Dari folder `asisten-hr`, aktifkan lingkungan Python lalu jalankan
`python -m pip install -e ".[hr,dev]"` dan `python -m pytest -q`.
Tes khusus HR berada di [`test_hr_policy.py`](../../tests/test_hr_policy.py).
Tes tersebut memeriksa pemilihan jalur regulasi dan statistik, pesan
konfigurasi, serta tampilan sumber dengan data contoh.

Untuk uji live, ikuti [panduan menjalankan aplikasi](../../README.md#menjalankan-asisten-kebijakan-hr).
Cocokkan nama koleksi aktif di terminal dengan dashboard Qdrant. Di Gradio,
coba satu pertanyaan regulasi bersitasi dan satu pertanyaan statistik.
Lihat [panduan implementasi](../../docs/hr_implementation_guide.md) untuk
mengulang uji pencarian lokal dan uji OpenRouter secara terpisah.

## Catatan Historis Workshop RAG Finansial v0.2.0

Status di bawah ini merekam pengujian paket workshop finansial Level 2 saat
rilis kandidat. Untuk aplikasi HR, gunakan langkah pengujian di atas.

Local runtime Python 3.13.5, Pydantic 2.13.5, Gradio 6.5.1, Pytest 9.0.2, nbformat 5.10.4. Actual `pytest -q --disable-warnings`: **44 passed, 5 skipped**. 23 additional passing tests relative to v0.1.1. The local test suite uses injected retrieval and generation fixtures; actual Pydantic and Gradio construction/callbacks execute. No fixture result is a model quality measurement.

| Verification | Status |
|---|---|
| Original 21 Level 1 tests | Passed |
| New Level 2 application tests | 23 passed |
| Dataset, provenance, manifest, teaching HTML | 5 files byte-for-byte unchanged from v0.1.1 |
| Ingestion, embeddings, retrieval, generation, schemas, pipeline | 6 files byte-for-byte unchanged |
| Three matched notebook pairs (B01–B12, I01–I05, E01–E05) | Format, syntax (including top-level await) and exercise alignment passed |
| Benchmark coverage, complete evidence, denominators and Q10 null metrics | Passed with injected retrieval fixtures |
| Invalid and duplicate evidence IDs, invalid scores | Rejected |
| Empty sparse-result handling, no fabricated precision | Passed |
| Citation identity and development response-policy distinction | Passed with injected model fixtures |
| Operational timeout vs abstention; sanitized local diagnostics | Passed |
| Cloud trace disabled by default and rejects wrong exercise | Passed without SDK |
| Hybrid collection count and frontend mode label | Passed with fixtures; actual Gradio construction/callback |
| Real Qdrant + LangChain | Skipped: missing packages |
| Real MiniLM + Qdrant | Skipped: opt-in and missing model dependencies |
| Real Docling | Skipped: opt-in and missing package |
| Real FastEmbed BM25 + hybrid Qdrant | Skipped: opt-in and missing packages |
| Real Ragas ID scoring | Skipped: missing Ragas |
| Live OpenRouter / Ragas judge compatibility | Pending |
| LangSmith SDK, trace arrival and privacy inspection | Pending |
| Complete Colab notebook execution and rendered presentation | Pending |
| Browser UI visual check, Python 3.11/3.12 compatibility, dependency lock | Pending |

Network-dependent AI packages are absent locally (langchain-core, langchain-qdrant, qdrant-client, fastembed, ragas, langsmith). This archive has no actual measured retrieval or semantic scores. Do not infer production quality from the fixture tests. Ragas 0.4.1's legacy ID metrics and collections semantic API, Qdrant hybrid configuration, and LangSmith runtime masking are based on documented APIs but are not runtime-certified here. Official raw BI/OJK sources remain pending acquisition and review.

### Workshop acceptance path

1. In a fresh connected CPU Colab runtime run the **Level 1 instructor** notebook with default options and the full v0.2.0 ZIP. Inspect real embeddings, index and retrieval; save `rag_beginner_retrieval.json`.
2. Run the **02_improve_rag** instructor notebook in a fresh runtime; save `retrieval_comparison.json`. Inspect all 10 rows per method, Q09 coverage, and package versions. Q10 has no gold evidence. Hybrid is not assumed superior. Check zero/partial results rather than padding to k.
3. Run **03_evaluate_rag** with default no-paid-call mode. Save `quality_retrieval.json` and `quality_diagnostics.json`. Check Ragas ID metrics against expected IDs; do not score empty or unanswerable cases with the library. If desired, enable actual live generation and select one judge metric; judge results must be independently reviewed. Cloud tracing is optional, fixed public Q09 only, and must be verified in LangSmith before acceptance.
4. On the intended Python version run `python -m pip install -e ".[hybrid,evaluation,dev]"`, `python -m pytest -q`, and opt in to real integration tests with documented environment switches. Review Gradio desktop/mobile locally.

Decisions: one dual-vector index for fair retrieval comparison, flat modules, no duplicated RAG pipeline, optional extra dependency groups, no automatic retrieval winner, no automatic cloud tracing, and no production release claim. Reranking, response relevancy, comprehensive production trace/monitoring and API/deployment are deferred. The default BM25 language behavior is not tuned for Indonesian. The corpus is a tiny development set of curated paraphrases, not independent or authoritative test data.
