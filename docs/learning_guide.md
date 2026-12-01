# Arsip Panduan Workshop RAG Finansial

Materi ini mendampingi notebook latihan finansial dengan korpus BI/OJK. Untuk proyek HR, buka [panduan implementasi Asisten Kebijakan HR](hr_implementation_guide.md).

**Goal:** Explain how a question is converted into a grounded answer, then connect a real retrieval pipeline to Gradio. Prerequisite: basic Python functions, lists and dictionaries. Begin with an instructor demo of the app, then build in order. Use the source files to explain library calls; students write the calls in notebooks, not a second set of modules.

| Exercise | Source | Inspect |
|---|---|---|
| B01 | ingestion.py: baseline_documents | text, metadata |
| B02 | ingestion.py: split_documents / load_documents | token counts, chunk boundaries |
| B03 | embeddings.py: get_embeddings | dimension and numeric vector |
| B04 | vector_store.py: create_vector_store | collection name |
| B05 | vector_store.py: index_documents | 12 stored points |
| B06 | retrieval.py: retrieve_with_scores | ranks, similarity, evidence |
| B07 | generation.py: build_context / build_prompt | actual prompt |
| B08 | schemas.py: Answer / validate_answer | schema and status |
| B09 | generation.py: build_chain / make_generator | optional model configuration |
| B10 | pipeline.py: ask | retrieval-only or validated response |
| B11 | retrieval.py: retrieve | Q09 expected evidence coverage |
| B12 | frontend/app.py: build_app | interactive UI |

## Instructor guidance

Open each module at the indicated function, explain its inputs and outputs, then let students complete the small call in the student notebook. For instance, `retrieve_with_scores` delegates ranking to Qdrant; the code around it checks inputs. Ask students to trace question → vectors → evidence → prompt → answer. The default notebook does not generate answers, and no scores are predetermined. Use the actual results after execution. The instructor version provides the completed cells. If retrieval fails, inspect the environment and tokenizer before proceeding; do not substitute made-up data.

Core learning is dense retrieval and the shared pipeline; Docling and live generation are opt-in to limit setup friction and cost. Level 2 introduces hybrid retrieval and evaluation; Level 3 introduces API and deployment.

## Level 2 — Improve

| Exercise | Source | Inspect |
|---|---|---|
| I01 | vector_store.py: get_sparse_embeddings | active indices and weights |
| I02 | vector_store.py: create_hybrid_store / index_documents | same twelve points with two fields |
| I03 | vector_store.py: retrieval_views | Q09 rankings in each mode |
| I04 | evaluation.py: benchmark / summarize | nine answerable questions and Q09 coverage |
| I05 | frontend/app.py: build_app | selected mode, same pipeline |
| E01 | evaluation.py: benchmark | question-level misses |
| E02 | evaluation.py: ragas_id_scores | actual Ragas ID precision and recall |
| E03 | observability.py: observe_request / evaluation.answer_checks | errors, status and citation integrity |
| E04 | evaluation.py: semantic_score | optional actual judge result |
| E05 | observability.py: trace_public_retrieval | optional cloud diagnostic |

Teach I01–I05 before E01–E05. E04/E05 are opt-in extensions; basic students can complete the local retrieval workflow without paid model calls or cloud tracing. Use actual results, never fixture scores as performance evidence. The core tasks are function calls plus result inspection; the supporting modules contain the actual library implementation. Explain why scores are not cross-mode comparable, why Q09 coverage matters, and why a citation ID can exist without supporting the answer. Reranking, response relevancy, full production tracing, FastAPI and Docker are deferred to keep the core workshop manageable.

References (API contracts, not runtime verification):
- https://qdrant.tech/documentation/frameworks/langchain/
- https://qdrant.tech/documentation/search/text-search/sparse-vector-search/
- https://docs.ragas.io/en/v0.4.1/references/metrics/
- https://docs.ragas.io/en/v0.4.1/howtos/migrations/migrate_from_v03_to_v04/
- https://reference.langchain.com/python/langsmith/run_helpers/tracing_context

## Start here: Google Colab (recommended for students)

1. From the GitHub repository, choose **Code > Download ZIP**, then download the instructor or student notebook. Open the notebook at https://colab.research.google.com/.
2. In a fresh CPU runtime, leave `INSTALL_PACKAGES=True`, `RUN_DOCLING=False`, `RUN_LIVE=False`, `LAUNCH_UI=False`. Run cells in order. Upload the complete ZIP when prompted. The notebook extracts the project and imports its actual source modules. The student notebook requires completion of B01–B12 before moving forward.
3. If package installation requires a runtime restart, restart, set `INSTALL_PACKAGES=False` only after installation succeeded, and upload the ZIP again if the repository is not found. An internet connection is required for packages and MiniLM weights.
4. Inspect the embedding vector, retrieved evidence and coverage chart. Download `reports/evaluation/rag_beginner_retrieval.json` from the project directory displayed in setup. This is a small development-set benchmark, not a held-out test.
5. For live answers, add `OPENROUTER_API_KEY` to Colab Secrets, enable notebook access, set `RUN_LIVE=True` and set `LLM_MODEL` to an explicit compatible model from https://openrouter.ai/models?supported_parameters=structured_outputs. Rerun in order. Calls may incur charges; use provider spending limits. The eight-call budget is per generator instance, not a durable spending limit.
6. To show the UI in Colab, set `LAUNCH_UI=True` and (only if you accept an external tunnel) `ALLOW_COLAB_SHARE=True` before rerunning the launch cell. Enter a private password (12+ characters). Only use the public teaching corpus. Stop the app/runtime afterwards. Local launch is preferred when possible.
7. Optional extraction: in a fresh runtime set `RUN_DOCLING=True` before installation. The bundled QRIS teaching HTML is assembled from the curated corpus, not downloaded official material. Its practice chunks are not indexed into the baseline.

## Run the same application on Windows (VS Code terminal)

Extract the ZIP and open the `asisten-hr` folder. Python 3.11 or 3.12 is the recommended candidate environment; compatibility of the full dependency set still requires validation.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .
.venv\Scripts\python.exe -m frontend.app
```

Open the local URL printed by Gradio. Retrieval only is the default, no API key required. For optional live answers, copy `.env.example` to `.env`, set `RUN_LIVE=true`, `LLM_MODEL` and `OPENROUTER_API_KEY`, then restart. Do not commit `.env`. The CLI binds to loopback, no public share. It builds the in-memory Qdrant index once on startup; changes require restarting. Neither interface performs financial transactions or accesses accounts. Questions are independent; displayed chat history is not conversational memory.

## Verify the project

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest -q
$env:RUN_MODEL_TEST="1"
.venv\Scripts\python.exe -m pytest -q tests/test_integration.py -k actual_minilm
Remove-Item Env:RUN_MODEL_TEST
```

For Docling, install `.[docling,dev]` and set `RUN_DOCLING_TEST=1` for the corresponding integration test. For actual generation use the instructor notebook's opt-in mode. The candidate dependencies are not a tested lockfile; no successful full integration is claimed. See `reports/qa/STATUS.md`.

## Level 2: improve application quality

Complete Level 1 first and inspect its actual outputs. Open the instructor notebooks with the same repository ZIP in a fresh runtime (recommended to avoid dependency conflicts).

| Notebook | Default | Optional | Output |
|---|---|---|---|
| `02_improve_rag.ipynb` | Real dense, sparse and hybrid comparison; installs `[hybrid]` | Select a mode for Gradio construction | `retrieval_comparison.json` |
| `03_evaluate_rag.ipynb` | Dense retrieval and Ragas ID metrics; installs `[evaluation]` | `MODE="hybrid"`, `RUN_LIVE`, `RUN_JUDGE`, `RUN_TRACE` | `quality_retrieval.json`, `quality_diagnostics.json` |

Reports are written in `reports/evaluation/`. They contain real measurements only after execution. Q10 has no reference evidence, so its retrieval metrics are null. Empty retrieved sets have undefined ID precision. The ten questions are development data, not a held-out test set; Q09 requires two expected passages. Do not select a mode solely by raw similarity scores or by one question.

To try hybrid in the local frontend, install `python -m pip install -e ".[hybrid]"` in your virtual environment, set `RETRIEVAL_MODE=hybrid` in `.env`, then restart `python -m frontend.app`. Default dense needs no new extras. `sparse` uses the sparse view of the same dual-vector index. The chat remains retrieval-only unless explicitly enabled.

For semantic evaluation, choose an explicit compatible `LLM_MODEL` and `JUDGE_MODEL`, enable live and judge flags, and use `OPENROUTER_API_KEY` in Colab Secrets. The judge uses the public teaching data, one selected metric, one answered Q09 and up to six HTTP attempts. Fees may apply; budgets reset on rerun. Ragas 0.4.1 is a candidate pin, not a validated environment lock. Q10 abstention and citation membership are checked separately. Human review is required for factual support and completeness.

For cloud diagnostics, explicitly opt in with `RUN_TRACE=True` and `LANGSMITH_API_KEY` in Colab Secrets. Only the fixed public Q09 retrieval diagnostic is sent; LangSmith inputs, outputs and metadata are masked. Error data and run labels can still be exposed. Verify trace arrival in the `rag-workshop-public` project; a submitted status does not certify ingestion. No frontend request is automatically traced.

Optional tests after installing `.[hybrid,evaluation,dev]`: run `python -m pytest -q`; opt in with `RUN_HYBRID_TEST=1` for the real Qdrant/BM25 integration (fake dense embedding, not a semantic benchmark). Run the instructor notebooks to measure actual MiniLM performance. Do not publish private corpus or credentials.
