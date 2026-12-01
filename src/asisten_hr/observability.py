"""Minimal local diagnostics and explicit, public-corpus-only LangSmith exercise."""
from time import perf_counter
from .evaluation import evidence_metrics
from .retrieval import retrieve


def observe_request(rag, item):
    """Record only safe diagnostic fields. Errors are not abstentions."""
    start = perf_counter()
    try:
        result = rag(item["question"])
        ids = [d.metadata["chunk_id"] for d in result["evidence"]]
        return result, {"id": item["id"], "execution": "ok", "response_status": result["status"],
                        "retrieved_ids": ids, **evidence_metrics(ids, item["expected_sections"]),
                        "elapsed_ms": (perf_counter() - start) * 1000}
    except Exception:
        return None, {"id": item["id"], "execution": "error", "response_status": None,
                      "elapsed_ms": (perf_counter() - start) * 1000}


def trace_public_retrieval(store, tokenizer, item, api_key, *, consent=False, k=3):
    """One explicit cloud retrieval diagnostic, never called by the Gradio callback."""
    if not consent:
        return {"status": "disabled"}
    if not api_key.strip() or item["id"] != "Q09" or item["question"] != "Apa perbedaan BI-FAST dan SLIK?" or set(item["expected_sections"]) != {"BI-02/faq_1", "OJK-01/function"}:
        raise ValueError("Use the fixed public Q09 exercise and a LangSmith API key.")
    from langsmith import Client, traceable, tracing_context

    # Sembunyikan masukan, keluaran, dan metadata saat mengirim trace latihan.
    client = Client(api_url="https://api.smith.langchain.com", api_key=api_key,
                    hide_inputs=True, hide_outputs=True, hide_metadata=True)

    @traceable(name="Retrieve evidence", run_type="retriever")
    def search():
        return retrieve(item["question"], store, tokenizer, k)

    @traceable(name="Inspect evidence coverage", run_type="chain")
    def inspect(documents):
        return evidence_metrics([d.metadata["chunk_id"] for d in documents], item["expected_sections"])

    @traceable(name="Financial RAG workshop retrieval diagnostic", run_type="chain")
    def diagnostic():
        return inspect(search())

    try:
        with tracing_context(enabled=True, client=client, project_name="rag-workshop-public"):
            metrics = diagnostic()
        return {"status": "submitted_unverified", "metrics": metrics}
    finally:
        client.flush()
