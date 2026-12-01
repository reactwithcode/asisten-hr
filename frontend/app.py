"""Local UI; run `python -m frontend.app` from the repository root."""
import os
import html
import re
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

# Gradio is a framework for building web-based user interfaces for machine learning models and data science workflows. It allows users to create interactive demos and applications with minimal code, making it easy to showcase and test models in a user-friendly way.

def safe_text(text):
    """Display untrusted generated text as literal text, not links or markup."""
    return re.sub(r"([\\`*_{}\[\]()#+.!|~-])", r"\\\1", html.escape(str(text)))


def render_result(result, evidence_label="Retrieved evidence (curated teaching passages)", *,
                  compact_sources=False):
    """Format jawaban Gradio dan pisahkan sitasi dari semua kutipan hasil pencarian."""
    if result["mode"] == "local_statistics":
        return safe_text(result["answer"])
    if result["mode"] == "retrieval_only":
        lines = ["**Retrieval only — no AI answer generated.**"]
    elif compact_sources:
        lines = [safe_text(result["answer"])]
        sources = dict.fromkeys(c["source_url"] for c in result["citations"])
        if sources:
            lines.append("**Sumber jawaban**\n\n" + "\n".join(f"- {safe_text(source)}" for source in sources))
    else:
        lines = [f"**Status: {result['status']}**\n\n" + safe_text(result["answer"])]
        if result["citations"]:
            lines.append("**Cited passages:** " + ", ".join(safe_text(c["chunk_id"]) for c in result["citations"]))
    # Hasil pencarian juga memuat kutipan yang tidak dipakai untuk mendukung jawaban.
    evidence_lines = []
    for doc in result["evidence"]:
        m = doc.metadata
        evidence_lines.append(f"- **{safe_text(m['chunk_id'])} · {safe_text(m['title'])}**\n  {safe_text(doc.page_content)}")
        url = m["source_url"]
        parsed = urlsplit(url)
        if parsed.scheme == "https" and parsed.hostname in {"www.bi.go.id", "bi.go.id", "www.ojk.go.id", "ojk.go.id"} and not any(c in url for c in "()<> \n\r"):
            evidence_lines.append(f"  [Publisher source]({url})")
        else:
            label = "Halaman sumber" if compact_sources else "Publisher source"
            evidence_lines.append(f"  {label}: " + safe_text(url))
    if compact_sources:
        if evidence_lines:
            evidence = "\n\n".join(evidence_lines)
            lines.append(f"<details><summary>{html.escape(evidence_label)}</summary>\n\n{evidence}\n\n</details>")
    else:
        lines.append(f"**{evidence_label}**")
        lines.extend(evidence_lines or ["No passages returned."])
    return "\n\n".join(lines)


def build_app(rag, questions, live=False, retrieval_mode="dense", *,
              title="Workshop RAG Finansial", description=None,
              evidence_label="Retrieved evidence (curated teaching passages)",
              insufficient_message=None, format_error=None, examples=None, compact_sources=False):
    """Terima fungsi tanya jawab agar tampilan bisa diuji dengan jawaban contoh."""
    import gradio as gr

    def chat(message, history):
        try:
            result = rag(message)
            if insufficient_message and result["mode"] == "live" and result["status"] == "insufficient_evidence":
                return insufficient_message
            return render_result(result, evidence_label, compact_sources=compact_sources)
        except Exception as error:
            if format_error:
                return format_error(error)
            return "Request could not be completed. Check input length, model configuration, connectivity or call budget. No answer was generated."

    if description is None:
        description = ("Live RAG — public teaching corpus" if live else "Retrieval only — no model answers") + f" · {retrieval_mode.title()} retrieval"
    if examples is None and questions:
        examples = [questions[i]["question"] for i in (0, 8, 9)]
    return gr.ChatInterface(fn=chat, title=title, description=description, examples=examples,
        cache_examples=False,
        run_examples_on_click=False, flagging_mode="never", save_history=False, concurrency_limit=1)


def main():
    from dotenv import load_dotenv
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env", override=False)
    # Disable optional tracing and analytics before importing AI libraries.
    os.environ.update(LANGSMITH_TRACING="false", LANGCHAIN_TRACING_V2="false",
                      GRADIO_ANALYTICS_ENABLED="False", HF_HUB_DISABLE_TELEMETRY="1")
    from asisten_hr.ingestion import read_corpus, read_questions, baseline_documents
    from asisten_hr.embeddings import get_tokenizer, get_embeddings
    from asisten_hr.vector_store import create_vector_store, index_documents, get_sparse_embeddings, create_hybrid_store, retrieval_views
    from asisten_hr.generation import build_chain, make_generator
    from asisten_hr.pipeline import ask

    live = os.getenv("RUN_LIVE", "false").lower() == "true"
    generate = None
    if live:
        model_id = os.getenv("LLM_MODEL", "")
        key = os.getenv("OPENROUTER_API_KEY", "")
        if not model_id.strip() or not key.strip():
            raise ValueError("Live mode needs LLM_MODEL and OPENROUTER_API_KEY in .env.")
        generate = make_generator(build_chain(model_id, key))
    docs = baseline_documents(read_corpus(root / "data/baseline/documents.json"))
    questions = read_questions(root / "data/evaluation/regression.jsonl")
    tokenizer = get_tokenizer()
    embeddings = get_embeddings()
    mode = os.getenv("RETRIEVAL_MODE", "dense").strip().lower()
    if mode not in {"dense", "sparse", "hybrid"}:
        raise ValueError("RETRIEVAL_MODE must be dense, sparse or hybrid.")
    sparse = get_sparse_embeddings() if mode != "dense" else None
    store = create_vector_store(embeddings) if mode == "dense" else create_hybrid_store(embeddings, sparse)
    try:
        index_documents(store, docs, tokenizer)
        selected = store if mode == "dense" else retrieval_views(store, embeddings, sparse)[mode]
        rag = partial(ask, store=selected, tokenizer=tokenizer, generate=generate)
        demo = build_app(rag, questions, live=live, retrieval_mode=mode)
        demo.launch(server_name="127.0.0.1", share=False, show_error=False)
    finally:
        store.client.close()


if __name__ == "__main__":
    main()
