"""The same question-answering workflow is used by notebooks and Gradio."""
from .retrieval import retrieve
from .schemas import Answer, validate_answer

# 15. pipeline untuk validasi/testing yang sudah kita buat sudah buat proper atau belum. kalau belum kita deliver.
def ask(question, store, tokenizer, generate=None, k=3):
    """Cari bukti terlebih dahulu, lalu buat dan validasi jawaban jika generasi aktif."""
    documents = retrieve(question, store, tokenizer, k)
    if generate is None:
        return {"mode": "retrieval_only", "status": "not_generated", "evidence": documents}
    if not documents:
        # Tanpa hasil pencarian, aplikasi bisa menyatakan bukti kurang tanpa panggilan model.
        output = Answer(status="insufficient_evidence", answer="Tidak ada bukti.", citation_ids=[])
    else:
        # chaining ingestion + LLM generation + validation 
        output = generate(question.strip(), documents)
    return {"mode": "live", **validate_answer(output, documents), "evidence": documents}
