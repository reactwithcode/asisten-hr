"""The response contract and evidence-ID validation."""
from typing import Literal
from pydantic import BaseModel, ConfigDict

# 13. bentuk response yang diharapkan dari LLM adalah JSON dengan field status, answer, dan citation_ids. Field status menunjukkan apakah jawaban diberikan atau bukti tidak cukup. Field answer berisi jawaban yang dihasilkan oleh LLM. Field citation_ids berisi daftar ID kutipan yang mendukung jawaban.
class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citation_ids: list[str] # referensi ke chunk_id dari dokumen yang diambil dari vector store. citation_ids harus unik dan sesuai dengan ID kutipan yang ada dalam dokumen yang diberikan.

# 14. Fungsi untuk memvalidasi jawaban dan ID sitasi terhadap kutipan pada permintaan ini. Fungsi ini memeriksa apakah jawaban tidak kosong, apakah jumlah ID sitasi sesuai dengan jumlah uniknya, dan apakah semua ID sitasi ada dalam dokumen yang diberikan. Jika valid, fungsi ini mengembalikan jawaban yang divalidasi beserta informasi sumber dari metadata indeks.
def validate_answer(output, documents):
    """Periksa bentuk jawaban dan ID sitasi terhadap kutipan pada permintaan ini."""
    result = Answer.model_validate(output)
    allowed = {d.metadata["chunk_id"]: d for d in documents}
    ids = result.citation_ids
    if not result.answer.strip() or len(ids) != len(set(ids)) or not set(ids) <= set(allowed):
        raise ValueError("Invalid answer or citation IDs.")
    if (result.status == "answered") != bool(ids):
        raise ValueError("Answer status and citations are inconsistent.")
    # Ambil informasi sumber dari metadata indeks. Pemeriksaan ID belum menilai isi jawaban.
    return {**result.model_dump(), "citations": [dict(allowed[i].metadata) for i in ids]}
