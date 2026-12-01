"""The response contract and evidence-ID validation."""
from typing import Literal
from pydantic import BaseModel, ConfigDict


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citation_ids: list[str]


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
