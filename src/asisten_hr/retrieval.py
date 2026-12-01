"""Retrieve evidence via Qdrant, not a custom search algorithm."""
from .embeddings import check_tokens


class QuestionInputError(ValueError):
    """The question is missing or exceeds the retrieval input budget."""

# 11. Retrieval untuk melakukan pencarian similiary dari vector store. Hasil Retrieved text chunck 1,2,3
# k=3 ambil 3 kutipan terdekat/teratas. Top-k retrieval: ambil k kutipan teratas yang paling relevan dengan pertanyaan. Misal k=3, maka akan diambil 3 kutipan teratas yang paling relevan dengan pertanyaan.
def retrieve_with_scores(question, store, tokenizer, k=3):
    """Ambil hingga k kutipan terdekat untuk pertanyaan yang lolos batas masukan."""
    question = question.strip()
    if not question or len(question) > 1000:
        raise QuestionInputError("Enter a nonempty question of at most 1,000 characters.")
    if type(k) is not int or not 1 <= k <= 12:
        raise ValueError("k must be an integer between 1 and 12.")
    try:
        check_tokens(question, tokenizer)
    except ValueError as error:
        raise QuestionInputError(str(error)) from error
    return store.similarity_search_with_score(question, k=k)


def retrieve(question, store, tokenizer, k=3):
    """Berikan kutipan ke alur tanya jawab. Skor tersedia lewat retrieve_with_scores."""
    return [document for document, _ in retrieve_with_scores(question, store, tokenizer, k)]
