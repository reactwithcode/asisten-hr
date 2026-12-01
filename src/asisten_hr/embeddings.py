"""One embedding configuration for documents and questions."""
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_TOKENS = 128
DIMENSIONS = 384


def get_tokenizer():
    """Gunakan tokenizer model embedding untuk mengukur panjang masukan."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_NAME)


def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})


def token_count(text, tokenizer):
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def check_tokens(text, tokenizer):
    """Tolak teks yang melampaui batas model agar teks tidak terpotong diam-diam."""
    if token_count(text, tokenizer) > MAX_TOKENS:
        raise ValueError("Input exceeds the embedding token budget; shorten the question or revise the corpus.")
