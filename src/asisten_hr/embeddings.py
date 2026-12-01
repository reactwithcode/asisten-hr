"""One embedding configuration for documents and questions."""
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" # metode transformer untuk embedding dengan model word2vec, doc2vec, fasttext, GloVe, BERT, RoBERTa, GPT-3, etc.
MAX_TOKENS = 128 # unit terkecil dari tulisan atau character.
DIMENSIONS = 384 # hasil embedding dari model embedding yang digunakan. Dimensi ini menentukan ukuran vektor representasi teks yang dihasilkan oleh model embedding. Dimensi yang lebih tinggi dapat menangkap lebih banyak informasi semantik, tetapi juga memerlukan lebih banyak sumber daya komputasi dan penyimpanan. Dimensi 384 adalah ukuran vektor yang dihasilkan oleh model embedding "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" yang digunakan dalam konfigurasi ini.


# 6. Embedding: untuk mendapatkan representasi vektor dari teks menggunakan model embedding. Fungsi ini mengembalikan objek HuggingFaceEmbeddings yang dikonfigurasi dengan nama model embedding, perangkat (CPU), dan opsi normalisasi embedding. Objek ini dapat digunakan untuk menghasilkan embedding dari teks yang diberikan. dengan metode transformers dari HuggingFace. Embedding ini dapat digunakan untuk berbagai tugas NLP, seperti pencarian semantik, pengelompokan dokumen, dan pemrosesan bahasa alami lainnya. kalau embedding yg bagus, similiaritas teks akan lebih akurat. kalau embedding yg jelek, similaritas teks akan kurang akurat.

# tokenisasi: untuk memecah teks menjadi token yang lebih kecil, yang dapat diproses oleh model embedding. 
def get_tokenizer():
    """Gunakan tokenizer model embedding untuk mengukur panjang masukan."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_NAME)

def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"}, encode_kwargs={"normalize_embeddings": True})

# 7. untuk memastikan bahwa teks yang diberikan tidak melebihi batas token model embedding. Fungsi ini menggunakan tokenizer untuk menghitung jumlah token dalam teks dan membandingkannya dengan batas maksimum token. Jika jumlah token melebihi batas, fungsi ini akan menghasilkan ValueError dengan pesan yang sesuai. MAX_TOKENS 128 adalah batas maksimum token yang diizinkan untuk teks yang akan di-embedding. Jika teks melebihi batas ini, maka akan ditolak agar tidak terjadi pemotongan teks secara diam-diam. kalau kurang dari batas, maka teks akan diterima dan diproses untuk di-embedding. misal 100 character = 100 token, 200 character = 200 token, dst. 
def token_count(text, tokenizer):
    return len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])


def check_tokens(text, tokenizer):
    """Tolak teks yang melampaui batas model agar teks tidak terpotong diam-diam."""
    if token_count(text, tokenizer) > MAX_TOKENS:
        raise ValueError("Input exceeds the embedding token budget; shorten the question or revise the corpus.")
