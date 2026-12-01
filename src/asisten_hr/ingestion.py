"""Prepare text and metadata before building the vector index."""
import json
from pathlib import Path

# 3. untuk membaca file JSON yang berisi korpus (kumpulan dokumen) dan mengembalikannya sebagai struktur data Python (misalnya, daftar atau kamus). Fungsi ini menggunakan modul json untuk memuat konten file JSON dan mengembalikannya sebagai objek Python.
def read_corpus(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

# 4. untuk membaca file teks yang berisi pertanyaan (misalnya, pertanyaan-pertanyaan yang akan digunakan dalam sistem tanya jawab) dan mengembalikannya sebagai daftar pertanyaan. Fungsi ini membaca setiap baris dalam file teks, memuatnya sebagai objek JSON, dan mengembalikannya sebagai daftar.
def read_questions(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def baseline_documents(corpus):
    """Convert already-curated passages into LangChain Documents; do not split again."""
    from langchain_core.documents import Document

    return [Document(page_content=section["text"], metadata={
        "chunk_id": f"{source['id']}/{section['id']}",
        "title": source["title"], "source_url": source["url"],
        "source_type": "curated_paraphrase",
    }) for source in corpus for section in source["sections"]]

# 1. parsing local teaching PDF or HTML file is optional, but useful for testing the ingestion pipeline with your own content.
def load_documents(path):
    """Optional Docling exercise: extract a local teaching PDF or HTML file."""
    # injection with langchain-docling is optional, but useful for testing the ingestion pipeline with your own content.
    # loader will extract text and metadata from the file, then convert to LangChain Documents.
    from langchain_docling.loader import DoclingLoader, ExportType

    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in {".pdf", ".html", ".htm"}:
        raise ValueError("Provide an existing local PDF or HTML file.")
    documents = DoclingLoader(file_path=str(path.resolve()), export_type=ExportType.MARKDOWN).load()
    if not documents or not any(d.page_content.strip() for d in documents):
        raise ValueError("No document text extracted.")
    return documents

# 2. chunking: memecah data utuh menjadi kecil
# Proses ini bertujuan untuk membagi dokumen menjadi potongan-potongan yang lebih kecil agar lebih mudah dikelola dan diproses oleh model bahasa. Dengan memecah dokumen menjadi potongan-potongan yang lebih kecil, kita dapat meningkatkan efisiensi pemrosesan dan memungkinkan model untuk fokus pada konteks yang lebih spesifik dalam setiap potongan.
# chunk_size: ukuran potongan dokumen yang diinginkan (dalam jumlah token). chunk_size=96 berarti setiap potongan dokumen akan memiliki panjang sekitar 96 token. 
# chunk_overlap: jumlah token yang tumpang tindih antara potongan-potongan dokumen yang berurutan. Tumpang tindih ini membantu menjaga konteks dan kesinambungan informasi antara potongan-potongan yang berdekatan. overlap=16 berarti setiap potongan dokumen akan memiliki 16 token yang sama dengan potongan sebelumnya untuk menjaga konteks.
def split_documents(documents, tokenizer, chunk_size=96, chunk_overlap=16):
    """Use the model tokenizer to measure chunks; final input limits are checked separately."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")
    # Gunakan tokenizer untuk mengukur panjang token dan membagi dokumen menjadi potongan-potongan yang lebih kecil.
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)

# 5. mengekstrak dan membagi PDF HR sambil mempertahankan halaman sumber dari setiap kutipan. Fungsi ini membaca file PDF, mengekstrak teks dari setiap halaman, dan membuat objek Document untuk setiap halaman. Kemudian, dokumen-dokumen ini dibagi menjadi potongan-potongan yang lebih kecil menggunakan fungsi split_documents. 
def read_handbooks(paths, tokenizer):
    """Extract and split HR PDFs while preserving the source page of each passage."""
    from langchain_core.documents import Document
    from pypdf import PdfReader

    pages = []
    for path in paths:
        if path.suffix.lower() != ".pdf" or not path.is_file():
            raise ValueError(f"Input harus berupa PDF referensi HR yang tersedia: {path.name}")
        document_pages = []
        # Simpan nomor halaman sebelum memecah teks agar setiap kutipan tetap bisa dilacak.
        for number, page in enumerate(PdfReader(path).pages, 1):
            if text := page.extract_text().strip():
                # membuat objek Document untuk setiap halaman PDF yang memiliki teks yang dapat diekstrak. Metadata mencakup judul dokumen (nama file tanpa ekstensi) dan URL sumber yang mencakup nomor halaman.
                document_pages.append(Document(page_content=text, metadata={
                    "title": path.stem, "source_url": f"{path.stem}, halaman {number}",
                }))
        if not document_pages:
            raise ValueError(f"PDF tidak memiliki teks yang dapat diekstrak: {path.name}")
        pages.extend(document_pages)
    chunks = split_documents(pages, tokenizer)
    # Nomori setelah semua PDF digabung agar ID kutipan unik di seluruh koleksi.
    for number, chunk in enumerate(chunks, 1):
        chunk.metadata["chunk_id"] = f"hr/{number}"
    return chunks
