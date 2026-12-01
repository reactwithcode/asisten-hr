"""Prepare text and metadata before building the vector index."""
import json
from pathlib import Path


def read_corpus(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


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


def load_documents(path):
    """Optional Docling exercise: extract a local teaching PDF or HTML file."""
    from langchain_docling.loader import DoclingLoader, ExportType

    path = Path(path)
    if not path.is_file() or path.suffix.lower() not in {".pdf", ".html", ".htm"}:
        raise ValueError("Provide an existing local PDF or HTML file.")
    documents = DoclingLoader(file_path=str(path.resolve()), export_type=ExportType.MARKDOWN).load()
    if not documents or not any(d.page_content.strip() for d in documents):
        raise ValueError("No document text extracted.")
    return documents


def split_documents(documents, tokenizer, chunk_size=96, chunk_overlap=16):
    """Use the model tokenizer to measure chunks; final input limits are checked separately."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Overlap must be smaller than chunk size.")
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)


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
