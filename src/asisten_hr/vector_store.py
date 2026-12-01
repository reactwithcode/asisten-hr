"""Qdrant collections for local exercises and the HR chatbot."""
from hashlib import sha256
from urllib.parse import urlsplit
from uuid import NAMESPACE_URL, uuid5
from .embeddings import DIMENSIONS, MODEL_NAME, check_tokens


# collection adalah table di database qdrant, untuk menyimpan vektor embedding dari dokumen yang diindeks. Koleksi ini bersifat sementara dan akan hilang saat proses Python berhenti. #table similar with dbms
# ini collection local, kita bisa buat di qdrant cloud, tapi untuk latihan ini kita buat di memori lokal. Koleksi ini digunakan untuk menyimpan representasi vektor dari teks yang di-embedding ke dalam koleksi Qdrant. Koleksi ini dapat digunakan untuk pencarian semantik dan pengambilan informasi berdasarkan kesamaan vektor. Koleksi ini bersifat sementara dan akan hilang saat proses Python berhenti.
COLLECTION = "rag_workshop"

# 8. Vector store: untuk membuat koleksi latihan di memori yang hilang saat proses Python berhenti. Menyimpan representasi vektor dari teks yang di-embedding ke dalam koleksi Qdrant. Koleksi ini dapat digunakan untuk pencarian semantik dan pengambilan informasi berdasarkan kesamaan vektor. Koleksi ini bersifat sementara dan akan hilang saat proses Python berhenti.

# Fungsi untuk membuat koleksi vektor atau table dan tipe datanya
def create_vector_store(embeddings):
    """Buat koleksi latihan di memori yang hilang saat proses Python berhenti."""
    from qdrant_client import QdrantClient, models
    from langchain_qdrant import QdrantVectorStore

    client = QdrantClient(":memory:")
    # Buat koleksi Qdrant dengan nama COLLECTION dan konfigurasi vektor yang sesuai dengan dimensi embedding. Koleksi ini menggunakan jarak kosinus (cosine distance) untuk mengukur kesamaan antara vektor-vektor embedding. 
    client.create_collection(collection_name=COLLECTION, vectors_config=models.VectorParams(
        size=DIMENSIONS, distance=models.Distance.COSINE)) # similiarity search menggunakan cosine distance
    return QdrantVectorStore(client=client, collection_name=COLLECTION, embedding=embeddings)


# 9. Upload local koleksi ke Qdrant Cloud: untuk menyiapkan koleksi Qdrant Cloud untuk korpus HR. 
def create_hr_vector_store(host, api_key, embeddings, documents):
    """Siapkan koleksi Qdrant Cloud untuk korpus HR. Pemanggil menutup client."""
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient, models
    from qdrant_client.http.exceptions import UnexpectedResponse

    host = host.strip().rstrip("/")
    if host and "://" not in host:
        host = "https://" + host
    parsed = urlsplit(host)
    # Pastikan API key hanya dikirim ke endpoint HTTPS Qdrant Cloud.
    if (parsed.scheme != "https" or not parsed.hostname
            or not parsed.hostname.endswith(".cloud.qdrant.io")
            or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
        raise ValueError("QDRANT_HOST harus berupa endpoint HTTPS Qdrant Cloud.")

    # Nama model embedding dan isi kutipan menentukan koleksi yang digunakan.
    digest = sha256(MODEL_NAME.encode())
    for document in documents:
        digest.update(document.model_dump_json().encode())
    collection = "hr_policy_" + digest.hexdigest()
    client = QdrantClient(url=host, api_key=api_key, timeout=15)
    try:
        if not client.collection_exists(collection):
            try:
                client.create_collection(collection, models.VectorParams(
                    size=DIMENSIONS, distance=models.Distance.COSINE))
            except UnexpectedResponse:
                if not client.collection_exists(collection):
                    raise
        return QdrantVectorStore(client=client, collection_name=collection, embedding=embeddings)
    except Exception:
        client.close()
        raise

# 10. Indexing. untuk membuat primary key (index)
def index_documents(store, documents, tokenizer, *, reuse_complete=False):
    """Indeks kutipan dengan ID stabil. Pakai ulang hanya koleksi yang namanya terikat ke isi korpus."""
    if not documents:
        raise ValueError("No documents to index.")
    ids = [d.metadata["chunk_id"] for d in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate passage IDs.")
    for document in documents:
        check_tokens(document.page_content, tokenizer)
    collection = getattr(store, "collection_name", COLLECTION)
    if reuse_complete and store.client.count(collection_name=collection, exact=True).count == len(documents):
        return len(documents)
    # Ubah ID kutipan menjadi UUID yang sama setiap kali agar pengindeksan ulang tidak menduplikasi data.
    point_ids = [str(uuid5(NAMESPACE_URL, passage_id)) for passage_id in ids]
    store.add_documents(documents, ids=point_ids)
    count = store.client.count(collection_name=collection, exact=True).count
    if count != len(documents):
        raise ValueError("Unexpected index size; create a fresh collection for a changed corpus.")
    return count


SPARSE_MODEL = "Qdrant/bm25"
HYBRID_COLLECTION = "rag_workshop_hybrid"

# keyword search
def get_sparse_embeddings():
    from langchain_qdrant import FastEmbedSparse

    # algoritma pencarian berbasis kata kunci
    return FastEmbedSparse(model_name=SPARSE_MODEL)


def create_hybrid_store(embeddings, sparse_embeddings):
    """One point per passage, two named vector fields; Qdrant handles fusion."""
    from qdrant_client import QdrantClient, models
    from langchain_qdrant import QdrantVectorStore, RetrievalMode

    client = QdrantClient(":memory:")
    try:
        client.create_collection(
            collection_name=HYBRID_COLLECTION,
            vectors_config={"dense": models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE)},
            sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        return QdrantVectorStore(
            client=client, collection_name=HYBRID_COLLECTION,
            embedding=embeddings, sparse_embedding=sparse_embeddings,
            # dense + sparse = hybrid
            retrieval_mode=RetrievalMode.HYBRID, vector_name="dense", sparse_vector_name="sparse",
        )
    except Exception:
        client.close()
        raise


def retrieval_views(hybrid_store, embeddings, sparse_embeddings):
    """Compare all modes over exactly the same indexed points. Close the shared client once."""
    from langchain_qdrant import QdrantVectorStore, RetrievalMode

    shared = dict(client=hybrid_store.client, collection_name=HYBRID_COLLECTION,
                  vector_name="dense", sparse_vector_name="sparse")
    return {
        "dense": QdrantVectorStore(**shared, embedding=embeddings, retrieval_mode=RetrievalMode.DENSE),
        "sparse": QdrantVectorStore(**shared, sparse_embedding=sparse_embeddings, retrieval_mode=RetrievalMode.SPARSE),
        "hybrid": hybrid_store,
    }
