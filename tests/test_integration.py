"""Actual optional library integrations, never use fixture scores as model results."""
import os
from pathlib import Path
import pytest
from asisten_hr.ingestion import read_corpus, baseline_documents, load_documents, split_documents
from asisten_hr.embeddings import get_embeddings, get_tokenizer, DIMENSIONS
from asisten_hr.vector_store import create_vector_store, index_documents
from asisten_hr.pipeline import ask

ROOT=Path(__file__).resolve().parents[1]

def test_qdrant_real_library():
    pytest.importorskip('qdrant_client'); pytest.importorskip('langchain_qdrant')
    from langchain_core.embeddings import DeterministicFakeEmbedding
    # Real database + library; deterministic test embedding, NOT semantic performance.
    embedding=DeterministicFakeEmbedding(size=DIMENSIONS)
    docs=baseline_documents(read_corpus(ROOT/'data/baseline/documents.json'))
    tok=lambda text,**kw: {'input_ids':[1,2]}
    store=create_vector_store(embedding)
    try:
        assert index_documents(store,docs,tok)==12
        assert index_documents(store,docs,tok)==12
        assert len(ask('QRIS',store,tok)['evidence'])==3
    finally: store.client.close()

@pytest.mark.skipif(os.getenv('RUN_MODEL_TEST')!='1',reason='opt in to real model downloads')
def test_actual_minilm_and_qdrant():
    docs=baseline_documents(read_corpus(ROOT/'data/baseline/documents.json'))
    tok=get_tokenizer(); emb=get_embeddings(); assert len(emb.embed_query('QRIS'))==DIMENSIONS
    store=create_vector_store(emb)
    try:
        assert index_documents(store,docs,tok)==12
        assert len(ask('Apa itu QRIS?',store,tok)['evidence'])==3
    finally: store.client.close()

@pytest.mark.skipif(os.getenv('RUN_DOCLING_TEST')!='1',reason='opt in to Docling downloads')
def test_actual_docling():
    docs=load_documents(ROOT/'data/raw/teaching/qris.html')
    assert docs and split_documents(docs,get_tokenizer())


def test_ragas_id_library():
    pytest.importorskip('ragas')
    import asyncio
    from asisten_hr.evaluation import ragas_id_scores
    actual=asyncio.run(ragas_id_scores({'expected_ids':['a','b'],'retrieved_ids':['a','c']}))
    assert actual['id_recall']==pytest.approx(.5) and actual['id_precision']==pytest.approx(.5)


@pytest.mark.skipif(os.getenv('RUN_HYBRID_TEST')!='1',reason='opt in to FastEmbed model downloads')
def test_hybrid_real_library():
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from asisten_hr.vector_store import create_hybrid_store, get_sparse_embeddings, retrieval_views
    from asisten_hr.evaluation import benchmark
    from asisten_hr.ingestion import read_questions
    # Real Qdrant and BM25; fake dense vectors for integration only, not quality evidence.
    emb=DeterministicFakeEmbedding(size=DIMENSIONS); sparse=get_sparse_embeddings()
    docs=baseline_documents(read_corpus(ROOT/'data/baseline/documents.json'))
    questions=read_questions(ROOT/'data/evaluation/regression.jsonl')
    tok=lambda text,**kw:{'input_ids':[1,2]}
    store=create_hybrid_store(emb,sparse)
    try:
        assert index_documents(store,docs,tok)==12
        assert index_documents(store,docs,tok)==12
        for view in retrieval_views(store,emb,sparse).values():
            assert len(benchmark(view,tok,questions,docs))==10
    finally: store.client.close()
