"""Actual application guards; fixtures substitute only uninstalled AI components."""
from pathlib import Path
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock
import hashlib
import json
import nbformat
import pytest
from asisten_hr.ingestion import read_corpus, read_questions
from asisten_hr.embeddings import check_tokens
from asisten_hr.vector_store import index_documents
from asisten_hr.retrieval import retrieve_with_scores
from asisten_hr.generation import build_context, make_generator
from asisten_hr.schemas import validate_answer
from asisten_hr.pipeline import ask
from frontend.app import build_app, render_result

ROOT = Path(__file__).resolve().parents[1]
CORPUS = read_corpus(ROOT/'data/baseline/documents.json')
QUESTIONS = read_questions(ROOT/'data/evaluation/regression.jsonl')

def tokenizer(text, **kwargs):
    return {'input_ids': list(range(len(text.split()) + 2))}

@pytest.fixture
def doc():
    s = CORPUS[0]
    return SimpleNamespace(page_content=s['sections'][2]['text'], metadata={
        'chunk_id':'BI-01/payment_modes','title':s['title'],'source_url':s['url']})

@pytest.fixture
def store(doc):
    return SimpleNamespace(similarity_search_with_score=Mock(return_value=[(doc, .5)]))

def test_data_integrity():
    expected = {f"{s['id']}/{p['id']}" for s in CORPUS for p in s['sections']}
    assert len(CORPUS)==4 and len(expected)==12 and len(QUESTIONS)==10
    assert all(set(q['expected_sections']) <= expected for q in QUESTIONS)
    assert QUESTIONS[-1]['expected_sections']==[]

def test_notebook_pair():
    a,b = [nbformat.read(ROOT/f'notebooks/{role}/01_build_rag.ipynb',4) for role in ['instructor','student']]
    nbformat.validate(a); nbformat.validate(b)
    assert len(a.cells)==len(b.cells)
    exercises=[]
    for x,y in zip(a.cells,b.cells):
        assert x.id==y.id
        if x.cell_type=='code':
            compile(x.source,x.id,'exec'); compile(y.source,y.id,'exec')
        if 'practice' in x.metadata.get('tags',[]):
            exercises.append(x.metadata['tags'][1])
            assert all(not line.strip() or line.strip().startswith('#') for line in y.source.splitlines())
        else: assert x.source==y.source
    assert exercises==[f'B{i:02}' for i in range(1,13)]

def test_token_guard():
    check_tokens('word '*126,tokenizer)
    with pytest.raises(ValueError): check_tokens('word '*127,tokenizer)

@pytest.mark.parametrize('question,k',[('',3),(' '*10,3),('x'*1001,3),('q',0),('q',13),('q',True),('q',2.5)])
def test_invalid_retrieval(store,question,k):
    with pytest.raises(ValueError): retrieve_with_scores(question,store,tokenizer,k)
    store.similarity_search_with_score.assert_not_called()

def test_retrieval_only(store):
    result=ask('Apa itu QRIS?',store,tokenizer)
    assert result['mode']=='retrieval_only' and result['status']=='not_generated' and 'answer' not in result
    assert 'no AI answer generated' in render_result(result)
    store.similarity_search_with_score.assert_called_once_with('Apa itu QRIS?',k=3)

@pytest.mark.parametrize('status,text,ids',[
    ('answered','x',[]),('answered','x',['unknown']),('answered','x',['BI-01/payment_modes']*2),
    ('insufficient_evidence','x',['BI-01/payment_modes']),('answered','   ',['BI-01/payment_modes'])])
def test_bad_citations(doc,status,text,ids):
    with pytest.raises(ValueError): validate_answer({'status':status,'answer':text,'citation_ids':ids},[doc])

def test_generation_budget_and_ui_escaping(store,doc):
    chain=SimpleNamespace(invoke=Mock(return_value={'status':'answered','answer':'[unsafe](https://example.org)','citation_ids':['BI-01/payment_modes']}))
    generate=make_generator(chain,max_calls=1)
    result=ask('question',store,tokenizer,generate)
    assert result['citations']==[doc.metadata]
    assert json.loads(chain.invoke.call_args.args[0]['context'])[0]['chunk_id']=='BI-01/payment_modes'
    assert '\\[' in render_result(result)
    with pytest.raises(RuntimeError): ask('question',store,tokenizer,generate)
    assert chain.invoke.call_count==1

def test_failed_inference_no_fallback(store):
    chain=SimpleNamespace(invoke=Mock(side_effect=TimeoutError))
    generate=make_generator(chain,max_calls=1)
    with pytest.raises(TimeoutError): ask('question',store,tokenizer,generate)
    with pytest.raises(RuntimeError): ask('question',store,tokenizer,generate)
    assert chain.invoke.call_count==1

def test_empty_evidence(store):
    store.similarity_search_with_score.return_value=[]
    generate=Mock()
    assert ask('question',store,tokenizer,generate)['status']=='insufficient_evidence'
    generate.assert_not_called()

def test_stable_index_ids(doc):
    store=SimpleNamespace(add_documents=Mock(),client=SimpleNamespace(count=Mock(return_value=SimpleNamespace(count=1))))
    assert index_documents(store,[doc],tokenizer)==1
    first=store.add_documents.call_args.kwargs['ids']
    assert index_documents(store,[doc],tokenizer)==1
    assert store.add_documents.call_args.kwargs['ids']==first
    with pytest.raises(ValueError): index_documents(store,[doc,doc],tokenizer)


def test_index_reuses_complete_collection_and_repairs_partial_collection(doc):
    count = Mock(side_effect=[
        SimpleNamespace(count=1), SimpleNamespace(count=0), SimpleNamespace(count=1),
    ])
    store = SimpleNamespace(collection_name="hr_test", add_documents=Mock(), client=SimpleNamespace(count=count))

    assert index_documents(store, [doc], tokenizer, reuse_complete=True) == 1
    store.add_documents.assert_not_called()

    assert index_documents(store, [doc], tokenizer, reuse_complete=True) == 1
    store.add_documents.assert_called_once()
    assert count.call_count == 3
    count.assert_called_with(collection_name="hr_test", exact=True)


def test_real_gradio_callback(store):
    import gradio as gr
    rag=partial(ask,store=store,tokenizer=tokenizer)
    demo=build_app(rag,QUESTIONS)
    try:
        assert isinstance(demo,gr.ChatInterface)
        assert 'BI\\-01/payment\\_modes' in demo.fn('question',[])
        assert 'No answer was generated' in demo.fn('',[])
    finally: demo.close()
