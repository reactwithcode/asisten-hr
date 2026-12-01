"""Check application-level evaluation, safety guards, and notebook alignment."""
import ast
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import nbformat
import pytest
from asisten_hr.ingestion import read_corpus, read_questions
from asisten_hr.evaluation import (evidence_metrics, benchmark, summarize, checked_score,
                                  ragas_id_scores, answer_checks, semantic_score)
from asisten_hr.observability import observe_request, trace_public_retrieval
from asisten_hr.vector_store import index_documents
from asisten_hr.pipeline import ask
from frontend.app import build_app

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = read_questions(ROOT / 'data/evaluation/regression.jsonl')
DOCS = [SimpleNamespace(page_content=p['text'], metadata={'chunk_id': f"{s['id']}/{p['id']}", 'title':s['title'],'source_url':s['url']})
        for s in read_corpus(ROOT/'data/baseline/documents.json') for p in s['sections']]
BY_ID = {d.metadata['chunk_id']:d for d in DOCS}
Q09, Q10 = QUESTIONS[-2:]

def tok(text, **kw): return {'input_ids':[1,2]}

def fake_store(ids):
    return SimpleNamespace(similarity_search_with_score=Mock(return_value=[(BY_ID[i], .4) for i in ids]))

@pytest.mark.parametrize('ids,coverage,precision,complete', [
    ([],0,None,False),(['BI-02/faq_1'],.5,1,False),
    (['BI-02/faq_1','OJK-01/function','BI-01/definition'],1,2/3,True)])
def test_evidence_metrics(ids,coverage,precision,complete):
    row=evidence_metrics(ids,Q09['expected_sections'])
    assert (row['coverage'],row['precision'],row['complete'])==(coverage,precision,complete)

def test_unanswerable():
    assert all(v is None for v in evidence_metrics(['BI-02/faq_1'],[]) .values())

def test_benchmark_and_denominators():
    s=fake_store(['BI-02/faq_1','OJK-01/function'])
    rows=benchmark(s,tok,QUESTIONS,DOCS)
    assert len(rows)==10 and s.similarity_search_with_score.call_count==10
    assert rows[-2]['complete'] and rows[-1]['coverage'] is None
    summary=summarize(rows)
    assert summary['answerable_count']==9 and summary['precision_count']==9
    assert summary['hit_rate']==pytest.approx(2/9)
    assert summary['mean_coverage']==pytest.approx(2/9)
    json.dumps(rows,allow_nan=False)

def test_empty_sparse_benchmark():
    rows=benchmark(fake_store([]),tok,QUESTIONS,DOCS)
    assert summarize(rows)['mean_coverage']==0 and summarize(rows)['mean_id_precision'] is None
    assert rows[-1]['hit'] is None

@pytest.mark.parametrize('ids',[['BI-02/faq_1']*2,['unknown']])
def test_benchmark_rejects_invalid_ids(ids):
    s=SimpleNamespace(similarity_search_with_score=Mock(return_value=[(SimpleNamespace(metadata={'chunk_id':i}),.4) for i in ids]))
    with pytest.raises(ValueError): benchmark(s,tok,QUESTIONS,DOCS)

@pytest.mark.parametrize('value',[float('nan'),float('inf'),-0.1,1.1])
def test_invalid_scores(value):
    with pytest.raises(ValueError): checked_score(value)

def test_ragas_skip_without_sdk():
    row={'expected_ids':Q09['expected_sections'],'retrieved_ids':[]}
    assert asyncio.run(ragas_id_scores(row))['status']=='not_applicable'
    assert asyncio.run(ragas_id_scores({'expected_ids':[],'retrieved_ids':['BI-02/faq_1']}))['id_recall'] is None

def test_judge_skip_without_sdk():
    result=ask(Q09['question'],fake_store(Q09['expected_sections']),tok)
    assert asyncio.run(semantic_score(Q09,result,'',''))['status']=='not_applicable'
    assert answer_checks(Q09,result)['policy_pass'] is None

def test_answer_policy_distinguishes_valid_citations_from_quality():
    result=ask(Q09['question'],fake_store(['BI-02/faq_1']),tok,
               lambda q,d:{'status':'answered','answer':'A partial answer','citation_ids':['BI-02/faq_1']})
    checks=answer_checks(Q09,result)
    assert checks['citation_integrity'] is True and checks['policy_pass'] is False
    assert checks['human_review']=='required'

def test_abstention_policy():
    result=ask(Q10['question'],fake_store(['BI-02/faq_1']),tok,
               lambda q,d:{'status':'insufficient_evidence','answer':'Tidak tersedia.','citation_ids':[]})
    assert answer_checks(Q10,result)['policy_pass'] is True

def test_observation_redacts_errors_and_never_abstains_on_timeout():
    result,event=observe_request(Mock(side_effect=TimeoutError('PRIVATE_KEY secret')),Q09)
    assert result is None and event['execution']=='error' and event['response_status'] is None
    assert 'PRIVATE_KEY' not in json.dumps(event)

def test_observation_actual_result_shape():
    result,event=observe_request(lambda q:ask(q,fake_store(Q09['expected_sections']),tok),Q09)
    assert event['complete'] and event['execution']=='ok' and event['response_status']=='not_generated'
    assert 'answer' not in event

def test_trace_disabled_and_rejects_other_question():
    assert trace_public_retrieval(None,None,Q09,'')['status']=='disabled'
    with pytest.raises(ValueError): trace_public_retrieval(None,None,Q10,'x',consent=True)

def test_hybrid_collection_name_used_for_count():
    s=SimpleNamespace(collection_name='rag_workshop_hybrid',add_documents=Mock(),client=SimpleNamespace(count=Mock(return_value=SimpleNamespace(count=1))))
    assert index_documents(s,[DOCS[0]],tok)==1
    s.client.count.assert_called_once_with(collection_name='rag_workshop_hybrid',exact=True)

@pytest.mark.parametrize('filename,prefix', [('02_improve_rag.ipynb','I'),('03_evaluate_rag.ipynb','E')])
def test_level2_notebooks(filename,prefix):
    a,b=[nbformat.read(ROOT/f'notebooks/{role}/{filename}',4) for role in ('instructor','student')]
    nbformat.validate(a);nbformat.validate(b)
    assert len(a.cells)==len(b.cells)
    tags=[]
    for x,y in zip(a.cells,b.cells):
        assert x.id==y.id
        if x.cell_type=='code':
            compile(x.source,x.id,'exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
            compile(y.source,y.id,'exec',flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        if 'practice' in x.metadata.get('tags',[]):
            tags.append(x.metadata.tags[1]);assert y.source.startswith('# ') and len(y.source.splitlines())==1
        else: assert x.source==y.source
    assert tags==[f'{prefix}{i:02}' for i in range(1,6)]

def test_hybrid_ui_label():
    demo=build_app(lambda q:ask(q,fake_store(Q09['expected_sections']),tok),QUESTIONS,retrieval_mode='hybrid')
    try: assert 'Hybrid retrieval' in demo.description and 'no AI answer generated' in demo.fn('Q09',[])
    finally: demo.close()
