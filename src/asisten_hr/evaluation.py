"""Evaluate actual retrieval results and optional Ragas scores separately."""
import math
from statistics import mean
from time import perf_counter
from .retrieval import retrieve


# 16. Menilai hasil kerja RAG kita

def evidence_metrics(retrieved_ids, expected_ids):
    """Small application checks, not a replacement for Ragas semantic metrics."""
    if len(retrieved_ids) != len(set(retrieved_ids)):
        raise ValueError("Duplicate retrieved IDs.")
    if not expected_ids:
        # Pertanyaan yang tidak punya rujukan tidak disertakan dalam rata-rata kualitas pencarian.
        return {"hit": None, "precision": None, "coverage": None, "complete": None}
    found = len(set(retrieved_ids) & set(expected_ids))
    return {"hit": bool(found), "precision": found / len(retrieved_ids) if retrieved_ids else None,
            "coverage": found / len(set(expected_ids)), "complete": found == len(set(expected_ids))}


def benchmark(store, tokenizer, questions, documents, k=3):
    """Run the complete development set. Fail on invalid evidence, not on poor ranking."""
    known = {d.metadata["chunk_id"] for d in documents}
    if not questions or len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Expected unique evaluation questions.")
    rows = []
    for item in questions:
        expected = item["expected_sections"]
        if not set(expected) <= known or bool(expected) != item["answerable"]:
            raise ValueError("Invalid reference evidence.")
        start = perf_counter()
        hits = retrieve(item["question"], store, tokenizer, k)
        elapsed = (perf_counter() - start) * 1000
        ids = [d.metadata["chunk_id"] for d in hits]
        if len(ids) > k or not set(ids) <= known:
            raise ValueError("Unexpected retrieved evidence.")
        rows.append({"id": item["id"], "expected_ids": expected, "retrieved_ids": ids,
                     **evidence_metrics(ids, expected), "elapsed_ms": elapsed})
    return rows


def summarize(rows):
    """Ringkas hasil pencarian untuk pertanyaan yang memiliki rujukan."""
    eligible = [r for r in rows if r["coverage"] is not None]
    if not eligible:
        raise ValueError("No answerable questions.")
    precision = [r["precision"] for r in eligible if r["precision"] is not None]
    return {"answerable_count": len(eligible), "hit_rate": mean(r["hit"] for r in eligible),
            "mean_coverage": mean(r["coverage"] for r in eligible),
            "complete_rate": mean(r["complete"] for r in eligible),
            "mean_id_precision": mean(precision) if precision else None,
            "precision_count": len(precision)}


def checked_score(value, lower=0):
    value = float(value)
    if not math.isfinite(value) or not lower <= value <= 1:
        raise ValueError("Invalid evaluator score.")
    return value


async def ragas_id_scores(row):
    """Ragas 0.4.1 legacy ID metrics. Empty or unanswerable cases intentionally skipped."""
    if not row["expected_ids"] or not row["retrieved_ids"]:
        return {"id_precision": None, "id_recall": None, "status": "not_applicable"}
    from ragas import SingleTurnSample
    from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall

    sample = SingleTurnSample(retrieved_context_ids=row["retrieved_ids"],
                              reference_context_ids=row["expected_ids"])
    return {"id_precision": checked_score(await IDBasedContextPrecision().single_turn_ascore(sample)),
            "id_recall": checked_score(await IDBasedContextRecall().single_turn_ascore(sample)), "status": "scored"}


def answer_checks(item, result):
    """Check citation membership and expected response policy; human review is still required."""
    if result["mode"] != "live":
        return {"policy_pass": None, "citation_integrity": None, "human_review": "not_generated"}
    from .schemas import validate_answer
    output = {k: result[k] for k in ("status", "answer", "citation_ids")}
    validate_answer(output, result["evidence"])
    expected = set(item["expected_sections"])
    context_ids = {d.metadata["chunk_id"] for d in result["evidence"]}
    # This is a development-set policy, not the application's oracle at inference time.
    expected_status = "answered" if expected and expected <= context_ids else "insufficient_evidence"
    return {"policy_pass": output["status"] == expected_status, "citation_integrity": True,
            "human_review": "required", "expected_status": expected_status}


async def semantic_score(item, result, model_id, api_key, metric="faithfulness", max_requests=6):
    """One selected metric on one actual answer; bounded HTTP attempts, no cached/fake scores."""
    if metric not in {"faithfulness", "context_precision", "context_recall"}:
        raise ValueError("Choose faithfulness, context_precision or context_recall.")
    if result["mode"] != "live" or result["status"] != "answered" or not item["answerable"] or not result["evidence"]:
        return {"metric": metric, "score": None, "status": "not_applicable"}
    if not model_id.strip() or not api_key.strip() or type(max_requests) is not int or not 1 <= max_requests <= 12:
        raise ValueError("Provide a judge model, API key and bounded request budget.")
    import httpx
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness, ContextPrecision, ContextRecall

    attempts = 0
    async def limit(request):
        nonlocal attempts
        if attempts >= max_requests:
            raise RuntimeError("Judge HTTP request budget reached.")
        attempts += 1

    async with httpx.AsyncClient(timeout=45, event_hooks={"request": [limit]}) as http:
        async with AsyncOpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1",
                               max_retries=0, timeout=45, http_client=http) as client:
            judge = llm_factory(model_id, client=client)
            inputs = {"user_input": item["question"], "retrieved_contexts": [d.page_content for d in result["evidence"]]}
            if metric == "faithfulness":
                scorer = Faithfulness(llm=judge)
                inputs["response"] = result["answer"]
            else:
                scorer = ContextPrecision(llm=judge) if metric == "context_precision" else ContextRecall(llm=judge)
                inputs["reference"] = item["reference"]
            score = await scorer.ascore(**inputs)
            return {"metric": metric, "score": checked_score(score.value), "status": "scored",
                    "judge_model": model_id, "http_attempts": attempts}
