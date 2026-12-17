from datetime import datetime, timezone

import numpy as np
import pytest

import sample_doc
from analysis import analyze_concepts, build_context
from learning import build_learning_path
from rag import chunk_pages
from rag_eval import (MetricsStore, aggregate_retrieval_metrics, build_document_eval_cases,
                      context_precision_at_k, evaluate_answer_relevance, evaluate_citations,
                      evaluate_context_relevance, evaluate_faithfulness, evaluate_rag_turn,
                      evaluate_retrieval_query, hit_rate_at_k, ndcg_at_k, parse_llm_judge,
                      precision_at_k, recall_at_k, reciprocal_rank, relevant_chunk_ids)


def _toy_embed(texts: list[str]) -> np.ndarray:
    vocab = [
        "overfitting", "memorizes", "training", "data", "general", "patterns",
        "regularization", "penalty", "loss", "function", "gradient", "descent",
        "quantum", "spindle", "resonance", "rocket",
    ]
    rows = []
    for t in texts:
        low = t.lower()
        vec = np.array([1.0 if w in low else 0.0 for w in vocab], dtype=np.float32)
        if vec.sum() == 0:
            vec[-1] = 1.0
        rows.append(vec)
    return np.vstack(rows)


def test_retrieval_metrics_exact_values():
    retrieved = [10, 20, 30, 40, 50]
    relevant = {20, 40}
    assert hit_rate_at_k(retrieved, relevant, 1) == 0.0
    assert hit_rate_at_k(retrieved, relevant, 2) == 1.0
    assert recall_at_k(retrieved, relevant, 5) == 1.0
    assert recall_at_k(retrieved, relevant, 2) == 0.5
    assert precision_at_k(retrieved, relevant, 4) == 0.5
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    # Relevant at ranks 2 and 4 -> Precision@2 = 1/2, Precision@4 = 2/4 -> AP = 0.5
    assert context_precision_at_k(retrieved, relevant, 5) == pytest.approx(0.5)
    # Perfect ordering yields NDCG = 1.0 and Context Precision = 1.0
    assert ndcg_at_k([20, 40, 10], relevant, 3) == pytest.approx(1.0)
    assert context_precision_at_k([20, 40, 10], relevant, 3) == pytest.approx(1.0)
    # Graded relevance rewards placing higher gain first
    graded = {1: 3.0, 2: 1.0}
    assert ndcg_at_k([1, 2], graded, 2) > ndcg_at_k([2, 1], graded, 2)


def test_aggregate_retrieval_metrics_and_latencies():
    rows = [
        evaluate_retrieval_query([1, 2, 3], {1}, k=3),
        evaluate_retrieval_query([2, 1, 3], {1}, k=3),
    ]
    agg = aggregate_retrieval_metrics(rows, latencies_ms=[10.0, 30.0], k=3)
    assert agg["queries"] == 2
    assert agg["hit_rate"] == 1.0
    assert agg["mrr"] == pytest.approx(0.75)
    assert agg["avg_latency_ms"] == pytest.approx(20.0)
    assert agg["p95_latency_ms"] == pytest.approx(30.0)


def test_evaluate_citations_detects_valid_and_hallucinated_labels():
    sources = [
        {"label": "p. 6", "text": "Overfitting is when a model memorizes the training data instead of learning general patterns."},
        {"label": "pp. 6–7", "text": "Regularization adds a penalty to the loss function to reduce overfitting."},
    ]
    good = (
        "Overfitting occurs when a model memorizes training data rather than general patterns [p. 6]. "
        "Regularization reduces overfitting by adding a loss penalty [pp. 6-7].\n\n"
        "📌 **Key terms:** overfitting, regularization"
    )
    res_good = evaluate_citations(good, sources, embed_fn=_toy_embed)
    assert res_good["citation_precision"] == 1.0
    assert res_good["citation_coverage"] == 1.0
    assert res_good["invalid_citations"] == []
    assert res_good["citation_support"] > 0.7

    # Also handles post-period citations ("...patterns. [p. 6]") commonly produced by small LLMs
    post_period = (
        "Overfitting occurs when a model memorizes training data. [p. 6] "
        "Regularization reduces overfitting with a loss penalty. [pp. 6–7]"
    )
    res_post = evaluate_citations(post_period, sources, embed_fn=_toy_embed)
    assert res_post["citation_precision"] == 1.0
    assert res_post["citation_coverage"] == 1.0

    bad = "Overfitting happens on quantum resonance drives [p. 99]. Regularization uses penalties [p. 6]."
    res_bad = evaluate_citations(bad, sources, embed_fn=_toy_embed)
    assert res_bad["citation_precision"] == pytest.approx(0.5)
    assert res_bad["invalid_citations"] == ["p. 99"]


def test_evaluate_faithfulness_distinguishes_grounded_hallucinated_and_refusal():
    sources = [
        {"label": "p. 6", "text": "Overfitting is when a neural network memorizes the training data instead of learning general patterns."},
        {"label": "p. 7", "text": "Regularization adds a penalty to the loss function to reduce overfitting."},
    ]
    grounded = (
        "Overfitting happens when a model memorizes training data instead of learning general patterns [p. 6]. "
        "Regularization adds a penalty to the loss function to reduce overfitting [p. 7]."
    )
    f_good = evaluate_faithfulness(grounded, sources, embed_fn=_toy_embed)
    assert f_good["score"] > 0.75
    assert f_good["supported_claims"] == 2
    assert f_good["unsupported_claims"] == []

    hallucinated = "Quantum spindle resonance reaches 42.5% efficiency inside rocket engines."
    f_bad = evaluate_faithfulness(hallucinated, sources, embed_fn=_toy_embed)
    assert f_bad["score"] < 0.35
    assert len(f_bad["unsupported_claims"]) == 1

    refusal = "That's not covered in this document — but you could ask about overfitting."
    f_ref = evaluate_faithfulness(refusal, sources, embed_fn=_toy_embed)
    assert f_ref["is_refusal"]
    assert f_ref["score"] == 1.0


def test_answer_and_context_relevance_and_turn_scorecard():
    sources = [
        {"label": "p. 6", "text": "Overfitting is when a model memorizes training data.", "rerank_score": 0.92, "reranked_by": "cross-encoder"},
        {"label": "p. 7", "text": "Regularization adds a penalty to reduce overfitting.", "rerank_score": 0.80, "reranked_by": "cross-encoder"},
    ]
    ctx_rel = evaluate_context_relevance("What is overfitting?", sources, embed_fn=_toy_embed)
    assert 0.80 <= ctx_rel <= 0.92

    ans_rel_good = evaluate_answer_relevance("What is overfitting?",
                                             "Overfitting is when a model memorizes training data instead of general patterns.",
                                             embed_fn=_toy_embed)
    ans_rel_bad = evaluate_answer_relevance("What is overfitting?",
                                            "Quantum rocket spindle resonance operates in orbit.",
                                            embed_fn=_toy_embed)
    assert ans_rel_good > ans_rel_bad + 0.4

    turn = evaluate_rag_turn(
        question="What is it?",
        standalone_query="What is overfitting?",
        answer="Overfitting is when a model memorizes training data [p. 6].",
        sources=sources,
        embed_fn=_toy_embed,
        query_plan={"strategy": "llm_rewrite", "rewritten": True},
        latency_ms={"rewrite": 120.5, "retrieval": 45.2, "total": 900.0},
    )
    assert turn["overall"] > 0.75
    assert turn["query_rewritten"] is True
    assert turn["reranked_by"] == "cross-encoder"
    assert turn["latency_ms"]["retrieval"] == 45.2


def test_parse_llm_judge():
    parsed = parse_llm_judge('{"faithfulness": 0.9, "answer_relevance": 85, "context_relevance": 0.8, "rationale": "Solid"}')
    assert parsed == {"faithfulness": 0.9, "answer_relevance": 0.85, "context_relevance": 0.8, "rationale": "Solid"}
    assert parse_llm_judge("not json") is None


def test_metrics_store_persists_and_summarizes(tmp_path):
    store = MetricsStore(tmp_path, max_records=3)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for i in range(4):
        store.record(
            "doc1",
            f"q{i}",
            f"standalone {i}",
            {
                "overall": 0.8,
                "faithfulness": 0.9,
                "answer_relevance": 0.85,
                "context_relevance": 0.75,
                "citation_precision": 1.0,
                "citation_coverage": 0.7,
                "citation_support": 0.85,
                "query_strategy": "heuristic_rewrite" if i % 2 else "direct",
                "query_rewritten": bool(i % 2),
                "reranked_by": "cross-encoder",
                "latency_ms": {"retrieval": 40.0, "total": 500.0},
            },
            now=now,
        )
    summary = MetricsStore(tmp_path, max_records=3).summary("doc1")
    assert summary["turns_evaluated"] == 3  # capped at max_records
    assert summary["averages"]["faithfulness"] == pytest.approx(0.9)
    assert summary["averages"]["avg_retrieval_ms"] == pytest.approx(40.0)
    assert summary["rerank_rate"] == 1.0
    assert len(summary["recent"]) == 3


def test_build_document_eval_cases_on_sample_doc():
    pages, headings = sample_doc.pages(), sample_doc.headings()
    ctx = build_context(pages, headings, kind="pdf")
    concepts = analyze_concepts(ctx)
    path = build_learning_path(ctx, concepts["topics"])
    cases = build_document_eval_cases(ctx, concepts["topics"], path, limit=10)
    assert cases
    categories = {c["category"] for c in cases}
    assert "single_turn" in categories
    assert "follow_up" in categories

    chunks = chunk_pages(pages, chunk_size=400, overlap=50)
    for c in cases:
        rel = relevant_chunk_ids(chunks, expected_pages=c["expected_pages"],
                                 expected_terms=c["expected_terms"], kind="pdf")
        assert rel, f"No relevant chunks resolved for case {c}"
