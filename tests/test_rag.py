import numpy as np
import pytest

from rag import (BM25, CrossEncoderReranker, SentenceMaxSimReranker, build_query_plan, build_rewrite_prompt,
                 chunk_pages, create_reranker, decompose_query, expand_document_terms, fit_history,
                 heuristic_rewrite, is_small_talk, needs_history_rewrite, parse_query_rewrite,
                 reciprocal_rank_fusion, rerank_candidates, should_llm_rewrite, source_label, tokenize)


def _page(word, n=60):
    return " ".join(f"This sentence is about {word} number {i}." for i in range(n))


def test_chunks_record_the_pages_they_span():
    chunks = chunk_pages([_page("alpha"), _page("beta"), _page("gamma")])
    assert chunks[0]["page_start"] == 1
    assert chunks[-1]["page_end"] == 3
    assert any(c["page_start"] == 1 and c["page_end"] == 2 for c in chunks)
    for c in chunks:
        if "alpha" in c["text"]:
            assert c["page_start"] == 1
        if "gamma" in c["text"]:
            assert c["page_end"] == 3
        if c["page_start"] > 1:
            assert "alpha" not in c["text"]


def test_chunks_respect_size_and_do_not_start_mid_word():
    text = _page("delta", 200)
    chunks = chunk_pages([text])
    assert all(len(c["text"]) <= 1000 for c in chunks)
    assert all(text[text.index(c["text"]) - 1] in " \n" for c in chunks[1:])


def test_bm25_ranks_the_chunk_with_the_query_term_first():
    docs = [tokenize(t) for t in ["the loss function measures error", "networks have layers",
                                  "gradient descent minimizes the loss function"]]
    assert BM25(docs).top(tokenize("gradient descent"), 3) == [2]


def test_reciprocal_rank_fusion_rewards_agreement():
    fused = [idx for idx, _ in reciprocal_rank_fusion([[1, 2, 3], [3, 1]])]
    assert fused[:2] == [1, 3]


def test_weighted_rrf_prioritizes_primary_ranking():
    fused = [idx for idx, _ in reciprocal_rank_fusion([[10, 20], [20, 10]], weights=[2.0, 1.0])]
    assert fused[0] == 10


def test_source_labels():
    assert source_label({"page_start": 4, "page_end": 4}, "pdf", 0) == "p. 4"
    assert source_label({"page_start": 4, "page_end": 5}, "pdf", 0) == "pp. 4–5"
    assert source_label({"page_start": 1, "page_end": 1}, "text", 2) == "Excerpt 3"


def test_small_talk_only_matches_whole_greetings():
    for msg in ["hi", "Thanks a lot!", "good morning lexo", "ok"]:
        assert is_small_talk(msg), msg
    for msg in ["Define overfitting", "show me the loss function", "what is gradient descent", "hi, what is a loss?"]:
        assert not is_small_talk(msg), msg


def test_fit_history_keeps_recent_messages_starting_with_user():
    history = [{"role": "user", "content": "q1" * 50}, {"role": "assistant", "content": "a1" * 50},
               {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]
    assert fit_history(history, 10) == history[2:]
    assert fit_history(history, 150) == history[2:]
    assert fit_history(history, 10_000) == history


def test_needs_history_rewrite_detects_followups_without_false_positives():
    history = [{"role": "user", "content": "What is gradient descent?"},
               {"role": "assistant", "content": "An optimization algorithm."}]
    assert not needs_history_rewrite("How does it work?", [])
    assert needs_history_rewrite("How does it work?", history)
    assert needs_history_rewrite("Why does that overshoot?", history)
    assert needs_history_rewrite("Give me an example", history)
    assert needs_history_rewrite("What about regularization?", history)
    assert needs_history_rewrite("Why?", history)
    assert not needs_history_rewrite("What is this document about?", history)
    assert not needs_history_rewrite("Define overfitting", history)
    assert not needs_history_rewrite("How does regularization reduce overfitting?", history)


def test_heuristic_rewrite_resolves_pronouns_and_preserves_doc_refs():
    history = [{"role": "user", "content": "What is gradient descent?"},
               {"role": "assistant", "content": "Gradient descent minimizes the loss function."}]
    known = ["gradient descent", "loss function", "overfitting"]

    rewritten = heuristic_rewrite("How does it overshoot in this document?", history, known)
    assert "gradient descent" in rewritten.lower()
    assert "this document" in rewritten.lower()
    assert " it " not in f" {rewritten.lower()} "

    poss = heuristic_rewrite("What controls its step size?", history, known)
    assert "gradient descent's" in poss.lower()

    cont = heuristic_rewrite("Give me an example", history, known)
    assert "gradient descent" in cont.lower()

    plural_hist = [{"role": "user", "content": "Compare overfitting and regularization"}]
    plural = heuristic_rewrite("How do they interact?", plural_hist, ["overfitting", "regularization"])
    assert "overfitting" in plural.lower() and "regularization" in plural.lower()


def test_expand_document_terms_handles_acronyms_and_prefixes_safely():
    known = ["gradient descent", "neural network", "learning rate", "backpropagation", "loss function"]
    expanded, terms = expand_document_terms("How does LR affect GD and backprop in a NN?", known)
    assert "learning rate" in expanded.lower()
    assert "gradient descent" in expanded.lower()
    assert "backpropagation" in expanded.lower()
    assert "neural network" in expanded.lower()
    assert set(terms) == {"learning rate", "gradient descent", "backpropagation", "neural network"}

    # Common short words like "in" or "is" must never be misread as acronyms
    safe, safe_terms = expand_document_terms("What is in the loss function?", ["information node", "loss function"])
    assert safe == "What is in the loss function?"
    assert safe_terms == []


def test_decompose_query_splits_comparatives_and_multi_questions():
    known = ["overfitting", "regularization", "gradient descent", "backpropagation"]
    subs = decompose_query("Compare gradient descent and backpropagation", known)
    assert subs[0] == "Compare gradient descent and backpropagation"
    assert "gradient descent" in subs
    assert "backpropagation" in subs

    multi = decompose_query("What is overfitting? How does regularization stop it?", known)
    assert any("overfitting" in s.lower() and "regularization" in s.lower() for s in multi[1:])


def test_should_llm_rewrite_and_parse_query_rewrite():
    history = [{"role": "user", "content": "Explain regularization"}]
    assert not should_llm_rewrite("What is overfitting?", [], bm25_hits=3, mode="auto")
    assert should_llm_rewrite("How does it help?", history, bm25_hits=2, mode="auto")
    assert should_llm_rewrite("Why do networks memorize noise?", [], bm25_hits=0, mode="auto")
    assert should_llm_rewrite("What is overfitting?", [], bm25_hits=3, mode="always")
    assert not should_llm_rewrite("How does it help?", history, bm25_hits=0, mode="heuristic")
    assert not should_llm_rewrite("How does it help?", history, bm25_hits=0, mode="off")

    prompt = build_rewrite_prompt("How does it help?", history, ["regularization", "overfitting"])
    assert "regularization" in prompt and "How does it help?" in prompt

    parsed = parse_query_rewrite('```json\n{"standalone": "How does regularization prevent overfitting?", '
                                 '"sub_queries": ["regularization penalty", "overfitting"]}\n```')
    assert parsed is not None
    assert parsed[0] == "How does regularization prevent overfitting?"
    assert len(parsed[1]) == 3
    assert parse_query_rewrite("totally invalid") is None


def test_build_query_plan_preserves_original_single_turn_and_replaces_followups():
    known = ["gradient descent", "overfitting", "regularization"]
    # Single-turn with LLM rewrite preserves original query for monotonic recall
    plan = build_query_plan("Why do models memorize training data?", [], known,
                            llm_result=("What causes overfitting in neural networks?", ["overfitting"]), mode="auto")
    assert plan.rewritten
    assert plan.strategy == "llm_multi_query"
    assert "Why do models memorize training data?" in plan.sub_queries

    # Multi-turn follow-up drops ambiguous raw pronoun query in favor of resolved standalone
    hist = [{"role": "user", "content": "What is regularization?"}]
    f_plan = build_query_plan("How does it reduce overfitting?", hist, known, mode="heuristic")
    assert f_plan.rewritten
    assert "regularization" in f_plan.standalone.lower()
    assert "How does it reduce overfitting?" not in f_plan.sub_queries

    off_plan = build_query_plan("How does it work?", hist, known, mode="off")
    assert not off_plan.rewritten
    assert off_plan.sub_queries == ["How does it work?"]


def test_cross_encoder_and_rerank_candidates_reorder_by_relevance():
    def fake_scorer(pairs):
        # Return high logit for the passage explaining learning rate overshoot, negative for distractors
        return [4.0 if "overshoot" in text else -3.0 for _, text in pairs]

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    candidates = [
        {"index": 0, "text": "Gradient descent is discussed on many pages.", "rrf_score": 0.032},
        {"index": 1, "text": "A learning rate that is too large makes gradient descent overshoot.", "rrf_score": 0.025},
        {"index": 2, "text": "Neural networks have many layers.", "rrf_score": 0.020},
    ]
    ranked = rerank_candidates("Why does gradient descent overshoot?", candidates, reranker, top_k=2)
    assert [c["index"] for c in ranked] == [1, 0]
    assert ranked[0]["rerank_score"] > 0.95
    assert ranked[1]["rerank_score"] < 0.1
    assert ranked[0]["reranked_by"] == "cross-encoder"

    bypass = rerank_candidates("query", candidates, None, top_k=2)
    assert [c["index"] for c in bypass] == [0, 1]
    assert bypass[0]["rerank_score"] is None


def test_sentence_maxsim_reranker_beats_chunk_dilution(monkeypatch):
    # Simple bag-of-concept synthetic embedder
    vocab = ["gradient", "descent", "overshoot", "learning", "rate", "cat", "weather", "history"]

    def fake_embed(texts):
        mat = []
        for t in texts:
            low = t.lower()
            vec = np.array([1.0 if w in low else 0.0 for w in vocab], dtype=np.float32)
            if vec.sum() == 0:
                vec[-1] = 1.0
            mat.append(vec)
        return np.vstack(mat)

    reranker = SentenceMaxSimReranker(fake_embed)
    candidates = [
        {"index": 0, "text": "History and weather notes. Cat stories. Gradient is mentioned once.", "rrf_score": 0.03},
        {"index": 1, "text": "Weather history filler. A high learning rate makes gradient descent overshoot.", "rrf_score": 0.02},
    ]
    ranked = rerank_candidates("Why does a high learning rate make gradient descent overshoot?", candidates, reranker, 2)
    assert ranked[0]["index"] == 1
    assert ranked[0]["rerank_score"] > ranked[1]["rerank_score"]
    assert ranked[0]["reranked_by"] == "sentence-maxsim"

    # Factory falls back cleanly to SentenceMaxSimReranker when CrossEncoder cannot load
    def _offline_fail(*args, **kwargs):
        raise OSError("offline")

    import rag as rag_mod
    monkeypatch.setattr(rag_mod, "CrossEncoderReranker", _offline_fail)
    fallback = create_reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2", embed_fn=fake_embed,
                               enabled=True, local_files_only=True)
    assert isinstance(fallback, SentenceMaxSimReranker)
    assert create_reranker(enabled=False) is None
