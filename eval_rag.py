"""Offline RAG Evaluation & Ablation Runner.

Compares retrieval pipelines side-by-side:
  1. dense          - bi-encoder embeddings only (all-MiniLM-L6-v2)
  2. bm25           - Okapi BM25 keyword search only
  3. hybrid_rrf     - Dense + BM25 fused with Reciprocal Rank Fusion (v5.0 baseline)
  4. hybrid_rerank  - Hybrid RRF + two-stage reranker (Cross-Encoder or Sentence-MaxSim)
  5. production_rag - Pre-index Query Rewriting/Expansion/Decomposition + Hybrid RRF + Reranker

Usage:
  python eval_rag.py                         # run built-in 16-page study benchmark
  python eval_rag.py --k 3                   # evaluate at top-3
  python eval_rag.py --local-only            # avoid HuggingFace network checks
  python eval_rag.py --pdf notes.pdf         # auto-generate benchmark from any PDF
  python eval_rag.py --dataset cases.json --pdf notes.pdf
  python eval_rag.py --json report.json      # export structured JSON report
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer

import analysis
import learning
import rag
import rag_eval

# A realistic 16-page technical study corpus with intentional distractors (concepts appear
# across multiple sections, while specific factual answers live on dedicated pages).
BENCHMARK_PAGES = [
    ("Course Overview and Notation",
     "This handbook covers supervised machine learning fundamentals, optimization, deep architectures, "
     "regularization, evaluation protocols, and retrieval augmented generation systems. Throughout the notes "
     "we discuss loss functions, gradient descent, backpropagation, neural networks, transformers, and "
     "quantization at a high level before examining each method in dedicated chapters. Readers should review "
     "linear algebra prerequisites before proceeding to matrix calculus."),
    ("Loss Functions and Empirical Risk",
     "A loss function measures the discrepancy between a model's predicted output and the ground-truth label "
     "on a single training example. Mean Squared Error (MSE) squares continuous residuals and heavily penalizes "
     "large outliers, whereas Cross-Entropy Loss measures divergence between predicted class probabilities and "
     "one-hot labels. Empirical Risk Minimization averages the loss function across the entire training dataset "
     "to define the global objective surface."),
    ("Gradient Descent Fundamentals",
     "Gradient descent is an iterative first-order optimization algorithm that updates model parameters in the "
     "opposite direction of the gradient of the loss function. Full-batch gradient descent computes the exact "
     "gradient over every training sample per step, which guarantees smooth descent on convex objectives but "
     "becomes prohibitively expensive when datasets contain millions of records."),
    ("Learning Rate Schedules and Stability",
     "The learning rate is a scalar step-size hyperparameter controlling how far gradient descent moves along "
     "the negative gradient on each iteration. If the learning rate is set too high, parameter updates overshoot "
     "the valley floor and cause training loss to diverge explosively. Conversely, cosine annealing with linear "
     "warmup starts with a small step size for the first 5% of steps before decaying smoothly to zero."),
    ("Stochastic Gradient Descent and Momentum",
     "Mini-batch Stochastic Gradient Descent estimates the gradient using a small random subset of examples, "
     "trading variance for fast hardware-parallel updates. Adding classical momentum accumulates an exponentially "
     "decaying moving average of past gradients (typically beta = 0.9), accelerating traversal across flat "
     "ravines while dampening oscillations perpendicular to the optimal trajectory."),
    ("Adam Optimizer and Adaptive Moments",
     "Adaptive Moment Estimation (Adam) maintains per-parameter running averages of both the first moment "
     "(mean of gradients) and the second raw moment (uncentered variance of gradients). Bias correction terms "
     "compensate for zero-initialization during early training steps. Decoupled weight decay (AdamW) separates "
     "L2 shrinkage from adaptive gradient scaling, preventing adaptive denominators from weakening regularization."),
    ("Neural Network Architecture and Activations",
     "A feedforward neural network composes affine linear transformations with elementwise nonlinear activation "
     "functions across stacked layers. Without nonlinearities such as ReLU, GELU, or SiLU, an arbitrarily deep "
     "stack of linear layers collapses mathematically into a single affine mapping unable to represent curved "
     "decision boundaries. Hidden layer width controls representation capacity while depth enables hierarchical "
     "feature composition."),
    ("Backpropagation and the Chain Rule",
     "Backpropagation is a reverse-mode automatic differentiation algorithm that computes exact partial derivatives "
     "of the loss function with respect to every weight in a neural network in a single backward pass. By caching "
     "forward activations and recursively applying the multivariable chain rule from output layer to input layer, "
     "backpropagation avoids redundant computation and scales linearly with parameter count."),
    ("Vanishing Gradients and Residual Connections",
     "In very deep networks, repeatedly multiplying local derivatives smaller than one during backpropagation "
     "causes gradient magnitudes to shrink exponentially toward zero in early layers, stalling parameter updates. "
     "Residual skip connections (y = F(x) + x) create an unobstructed additive gradient highway directly back to "
     "shallow layers, enabling stable optimization of architectures exceeding 100 layers."),
    ("Overfitting and the Bias-Variance Tradeoff",
     "Overfitting occurs when a high-capacity model memorizes random noise and idiosyncratic quirks of the "
     "training set rather than capturing the underlying data-generating distribution. An overfitted model achieves "
     "near-zero training error while suffering sharply degraded generalization error on unseen validation data. "
     "The bias-variance decomposition shows that overly simple models suffer high bias, while overly flexible "
     "models exhibit high variance across training splits."),
    ("Regularization: L1, L2, and Dropout",
     "Regularization constrains model complexity to combat overfitting and improve out-of-sample generalization. "
     "L2 regularization (weight decay) adds lambda times the squared Euclidean norm of weights to the loss "
     "function, shrinking weights evenly toward zero; L1 regularization penalizes absolute magnitudes and induces "
     "sparse weight vectors. Inverted Dropout randomly zeroes hidden activations with probability p during training "
     "so co-adapted feature detectors cannot form."),
    ("Batch Normalization and Layer Normalization",
     "Batch Normalization standardizes intermediate layer activations using the mean and variance computed across "
     "the current mini-batch, followed by learnable scale and shift parameters gamma and beta. Because mini-batch "
     "statistics become noisy at small batch sizes or variable-length sequences, Transformer models instead rely "
     "on Layer Normalization, which normalizes across the feature dimension independently for each token."),
    ("Self-Attention and Transformer Blocks",
     "Scaled dot-product self-attention projects every input token into Query, Key, and Value vectors and computes "
     "pairwise attention weights via softmax(Q K^T / sqrt(d_k)) V. Dividing by the square root of the head "
     "dimension prevents dot products from growing too large and pushing softmax into near-zero gradient regions. "
     "Multi-head attention runs several independent attention heads in parallel to capture syntactic and semantic "
     "dependencies simultaneously."),
    ("Model Evaluation, Precision, Recall, and Calibration",
     "Evaluating classifiers on imbalanced datasets requires looking beyond raw accuracy toward precision, recall, "
     "and the F1 harmonic mean. Precision measures the fraction of predicted positives that are truly positive, "
     "while recall captures the fraction of actual positives successfully detected. Expected Calibration Error "
     "(ECE) quantifies whether a model's predicted confidence scores match empirical accuracy frequencies."),
    ("Retrieval Augmented Generation and Hybrid Search",
     "Retrieval Augmented Generation (RAG) grounds a language model's answers in external documents fetched at "
     "query time rather than relying solely on parametric weights. Dense vector search excels at semantic "
     "paraphrase matching but can miss rare identifiers or exact acronyms, whereas BM25 excels at exact lexical "
     "term matching. Combining both via Reciprocal Rank Fusion followed by a cross-encoder reranker raises "
     "top-k precision dramatically before excerpts enter a limited context window."),
    ("Quantization and Local Inference Optimization",
     "Post-training quantization compresses neural network weights from 16-bit floating point down to 4-bit "
     "integer representations (such as Q4_K_M), cutting VRAM consumption by nearly 4x with minimal perplexity "
     "degradation. Pinning lightweight embedding and reranking models to CPU while reserving GPU VRAM exclusively "
     "for the autoregressive language model prevents memory contention on 6 GB laptop GPUs."),
]

BENCHMARK_HEADINGS = [{"text": title, "level": 1, "page": i} for i, (title, _) in enumerate(BENCHMARK_PAGES, start=1)]

BENCHMARK_CASES = [
    # Direct factual
    {
        "id": "direct_1",
        "category": "direct",
        "question": "Why does scaled dot-product self-attention divide by the square root of d_k?",
        "history": [],
        "expected_pages": [13],
        "expected_terms": ["self-attention", "softmax"],
    },
    {
        "id": "direct_2",
        "category": "direct",
        "question": "What makes AdamW different from standard Adam regarding weight decay?",
        "history": [],
        "expected_pages": [6],
        "expected_terms": ["AdamW", "weight decay"],
    },
    {
        "id": "direct_3",
        "category": "direct",
        "question": "Why do Transformers prefer Layer Normalization over Batch Normalization?",
        "history": [],
        "expected_pages": [12],
        "expected_terms": ["Layer Normalization", "Batch Normalization"],
    },
    # Paraphrase / conceptual lexical mismatch
    {
        "id": "para_1",
        "category": "paraphrase",
        "question": "What happens when a deep network memorizes training noise and fails on unseen test data?",
        "history": [],
        "expected_pages": [10],
        "expected_terms": ["overfitting"],
    },
    {
        "id": "para_2",
        "category": "paraphrase",
        "question": "How do shortcut connections fix shrinking parameter updates in very deep architectures?",
        "history": [],
        "expected_pages": [9],
        "expected_terms": ["Residual", "Vanishing Gradients"],
    },
    {
        "id": "para_3",
        "category": "paraphrase",
        "question": "How can a 6 GB laptop GPU run local models without running out of memory?",
        "history": [],
        "expected_pages": [16],
        "expected_terms": ["Quantization", "VRAM"],
    },
    # Shorthand / acronym / prefix expansion (benefits from document-aware query transformation)
    {
        "id": "short_1",
        "category": "shorthand",
        "question": "What happens if LR is set too high during GD?",
        "history": [],
        "expected_pages": [4],
        "expected_terms": ["learning rate", "overshoot"],
    },
    {
        "id": "short_2",
        "category": "shorthand",
        "question": "How does backprop use the chain rule in a NN?",
        "history": [],
        "expected_pages": [8],
        "expected_terms": ["Backpropagation", "chain rule"],
    },
    # Comparative / multi-concept (benefits from query decomposition)
    {
        "id": "comp_1",
        "category": "comparative",
        "question": "Compare L1 regularization and residual skip connections.",
        "history": [],
        "expected_pages": [9, 11],
        "expected_terms": ["regularization", "Residual"],
    },
    {
        "id": "comp_2",
        "category": "comparative",
        "question": "What is the relationship between overfitting and dropout?",
        "history": [],
        "expected_pages": [10, 11],
        "expected_terms": ["overfitting", "Dropout"],
    },
    # Multi-turn follow-ups (heavily benefits from pre-index conversational query rewriting!)
    {
        "id": "follow_1",
        "category": "follow_up",
        "question": "What happens if it is set too high?",
        "history": [
            {"role": "user", "content": "What is the learning rate?"},
            {"role": "assistant", "content": "The learning rate is a scalar hyperparameter controlling step size."},
        ],
        "expected_pages": [4],
        "expected_terms": ["learning rate", "overshoot"],
    },
    {
        "id": "follow_2",
        "category": "follow_up",
        "question": "How does it avoid redundant derivative calculations?",
        "history": [
            {"role": "user", "content": "Explain backpropagation."},
            {"role": "assistant", "content": "Backpropagation computes partial derivatives of the loss function."},
        ],
        "expected_pages": [8],
        "expected_terms": ["Backpropagation", "chain rule"],
    },
    {
        "id": "follow_3",
        "category": "follow_up",
        "question": "Which variant induces sparse weight vectors?",
        "history": [
            {"role": "user", "content": "Tell me about regularization techniques."},
            {"role": "assistant", "content": "Regularization constrains model complexity to reduce overfitting."},
        ],
        "expected_pages": [11],
        "expected_terms": ["L1 regularization", "sparse"],
    },
    {
        "id": "follow_4",
        "category": "follow_up",
        "question": "Why does combining them with a reranker help small context windows?",
        "history": [
            {"role": "user", "content": "Compare dense vector search and BM25 in Retrieval Augmented Generation."},
            {"role": "assistant", "content": "Dense search captures semantics while BM25 catches exact lexical matches."},
        ],
        "expected_pages": [15],
        "expected_terms": ["Reciprocal Rank Fusion", "reranker"],
    },
]


class InMemoryIndex:
    """Fast self-contained dense + BM25 index (no ChromaDB disk side-effects during CLI eval)."""

    def __init__(self, chunks: list[dict], embed_fn, kind: str = "pdf"):
        self.chunks = chunks
        self.kind = kind
        self.embed_fn = embed_fn
        self.vectors = self._normalize(embed_fn([c["text"] for c in chunks]))
        self.bm25 = rag.BM25([rag.tokenize(c["text"]) for c in chunks])

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def dense_top(self, query: str, n: int) -> list[int]:
        q_vec = self._normalize(self.embed_fn([query]))[0]
        sims = self.vectors @ q_vec
        order = np.argsort(-sims)[:n]
        return [int(i) for i in order]

    def retrieve(self, query: str, k: int, mode: str, reranker=None,
                 query_plan: rag.QueryPlan | None = None, candidate_k: int = 20,
                 rerank_candidates: int = 15) -> list[dict]:
        n = min(candidate_k, len(self.chunks))
        sub_queries = (query_plan.sub_queries if query_plan and query_plan.sub_queries else [query])
        rerank_query = (query_plan.standalone if query_plan and query_plan.standalone else query)

        use_dense = mode != "bm25"
        use_bm25 = mode != "dense"
        use_rerank = mode in ("hybrid_rerank", "production_rag") and reranker is not None

        rankings, weights = [], []
        for q_idx, sq in enumerate(sub_queries):
            w = 1.5 if q_idx == 0 and len(sub_queries) > 1 else 1.0
            if use_dense:
                rankings.append(self.dense_top(sq, n))
                weights.append(w)
            if use_bm25:
                rankings.append(self.bm25.top(rag.tokenize(sq), n))
                weights.append(w)

        fused = rag.reciprocal_rank_fusion(rankings, weights=weights)
        pool_size = min(max(rerank_candidates, k), len(fused)) if use_rerank else min(k, len(fused))
        candidates = [{
            "index": idx,
            "text": self.chunks[idx]["text"],
            "label": rag.source_label(self.chunks[idx], self.kind, idx),
            "page_start": self.chunks[idx]["page_start"],
            "rrf_rank": rank,
            "rrf_score": round(score, 5),
        } for rank, (idx, score) in enumerate(fused[:pool_size], start=1)]

        if use_rerank:
            return rag.rerank_candidates(rerank_query, candidates, reranker, top_k=k)
        return [{**c, "rerank_score": None, "reranked_by": None} for c in candidates[:k]]


def _load_pdf(path: Path) -> tuple[list[str], list[dict]]:
    pages, lines = [], []
    with pymupdf.open(path) as pdf:
        for num, page in enumerate(pdf, start=1):
            pages.append(page.get_text("text"))
            for block in page.get_text("dict").get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
                    if spans:
                        lines.append((" ".join(s["text"].strip() for s in spans),
                                      max(s.get("size", 0) for s in spans), num))
    return pages, analysis.classify_headings(lines)


def run_benchmark(pages: list[str], headings: list[dict], cases: list[dict], *,
                  k: int = 3, reranker_model: str = rag.DEFAULT_RERANKER_MODEL,
                  local_only: bool = False, kind: str = "pdf") -> dict:
    cleaned = analysis.clean_pages(pages)
    chunks = rag.chunk_pages(cleaned, chunk_size=650, overlap=100) if len(pages) == len(BENCHMARK_PAGES) else rag.chunk_pages(cleaned)
    ctx = analysis.build_context(pages, headings, kind=kind)
    concepts = analysis.analyze_concepts(ctx)
    known_terms = [t["term"] for t in concepts["topics"]]
    # Include heading-derived phrases so concept expansion covers chapter concepts too
    for h in headings:
        if h["text"] not in known_terms and len(h["text"].split()) <= 4:
            known_terms.append(h["text"])

    embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu", local_files_only=local_only)
    embed_fn = lambda texts: np.asarray(embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    reranker = rag.create_reranker(model_name=reranker_model, device="cpu", embed_fn=embed_fn,
                                   enabled=True, local_files_only=local_only)
    index = InMemoryIndex(chunks, embed_fn, kind=kind)

    modes = ["dense", "bm25", "hybrid_rrf", "hybrid_rerank", "production_rag"]
    mode_rows = {m: [] for m in modes}
    mode_lat = {m: [] for m in modes}
    cat_rows = {m: {} for m in modes}

    for case in cases:
        relevant = rag_eval.relevant_chunk_ids(
            chunks,
            expected_pages=case.get("expected_pages"),
            expected_terms=case.get("expected_terms"),
            kind=kind,
        )
        if not relevant:
            continue
        cat = case.get("category", "custom")
        for mode in modes:
            t0 = time.perf_counter()
            plan = None
            if mode == "production_rag":
                plan = rag.build_query_plan(
                    case["question"],
                    history=case.get("history"),
                    known_terms=known_terms,
                    mode="heuristic",
                )
            retrieved = index.retrieve(case["question"], k=k, mode=mode, reranker=reranker, query_plan=plan)
            elapsed = (time.perf_counter() - t0) * 1000.0
            scores = rag_eval.evaluate_retrieval_query([s["index"] for s in retrieved], relevant, k=k)
            mode_rows[mode].append(scores)
            mode_lat[mode].append(elapsed)
            cat_rows[mode].setdefault(cat, []).append(scores)

    results = {m: rag_eval.aggregate_retrieval_metrics(mode_rows[m], mode_lat[m], k=k) for m in modes}
    by_category = {
        m: {cat: rag_eval.aggregate_retrieval_metrics(rows, k=k) for cat, rows in cat_rows[m].items()}
        for m in modes
    }

    # Also verify generation / grounding metrics on a grounded vs hallucinated sample answer
    sample_sources = index.retrieve("What is overfitting?", k=3, mode="hybrid_rerank", reranker=reranker)
    grounded_ans = (
        f"Overfitting happens when a high-capacity model memorizes noise in the training set instead of "
        f"learning general patterns [{sample_sources[0]['label']}]. It produces near-zero training error "
        f"but poor validation error on unseen data [{sample_sources[0]['label']}].\n\n"
        "📌 **Key terms:** overfitting, training noise, generalization error"
    )
    hallucinated_ans = (
        "Overfitting occurs when a quantum computer reaches 99.4% thermal resonance [p. 99]. "
        "It is cured exclusively by doubling the hard-drive spindle speed [p. 1]."
    )
    gen_check = {
        "grounded_example": rag_eval.evaluate_rag_turn(
            "What is overfitting?", "What is overfitting?", grounded_ans, sample_sources, embed_fn=embed_fn
        ),
        "hallucinated_example": rag_eval.evaluate_rag_turn(
            "What is overfitting?", "What is overfitting?", hallucinated_ans, sample_sources, embed_fn=embed_fn
        ),
    }

    return {
        "chunks": len(chunks),
        "cases": len(mode_rows["dense"]),
        "k": k,
        "reranker_type": getattr(reranker, "name", None),
        "results": results,
        "by_category": by_category,
        "generation_sanity_check": gen_check,
    }


def _print_report(report: dict) -> None:
    k = report["k"]
    print(f"\nProduction RAG Ablation Benchmark (k={k}, chunks={report['chunks']}, "
          f"cases={report['cases']}, reranker={report['reranker_type']})")
    print("=" * 94)
    header = (f"{'Mode':16s} {'Hit@K':>7s} {'Recall':>8s} {'Prec@K':>8s} "
              f"{'MRR':>7s} {'NDCG@K':>8s} {'CtxPrec':>8s} {'Avg ms':>8s}")
    print(header)
    print("-" * 94)
    for mode, m in report["results"].items():
        print(f"{mode:16s} {m['hit_rate']:7.3f} {m['recall']:8.3f} {m['precision']:8.3f} "
              f"{m['mrr']:7.3f} {m['ndcg']:8.3f} {m['context_precision']:8.3f} {m.get('avg_latency_ms', 0):8.1f}")
    print("=" * 94)

    print("\nCategory Breakdown (NDCG@K / MRR): hybrid_rrf (v5.0) -> production_rag (v5.1)")
    print("-" * 74)
    cats = sorted(report["by_category"]["production_rag"].keys())
    for cat in cats:
        base = report["by_category"]["hybrid_rrf"][cat]
        prod = report["by_category"]["production_rag"][cat]
        d_ndcg = prod["ndcg"] - base["ndcg"]
        d_mrr = prod["mrr"] - base["mrr"]
        print(f"  {cat:14s}  NDCG: {base['ndcg']:.3f} -> {prod['ndcg']:.3f} ({d_ndcg:+.3f})  "
              f"|  MRR: {base['mrr']:.3f} -> {prod['mrr']:.3f} ({d_mrr:+.3f})")

    g = report["generation_sanity_check"]
    print("\nGeneration Metrics Calibration Check (Grounded vs Hallucinated answer):")
    for label, row in (("Grounded   ", g["grounded_example"]), ("Hallucinated", g["hallucinated_example"])):
        print(f"  {label}: overall={row['overall']:.3f}  faithfulness={row['faithfulness']:.3f} "
              f"({row['supported_claims']}/{row['total_claims']} claims)  "
              f"ans_rel={row['answer_relevance']:.3f}  cite_prec={row['citation_precision']}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Run RAG retrieval & generation evaluation benchmark.")
    parser.add_argument("--pdf", type=Path, help="Optional PDF file to evaluate against.")
    parser.add_argument("--dataset", type=Path, help="Optional JSON file with custom evaluation cases.")
    parser.add_argument("--k", type=int, default=3, help="Top-k cutoff (default: 3).")
    parser.add_argument("--reranker", type=str, default=rag.DEFAULT_RERANKER_MODEL, help="Reranker model name.")
    parser.add_argument("--local-only", action="store_true", help="Do not attempt HuggingFace network downloads.")
    parser.add_argument("--json", type=Path, dest="json_out", help="Optional path to save full JSON report.")
    args = parser.parse_args()

    if args.pdf:
        pages, headings = _load_pdf(args.pdf)
        kind = "pdf"
        if args.dataset:
            cases = json.loads(args.dataset.read_text(encoding="utf-8"))
        else:
            ctx = analysis.build_context(pages, headings, kind="pdf")
            concepts = analysis.analyze_concepts(ctx)
            path = learning.build_learning_path(ctx, concepts["topics"])
            cases = rag_eval.build_document_eval_cases(ctx, concepts["topics"], path, limit=16)
    else:
        pages = [f"{title}\n{body}" for title, body in BENCHMARK_PAGES]
        headings = BENCHMARK_HEADINGS
        kind = "pdf"
        cases = json.loads(args.dataset.read_text(encoding="utf-8")) if args.dataset else BENCHMARK_CASES

    report = run_benchmark(pages, headings, cases, k=args.k, reranker_model=args.reranker,
                           local_only=args.local_only, kind=kind)
    _print_report(report)
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
