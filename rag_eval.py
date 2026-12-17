"""RAG evaluation metrics, online telemetry persistence, and document-grounded benchmark generation.

Covers both offline retrieval benchmarks (Hit@K, Recall@K, Precision@K, MRR, NDCG@K, Context
Precision@K) and RAGAS-style generation quality (Context Relevance, Faithfulness, Answer
Relevance, Citation Precision/Coverage/Support), plus optional LLM-as-judge scoring.
"""

import json
import math
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

from analysis import DocContext, is_definitional, term_regex
import rag

_CITATION_RE = re.compile(r"\[((?:pp?\.|Excerpt)\s?\d+(?:\s?[–-]\s?\d+)?)\]", re.IGNORECASE)
_KEY_TERMS_FOOTER = re.compile(r"(?:\n|^)\s*(?:📌\s*)?\*{0,2}Key terms:\*{0,2}.*$", re.IGNORECASE | re.DOTALL)
_REFUSAL_RE = re.compile(
    r"\b(?:not covered in this document|isn't covered in this document|not mentioned in (?:this|the) document"
    r"|does not (?:mention|cover|discuss)|doesn't (?:mention|cover|discuss)"
    r"|no information (?:in|about|regarding) this in the document)\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(
    r"(?<!\bp\.)(?<!\bpp\.)(?<!\bfig\.)(?<!\bvs\.)(?<!\bdr\.)(?<!\bmr\.)(?<!\bms\.)(?<=[.!?])\s+|\n+",
    re.IGNORECASE,
)
_POST_PERIOD_CITE = re.compile(r"([.!?])\s*(\[(?:(?:pp?\.|Excerpt)\s?\d+(?:\s?[–-]\s?\d+)?)\])", re.IGNORECASE)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_MD_STRIP = re.compile(r"[*_`#]+")

FAITHFULNESS_THRESHOLD = 0.50
MAX_STORED_RECORDS = 50

LLM_JUDGE_PROMPT = """You are evaluating a RAG system's answer strictly against the retrieved document excerpts.
Question: {question}

Retrieved excerpts:
---
{context}
---

Answer:
---
{answer}
---

Score each dimension from 0.0 to 1.0:
- faithfulness: Are all factual claims in the answer supported by the retrieved excerpts? (1.0 = fully grounded, 0.0 = hallucinated)
- answer_relevance: Does the answer directly address the user's question? (1.0 = directly answers, 0.0 = off-topic)
- context_relevance: Do the retrieved excerpts contain the information needed to answer the question? (1.0 = highly relevant, 0.0 = irrelevant)

Return ONLY a JSON object: {{"faithfulness": 0.0, "answer_relevance": 0.0, "context_relevance": 0.0, "rationale": "one brief sentence"}}"""


# ==========================
# === Retrieval IR metrics
# ==========================

def _relevance_map(relevant) -> dict:
    if isinstance(relevant, dict):
        return {k: float(v) for k, v in relevant.items() if float(v) > 0}
    return {item: 1.0 for item in relevant}


def hit_rate_at_k(retrieved: list, relevant, k: int) -> float:
    rel = _relevance_map(relevant)
    if not rel or k <= 0:
        return 0.0
    return 1.0 if any(item in rel for item in retrieved[:k]) else 0.0


def recall_at_k(retrieved: list, relevant, k: int) -> float:
    rel = _relevance_map(relevant)
    if not rel or k <= 0:
        return 0.0
    hits = len({item for item in retrieved[:k] if item in rel})
    return hits / len(rel)


def precision_at_k(retrieved: list, relevant, k: int) -> float:
    rel = _relevance_map(relevant)
    top = retrieved[:k] if k > 0 else []
    if not top or not rel:
        return 0.0
    hits = sum(1 for item in top if item in rel)
    return hits / len(top)


def reciprocal_rank(retrieved: list, relevant) -> float:
    rel = _relevance_map(relevant)
    if not rel:
        return 0.0
    for rank, item in enumerate(retrieved, start=1):
        if item in rel:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list, relevant, k: int) -> float:
    """Normalized Discounted Cumulative Gain at k (supports binary sets or graded dicts)."""
    rel = _relevance_map(relevant)
    if not rel or k <= 0:
        return 0.0
    seen = set()
    dcg = 0.0
    for i, item in enumerate(retrieved[:k]):
        if item in rel and item not in seen:
            seen.add(item)
            dcg += rel[item] / math.log2(i + 2)
    ideal_gains = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal_gains))
    return (dcg / idcg) if idcg > 0 else 0.0


def context_precision_at_k(retrieved: list, relevant, k: int) -> float:
    """RAGAS-style Context Precision (Average Precision@k): rewards relevant chunks ranked higher."""
    rel = _relevance_map(relevant)
    top = retrieved[:k] if k > 0 else []
    if not top or not rel:
        return 0.0
    hits = 0
    precision_sum = 0.0
    for rank, item in enumerate(top, start=1):
        if item in rel:
            hits += 1
            precision_sum += hits / rank
    return (precision_sum / hits) if hits else 0.0


def evaluate_retrieval_query(retrieved: list, relevant, k: int = 5) -> dict:
    return {
        "hit_rate": round(hit_rate_at_k(retrieved, relevant, k), 4),
        "recall": round(recall_at_k(retrieved, relevant, k), 4),
        "precision": round(precision_at_k(retrieved, relevant, k), 4),
        "mrr": round(reciprocal_rank(retrieved[:k], relevant), 4),
        "ndcg": round(ndcg_at_k(retrieved, relevant, k), 4),
        "context_precision": round(context_precision_at_k(retrieved, relevant, k), 4),
    }


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def aggregate_retrieval_metrics(per_query: list[dict], latencies_ms: list[float] | None = None,
                                k: int = 5) -> dict:
    keys = ("hit_rate", "recall", "precision", "mrr", "ndcg", "context_precision")
    n = len(per_query)
    summary = {
        "queries": n,
        "k": k,
        **{name: round(sum(row[name] for row in per_query) / n, 4) if n else 0.0 for name in keys},
    }
    if latencies_ms:
        summary["avg_latency_ms"] = round(sum(latencies_ms) / len(latencies_ms), 2)
        summary["p95_latency_ms"] = round(_percentile(latencies_ms, 95), 2)
    return summary


# ==========================
# === Citation & grounding
# ==========================

def _norm_label(label: str) -> str:
    return re.sub(r"\s+", "", label).replace("–", "-").lower()


def strip_answer_chrome(answer: str) -> str:
    """Remove Lexo's Key terms footer and markdown syntax for clean sentence evaluation."""
    body = _KEY_TERMS_FOOTER.sub("", answer or "").strip()
    body = _MD_STRIP.sub("", body)
    return re.sub(r"\s+", " ", body).strip()


def extract_claims(answer: str) -> list[str]:
    """Split an answer body (without the Key terms footer) into substantive factual sentences."""
    body = _KEY_TERMS_FOOTER.sub("", answer or "").strip()
    if not body:
        return []
    # Keep post-period citations ("...data. [p. 6]") attached to the sentence they cite.
    body = _POST_PERIOD_CITE.sub(r" \2\1", body)
    claims = []
    for raw in _SENTENCE_SPLIT.split(body):
        cleaned = _MD_STRIP.sub("", raw).strip(" -•\t")
        # Ignore headings/short conversational fragments
        words = re.findall(r"[A-Za-z0-9]+", _CITATION_RE.sub("", cleaned))
        if len(words) >= 4:
            claims.append(cleaned)
    return claims


def _source_sentences(sources: list[dict]) -> tuple[list[str], list[int]]:
    sentences, owners = [], []
    for idx, src in enumerate(sources):
        text = src.get("text", "")
        parts = [s.strip() for s in _SENTENCE_SPLIT.split(text) if len(s.strip()) >= 12]
        if not parts and text.strip():
            parts = [text.strip()]
        for part in parts[:20]:
            sentences.append(part)
            owners.append(idx)
    return sentences, owners


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def _calibrate(sim: float, low: float = 0.22, high: float = 0.78) -> float:
    return max(0.0, min(1.0, (sim - low) / (high - low)))


def _lexical_support(claim: str, source_texts: list[str], all_source_numbers: set[str]) -> float:
    claim_plain = _CITATION_RE.sub("", claim)
    claim_tokens = list(dict.fromkeys(rag.tokenize(claim_plain)))
    if not claim_tokens:
        return 1.0
    best = 0.0
    for text in source_texts:
        src_tokens = set(rag.tokenize(text))
        overlap = sum(1 for t in claim_tokens if t in src_tokens) / len(claim_tokens)
        if overlap > best:
            best = overlap
    # Penalize fabricated numeric facts (multi-digit or decimal numbers absent from all sources)
    claim_nums = {n for n in _NUMBER_RE.findall(claim_plain) if len(n) >= 2 or "." in n or "%" in n}
    if claim_nums and any(n not in all_source_numbers for n in claim_nums):
        best = max(0.0, best - 0.18)
    return best


def evaluate_citations(answer: str, sources: list[dict],
                       embed_fn: Callable[[list[str]], np.ndarray] | None = None) -> dict:
    """Measure citation precision (no hallucinated labels), coverage, and cited-source support."""
    body = _KEY_TERMS_FOOTER.sub("", answer or "").strip()
    by_label: dict[str, list[str]] = {}
    for src in sources:
        label = src.get("label", "")
        if label:
            by_label.setdefault(_norm_label(label), []).append(src.get("text", ""))

    found = [m.group(1).strip() for m in _CITATION_RE.finditer(body)]
    valid = [c for c in found if _norm_label(c) in by_label]
    invalid = list(dict.fromkeys(c for c in found if _norm_label(c) not in by_label))

    claims = extract_claims(answer)
    refusal = bool(_REFUSAL_RE.search(body))
    cited_claims = []
    for claim in claims:
        labels = [m.group(1).strip() for m in _CITATION_RE.finditer(claim)]
        valid_labels = [lb for lb in labels if _norm_label(lb) in by_label]
        if valid_labels:
            cited_claims.append((claim, valid_labels))

    coverage = (len(cited_claims) / len(claims)) if (claims and not refusal) else (1.0 if refusal else 0.0)
    precision = (len(valid) / len(found)) if found else None

    support_scores: list[float] = []
    if cited_claims:
        for claim, valid_labels in cited_claims:
            plain = _CITATION_RE.sub("", claim).strip()
            target_texts = [t for lb in valid_labels for t in by_label[_norm_label(lb)]]
            nums = {n for t in target_texts for n in _NUMBER_RE.findall(t)}
            lex = _lexical_support(plain, target_texts, nums)
            if embed_fn is not None:
                target_sents = [s.strip() for t in target_texts for s in _SENTENCE_SPLIT.split(t) if len(s.strip()) >= 12]
                if not target_sents:
                    target_sents = target_texts
                vecs = _normalize_vectors(embed_fn([plain, *target_sents[:24]]))
                sem = _calibrate(float(np.max(vecs[1:] @ vecs[0])))
                support_scores.append(0.65 * sem + 0.35 * lex)
            else:
                support_scores.append(lex)

    return {
        "total_citations": len(found),
        "valid_citations": len(valid),
        "invalid_citations": invalid,
        "citation_precision": round(precision, 4) if precision is not None else None,
        "citation_coverage": round(coverage, 4),
        "citation_support": round(sum(support_scores) / len(support_scores), 4) if support_scores else None,
    }


def evaluate_faithfulness(answer: str, sources: list[dict],
                          embed_fn: Callable[[list[str]], np.ndarray] | None = None) -> dict:
    """Verify whether each claim sentence in `answer` is grounded in the retrieved `sources`."""
    body = _KEY_TERMS_FOOTER.sub("", answer or "").strip()
    if not body:
        return {"score": 0.0, "supported_claims": 0, "total_claims": 0,
                "unsupported_claims": [], "is_refusal": False}
    if _REFUSAL_RE.search(body):
        return {"score": 1.0, "supported_claims": 1, "total_claims": 1,
                "unsupported_claims": [], "is_refusal": True}
    claims = extract_claims(answer)
    if not claims:
        return {"score": 1.0, "supported_claims": 0, "total_claims": 0,
                "unsupported_claims": [], "is_refusal": False}
    if not sources:
        return {"score": 0.0, "supported_claims": 0, "total_claims": len(claims),
                "unsupported_claims": claims[:5], "is_refusal": False}

    source_texts = [s.get("text", "") for s in sources]
    all_nums = {n for t in source_texts for n in _NUMBER_RE.findall(t)}
    plain_claims = [_CITATION_RE.sub("", c).strip() for c in claims]

    sem_scores: list[float] | None = None
    if embed_fn is not None:
        src_sents, _ = _source_sentences(sources)
        if src_sents:
            vecs = _normalize_vectors(embed_fn([*plain_claims, *src_sents]))
            c_vecs = vecs[:len(plain_claims)]
            s_vecs = vecs[len(plain_claims):]
            sim_matrix = c_vecs @ s_vecs.T
            sem_scores = [_calibrate(float(row.max())) for row in sim_matrix]

    claim_scores: list[float] = []
    unsupported: list[str] = []
    for i, (raw_claim, plain) in enumerate(zip(claims, plain_claims)):
        lex = _lexical_support(plain, source_texts, all_nums)
        score = (0.65 * sem_scores[i] + 0.35 * lex) if sem_scores is not None else lex
        score = max(0.0, min(1.0, score))
        claim_scores.append(score)
        if score < FAITHFULNESS_THRESHOLD:
            unsupported.append(raw_claim[:220])

    supported = sum(1 for s in claim_scores if s >= FAITHFULNESS_THRESHOLD)
    return {
        "score": round(sum(claim_scores) / len(claim_scores), 4),
        "supported_claims": supported,
        "total_claims": len(claims),
        "unsupported_claims": unsupported[:5],
        "is_refusal": False,
    }


def evaluate_answer_relevance(question: str, answer: str,
                              embed_fn: Callable[[list[str]], np.ndarray] | None = None) -> float:
    """Measure how directly the generated answer addresses the question."""
    q = (question or "").strip()
    a = _CITATION_RE.sub("", strip_answer_chrome(answer)).strip()
    if not q or not a:
        return 0.0
    if _REFUSAL_RE.search(a):
        return 0.75  # honest abstention is preferable to an off-topic hallucination

    q_tokens = list(dict.fromkeys(rag.tokenize(q)))
    a_tokens = set(rag.tokenize(a))
    lex = (sum(1 for t in q_tokens if t in a_tokens) / len(q_tokens)) if q_tokens else 0.5

    if embed_fn is not None:
        vecs = _normalize_vectors(embed_fn([q, a[:1500]]))
        sem = _calibrate(float(vecs[0] @ vecs[1]), low=0.18, high=0.78)
        score = 0.72 * sem + 0.28 * lex
    else:
        score = lex

    # Mild penalty for suspiciously terse non-answers (< 4 words)
    if len(a.split()) < 4:
        score *= 0.6
    return round(max(0.0, min(1.0, score)), 4)


def evaluate_context_relevance(query: str, sources: list[dict],
                               embed_fn: Callable[[list[str]], np.ndarray] | None = None) -> float:
    """Measure how relevant the retrieved top-k excerpts are to the (rewritten) query."""
    if not query or not sources:
        return 0.0
    # Prefer cross-encoder / reranker scores when already computed during retrieval.
    rerank_scores = [s.get("rerank_score") for s in sources]
    if all(sc is not None for sc in rerank_scores):
        weights = [1.0 / math.log2(i + 2) for i in range(len(rerank_scores))]
        weighted = sum(float(sc) * w for sc, w in zip(rerank_scores, weights)) / sum(weights)
        return round(max(0.0, min(1.0, weighted)), 4)

    q_tokens = list(dict.fromkeys(rag.tokenize(query)))
    weights = [1.0 / math.log2(i + 2) for i in range(len(sources))]
    if embed_fn is not None:
        src_sents, owners = _source_sentences(sources)
        if src_sents:
            vecs = _normalize_vectors(embed_fn([query, *src_sents]))
            q_vec, s_vecs = vecs[0], vecs[1:]
            sims = (s_vecs @ q_vec).tolist()
            per_src_max = [0.0] * len(sources)
            for sim, owner in zip(sims, owners):
                if sim > per_src_max[owner]:
                    per_src_max[owner] = sim
            per_src_scores = []
            for src, max_sim in zip(sources, per_src_max):
                src_set = set(rag.tokenize(src.get("text", "")))
                lex = (sum(1 for t in q_tokens if t in src_set) / len(q_tokens)) if q_tokens else 0.0
                per_src_scores.append(0.70 * _calibrate(max_sim, low=0.15, high=0.78) + 0.30 * lex)
            weighted = sum(sc * w for sc, w in zip(per_src_scores, weights)) / sum(weights)
            return round(max(0.0, min(1.0, weighted)), 4)

    lex_scores = []
    for src in sources:
        src_set = set(rag.tokenize(src.get("text", "")))
        lex_scores.append((sum(1 for t in q_tokens if t in src_set) / len(q_tokens)) if q_tokens else 0.0)
    weighted = sum(sc * w for sc, w in zip(lex_scores, weights)) / sum(weights)
    return round(max(0.0, min(1.0, weighted)), 4)


def build_llm_judge_prompt(question: str, sources: list[dict], answer: str) -> str:
    context = rag.build_context_block(sources)[:3000]
    return LLM_JUDGE_PROMPT.format(question=question.strip(), context=context, answer=answer[:2000])


def parse_llm_judge(raw: str) -> dict | None:
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    out = {}
    for key in ("faithfulness", "answer_relevance", "context_relevance"):
        try:
            val = float(data[key])
        except (KeyError, TypeError, ValueError):
            return None
        if val > 1.0 and val <= 100.0:
            val /= 100.0
        out[key] = round(max(0.0, min(1.0, val)), 4)
    rationale = str(data.get("rationale", "")).strip()
    if rationale:
        out["rationale"] = rationale[:240]
    return out


def evaluate_rag_turn(question: str, standalone_query: str, answer: str, sources: list[dict],
                      embed_fn: Callable[[list[str]], np.ndarray] | None = None,
                      query_plan: dict | None = None,
                      latency_ms: dict | None = None,
                      llm_judge: dict | None = None) -> dict:
    """Compute a complete RAG quality scorecard for one Q&A turn."""
    effective_query = standalone_query or question
    ctx_rel = evaluate_context_relevance(effective_query, sources, embed_fn=embed_fn)
    faith = evaluate_faithfulness(answer, sources, embed_fn=embed_fn)
    ans_rel = evaluate_answer_relevance(effective_query, answer, embed_fn=embed_fn)
    cites = evaluate_citations(answer, sources, embed_fn=embed_fn)

    faith_score = faith["score"]
    if llm_judge:
        faith_score = round(0.5 * llm_judge["faithfulness"] + 0.5 * faith_score, 4)
        ans_rel = round(0.5 * llm_judge["answer_relevance"] + 0.5 * ans_rel, 4)
        ctx_rel = round(0.5 * llm_judge["context_relevance"] + 0.5 * ctx_rel, 4)
        method = "llm+embedding" if embed_fn is not None else "llm+lexical"
    else:
        method = "embedding+lexical" if embed_fn is not None else "lexical"

    if cites["citation_precision"] is not None:
        overall = (0.40 * faith_score + 0.25 * ans_rel
                   + 0.20 * ctx_rel + 0.15 * cites["citation_precision"])
    else:
        overall = 0.45 * faith_score + 0.30 * ans_rel + 0.25 * ctx_rel

    result = {
        "context_relevance": round(ctx_rel, 4),
        "faithfulness": round(faith_score, 4),
        "answer_relevance": round(ans_rel, 4),
        "citation_precision": cites["citation_precision"],
        "citation_coverage": cites["citation_coverage"],
        "citation_support": cites["citation_support"],
        "overall": round(max(0.0, min(1.0, overall)), 4),
        "supported_claims": faith["supported_claims"],
        "total_claims": faith["total_claims"],
        "unsupported_claims": faith["unsupported_claims"],
        "invalid_citations": cites["invalid_citations"],
        "is_refusal": faith["is_refusal"],
        "reranked_by": sources[0].get("reranked_by") if sources else None,
        "query_strategy": (query_plan or {}).get("strategy", "direct"),
        "query_rewritten": bool((query_plan or {}).get("rewritten", False)),
        "method": method,
    }
    if latency_ms:
        result["latency_ms"] = {k: round(float(v), 1) for k, v in latency_ms.items()}
    if llm_judge and llm_judge.get("rationale"):
        result["judge_rationale"] = llm_judge["rationale"]
    return result


# ==========================
# === Online telemetry store
# ==========================

class MetricsStore:
    """Persisted per-document RAG evaluation telemetry (rolling window + aggregates)."""

    def __init__(self, root: Path, max_records: int = MAX_STORED_RECORDS):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_records = max_records
        self._cache: dict[str, list[dict]] = {}
        self._lock = threading.Lock()

    def _path(self, doc_id: str) -> Path:
        return self.root / f"{doc_id}.json"

    def _load(self, doc_id: str) -> list[dict]:
        if doc_id not in self._cache:
            path = self._path(doc_id)
            if path.exists():
                try:
                    self._cache[doc_id] = json.loads(path.read_text(encoding="utf-8")).get("records", [])
                except (OSError, json.JSONDecodeError):
                    self._cache[doc_id] = []
            else:
                self._cache[doc_id] = []
        return self._cache[doc_id]

    def _save(self, doc_id: str) -> None:
        path = self._path(doc_id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"records": self._cache[doc_id]}, indent=1), encoding="utf-8")
        os.replace(tmp, path)

    def record(self, doc_id: str, question: str, standalone_query: str, metrics: dict,
               now: datetime | None = None) -> dict:
        now = now or datetime.now(timezone.utc)
        entry = {
            "timestamp": now.isoformat(),
            "question": question[:300],
            "standalone_query": standalone_query[:300],
            **metrics,
        }
        with self._lock:
            records = self._load(doc_id)
            records.append(entry)
            if len(records) > self.max_records:
                del records[:-self.max_records]
            self._save(doc_id)
        return entry

    def summary(self, doc_id: str) -> dict:
        with self._lock:
            records = list(self._load(doc_id))
        if not records:
            return {
                "doc_id": doc_id,
                "turns_evaluated": 0,
                "averages": None,
                "rewrite_rate": 0.0,
                "rerank_rate": 0.0,
                "strategies": {},
                "recent": [],
            }

        def _avg(key: str) -> float | None:
            vals = [r[key] for r in records if r.get(key) is not None]
            return round(sum(vals) / len(vals), 4) if vals else None

        ret_lat = [r["latency_ms"]["retrieval"] for r in records
                   if isinstance(r.get("latency_ms"), dict) and "retrieval" in r["latency_ms"]]
        tot_lat = [r["latency_ms"]["total"] for r in records
                   if isinstance(r.get("latency_ms"), dict) and "total" in r["latency_ms"]]

        strategies: dict[str, int] = {}
        for r in records:
            st = r.get("query_strategy", "direct")
            strategies[st] = strategies.get(st, 0) + 1

        return {
            "doc_id": doc_id,
            "turns_evaluated": len(records),
            "averages": {
                "overall": _avg("overall"),
                "faithfulness": _avg("faithfulness"),
                "answer_relevance": _avg("answer_relevance"),
                "context_relevance": _avg("context_relevance"),
                "citation_precision": _avg("citation_precision"),
                "citation_coverage": _avg("citation_coverage"),
                "citation_support": _avg("citation_support"),
                "avg_retrieval_ms": round(sum(ret_lat) / len(ret_lat), 1) if ret_lat else None,
                "avg_total_ms": round(sum(tot_lat) / len(tot_lat), 1) if tot_lat else None,
            },
            "rewrite_rate": round(sum(1 for r in records if r.get("query_rewritten")) / len(records), 4),
            "rerank_rate": round(sum(1 for r in records if r.get("reranked_by")) / len(records), 4),
            "strategies": strategies,
            "recent": records[-10:][::-1],
        }


# ==========================
# === Document-grounded eval
# ==========================

def chunk_matches_case(chunk: dict, expected_pages: list[int] | None = None,
                       expected_terms: list[str] | None = None,
                       kind: str = "pdf") -> bool:
    """True if a chunk satisfies a benchmark case's ground truth (by page span or required terms)."""
    if expected_pages and kind == "pdf":
        p_start, p_end = chunk.get("page_start", 1), chunk.get("page_end", 1)
        if any(p_start <= p <= p_end for p in expected_pages):
            return True
    if expected_terms:
        text = chunk.get("text", "")
        if any(term_regex(term).search(text) for term in expected_terms):
            return True
    return False


def relevant_chunk_ids(chunks: list[dict], expected_pages: list[int] | None = None,
                       expected_terms: list[str] | None = None,
                       kind: str = "pdf") -> set[int]:
    """Resolve expected pages / terms into the exact set of relevant chunk indices."""
    rel = set()
    for idx, chunk in enumerate(chunks):
        if expected_pages and kind == "pdf":
            p_start, p_end = chunk.get("page_start", 1), chunk.get("page_end", 1)
            page_hit = any(p_start <= p <= p_end for p in expected_pages)
            if expected_terms:
                term_hit = any(term_regex(t).search(chunk.get("text", "")) for t in expected_terms)
                if page_hit and term_hit:
                    rel.add(idx)
            elif page_hit:
                rel.add(idx)
        elif expected_terms:
            if any(term_regex(t).search(chunk.get("text", "")) for t in expected_terms):
                rel.add(idx)
    # Fallback to page-only if page+term intersection was empty (e.g. paraphrased heading)
    if not rel and expected_pages and kind == "pdf":
        for idx, chunk in enumerate(chunks):
            p_start, p_end = chunk.get("page_start", 1), chunk.get("page_end", 1)
            if any(p_start <= p <= p_end for p in expected_pages):
                rel.add(idx)
    return rel


def build_document_eval_cases(ctx: DocContext, topics: list[dict], path: dict,
                              limit: int = 12) -> list[dict]:
    """Auto-generate a grounded retrieval evaluation suite directly from a document's own concepts,
    definitions, and prerequisite links (covers single-turn, comparative, and multi-turn follow-ups)."""
    cases: list[dict] = []
    if not topics:
        return cases

    # 1. Definition / core concept queries
    for topic in topics[: max(4, limit // 2)]:
        term = topic["term"]
        occ = ctx.term_sentences(term)
        if not occ:
            continue
        defs = [i for i in occ if is_definitional(ctx.sentences[i].text, term)]
        target_idxs = defs[:2] if defs else occ[:2]
        pages = sorted({ctx.sentences[i].page for i in target_idxs})
        cases.append({
            "id": f"def_{len(cases) + 1}",
            "category": "single_turn",
            "question": f"What is {term} and what role does it play?",
            "history": [],
            "expected_pages": pages if ctx.kind == "pdf" else [],
            "expected_terms": [term],
        })
        if len(cases) >= max(4, limit // 2):
            break

    # 2. Comparative / multi-concept queries from prerequisite edges
    for edge in path.get("edges", [])[: max(2, limit // 4)]:
        src, tgt = edge["source"], edge["target"]
        pages = set()
        ev = edge.get("evidence")
        if ev and ev.get("page"):
            pages.add(ev["page"])
        for t in (src, tgt):
            occ = ctx.term_sentences(t)
            if occ:
                pages.add(ctx.sentences[occ[0]].page)
        cases.append({
            "id": f"rel_{len(cases) + 1}",
            "category": "multi_concept",
            "question": f"How does {tgt} relate to or depend on {src}?",
            "history": [],
            "expected_pages": sorted(pages) if ctx.kind == "pdf" else [],
            "expected_terms": [src, tgt],
        })

    # 3. Conversational multi-turn follow-ups (explicitly test query rewriting!)
    edges = path.get("edges", [])
    for edge in edges[: max(2, limit // 4)]:
        src, tgt = edge["source"], edge["target"]
        occ = ctx.term_sentences(src)
        intro_text = ctx.sentences[occ[0]].text if occ else f"The document discusses {src}."
        tgt_occ = ctx.term_sentences(tgt)
        pages = sorted({ctx.sentences[i].page for i in (occ[:1] + tgt_occ[:1])})
        if edge.get("evidence") and edge["evidence"].get("page"):
            pages = sorted(set(pages) | {edge["evidence"]["page"]})
        cases.append({
            "id": f"followup_{len(cases) + 1}",
            "category": "follow_up",
            "question": f"How does it connect to {tgt}?",
            "history": [
                {"role": "user", "content": f"What is {src}?"},
                {"role": "assistant", "content": intro_text},
            ],
            "expected_pages": pages if ctx.kind == "pdf" else [],
            "expected_terms": [src, tgt],
        })

    if not edges and len(topics) >= 2:
        t0 = topics[0]["term"]
        occ = ctx.term_sentences(t0)
        if occ:
            cases.append({
                "id": f"followup_{len(cases) + 1}",
                "category": "follow_up",
                "question": "Can you explain how it works in more detail?",
                "history": [
                    {"role": "user", "content": f"Introduce {t0}."},
                    {"role": "assistant", "content": ctx.sentences[occ[0]].text},
                ],
                "expected_pages": [ctx.sentences[occ[0]].page] if ctx.kind == "pdf" else [],
                "expected_terms": [t0],
            })

    return cases[:limit]
