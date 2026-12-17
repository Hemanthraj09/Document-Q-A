"""Retrieval pieces: page-aware chunking, BM25 keyword search, query transformation,
weighted reciprocal rank fusion, reranking (cross-encoder with sentence-MaxSim fallback),
and chat-context assembly."""

import bisect
import json
import logging
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from analysis import singular, term_regex

log = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*")
_SMALL_TALK = re.compile(
    r"^(?:hi|hello|hey|hiya|yo|thanks|thank you|thank u|thx|ty|ok|okay|cool|great|nice|bye|goodbye"
    r"|good (?:morning|afternoon|evening|night))(?: (?:lexo|there|so much|a lot|again))*$")
_SENTENCE_SPLIT = re.compile(
    r"(?<!\bp\.)(?<!\bpp\.)(?<!\bfig\.)(?<!\bvs\.)(?<!\bdr\.)(?<!\bmr\.)(?<!\bms\.)(?<=[.!?])\s+|\n+",
    re.IGNORECASE,
)

_DOC_DEMONSTRATIVE = re.compile(
    r"\b(?:this|that|these|the)\s+(?:document|doc|pdf|text|paper|article|file|chapter|book|notes?|section|guide)\b",
    re.IGNORECASE,
)
_ANAPHORA = re.compile(
    r"\b(?:it|its|itself|they|them|their|theirs|this|that|these|those|former|latter|above|previous|earlier)\b",
    re.IGNORECASE,
)
_PLURAL_ANAPHORA = re.compile(r"\b(?:they|them|their|theirs|these|those|both)\b", re.IGNORECASE)
_CONTINUATION_START = re.compile(
    r"^(?:and\b|also\b|what about\b|how about\b|elaborate\b|expand on\b|tell me more\b"
    r"|explain (?:more|further|that|this|it)\b|more (?:detail|details|info|information)\b"
    r"|give(?: me)? an? example\b|any examples?\b|how so\b|why so\b|what else\b|anything else\b"
    r"|compare (?:them|both|the two)\b)",
    re.IGNORECASE,
)
_ELLIPTICAL_SHORT = re.compile(
    r"^(?:why|how|when|where|really|example|examples|details|elaborate|continue|more|so|and)\W*$",
    re.IGNORECASE,
)
_QUESTION_PREFIX = re.compile(
    r"^(?:(?:can|could|would|will) you )?(?:please )?"
    r"(?:what (?:is|are|was|were|does|do)|how (?:is|are|does|do|can|to)|why (?:is|are|does|do)"
    r"|when (?:is|are|does|do)|where (?:is|are|does|do)|explain|define|describe|summarize"
    r"|tell me about|talk about|elaborate on|give me an overview of)\s+(?:the\s+|an?\s+)?",
    re.IGNORECASE,
)
_COMPARE_PATTERNS = (
    re.compile(r"\bcompare\s+([^?,.;]+?)\s+(?:and|with|to|vs\.?|versus)\s+([^?,.;]+)", re.IGNORECASE),
    re.compile(r"\b(?:difference|differences|relationship|connection|link|trade-?off)s?\s+between\s+"
               r"([^?,.;]+?)\s+and\s+([^?,.;]+)", re.IGNORECASE),
    re.compile(r"\bhow\s+(?:does|do)\s+([^?,.;]+?)\s+(?:relate to|affect|impact|differ from|compare (?:to|with)"
               r"|work with|interact with|prevent|reduce|cause|minimize|use|help|lead to)\s+([^?,.;]+)", re.IGNORECASE),
    re.compile(r"^([^?,.;]{2,45}?)\s+(?:vs\.?|versus)\s+([^?,.;]{2,45})$", re.IGNORECASE),
)
_COMMON_SHORT_WORDS = {
    "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is", "it",
    "me", "my", "no", "of", "ok", "on", "or", "so", "to", "up", "us", "we",
    "all", "and", "any", "are", "but", "can", "did", "for", "get", "had", "has", "her",
    "him", "his", "how", "its", "let", "may", "new", "not", "now", "off", "old", "one",
    "our", "out", "own", "put", "run", "say", "see", "she", "the", "too", "two", "use",
    "was", "way", "who", "why", "yes", "yet", "you",
}

MAX_SUB_QUERIES = 4
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

QUERY_REWRITE_PROMPT = """You are a search query rewriter for a local document Q&A retrieval system.
Rewrite the user's question into a clear, self-contained search query before it hits the document index, and optionally break complex or comparative questions into 1-3 focused search queries.

Rules:
- Resolve pronouns ("it", "that", "they", "this") and follow-ups using the conversation history.
- Keep the user's exact intent; do NOT answer the question.
- Prefer exact terms from the document concepts list when relevant.
- Keep every query concise (under 25 words).
- Return ONLY a JSON object: {{"standalone": "...", "sub_queries": ["..."]}}
{concepts_block}{history_block}
User question: {question}"""


def _chunk_spans(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    spans, start, n = [], 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            break_point = max(text.rfind('. ', start + chunk_size // 2, end),
                              text.rfind('\n', start + chunk_size // 2, end))
            if break_point > start:
                end = break_point + 1
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e - s > 20:
            spans.append((s, e))
        if end >= n:
            break
        # Start the overlap at a sentence boundary if there is one, else at least on a word boundary.
        window = end - overlap
        boundaries = [i for i in (text.find('. ', window, end), text.find('\n', window, end)) if i != -1]
        if boundaries:
            start = min(boundaries) + 1
        else:
            space = text.find(' ', window, end)
            start = space + 1 if space != -1 else window
    return spans


def chunk_pages(pages: list[str], chunk_size: int = 1000, overlap: int = 200) -> list[dict]:
    """Split the document into overlapping chunks, each tagged with the (1-based) pages it spans."""
    starts, pos = [], 0
    for page in pages:
        starts.append(pos)
        pos += len(page) + 2
    text = "\n\n".join(pages)
    return [{
        "text": text[s:e],
        "page_start": bisect.bisect_right(starts, s),
        "page_end": bisect.bisect_right(starts, e - 1),
    } for s, e in _chunk_spans(text, chunk_size, overlap)]


def tokenize(text: str) -> list[str]:
    return [singular(t) for t in _TOKEN.findall(text.lower()) if len(t) > 1 and t not in ENGLISH_STOP_WORDS]


class BM25:
    """Okapi BM25 over pre-tokenized chunks."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_length = (sum(self.lengths) / len(docs)) if docs else 0.0
        df = Counter(t for tf in self.tfs for t in tf)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: list[str]) -> list[float]:
        terms = list(dict.fromkeys(q for q in query if q in self.idf))
        out = []
        for tf, length in zip(self.tfs, self.lengths):
            score = 0.0
            for t in terms:
                f = tf.get(t)
                if f:
                    norm = 1 - self.b + self.b * length / self.avg_length
                    score += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * norm)
            out.append(score)
        return out

    def top(self, query: list[str], k: int) -> list[int]:
        scores = self.scores(query)
        return [i for i in sorted(range(len(scores)), key=lambda i: -scores[i])[:k] if scores[i] > 0]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60,
                           weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Merge ranked lists: each list contributes weight / (k + rank + 1) for every item it ranks."""
    scores: dict[int, float] = {}
    list_weights = weights if weights is not None else [1.0] * len(rankings)
    for ranking, weight in zip(rankings, list_weights):
        if weight <= 0:
            continue
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + weight / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


# ==========================
# === Query transformation
# ==========================

@dataclass
class QueryPlan:
    """Result of rewriting / decomposing a user question before it hits the retrieval indexes."""
    original: str
    standalone: str
    sub_queries: list[str]
    expanded_terms: list[str] = field(default_factory=list)
    strategy: str = "direct"
    rewritten: bool = False

    def to_dict(self) -> dict:
        return {
            "original": self.original,
            "standalone": self.standalone,
            "sub_queries": list(self.sub_queries),
            "expanded_terms": list(self.expanded_terms),
            "strategy": self.strategy,
            "rewritten": self.rewritten,
        }


def _clean_query(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _dedupe_queries(queries: list[str], limit: int = MAX_SUB_QUERIES) -> list[str]:
    out, seen = [], set()
    for q in queries:
        cleaned = _clean_query(q)
        key = cleaned.lower().rstrip("?.! ")
        if cleaned and key and key not in seen:
            seen.add(key)
            out.append(cleaned)
            if len(out) >= limit:
                break
    return out


def needs_history_rewrite(question: str, history: list[dict] | None) -> bool:
    """True when `question` is a conversational follow-up whose meaning depends on prior turns."""
    if not history or not any(m.get("role") == "user" and not is_small_talk(m.get("content", "")) for m in history):
        return False
    q = _clean_query(question)
    if not q:
        return False
    masked = _DOC_DEMONSTRATIVE.sub(" ", q)
    if _ANAPHORA.search(masked):
        return True
    if _CONTINUATION_START.search(masked):
        return True
    if _ELLIPTICAL_SHORT.match(masked):
        return True
    return False


def _extract_history_anchors(history: list[dict], known_terms: list[str] | None = None) -> list[str]:
    """Extract the most salient topic(s) from recent conversation turns."""
    terms = sorted({t.strip() for t in (known_terms or []) if t and t.strip()}, key=len, reverse=True)
    for role in ("user", "assistant"):
        for msg in reversed(history):
            if msg.get("role") != role:
                continue
            content = _clean_query(msg.get("content", ""))
            if not content or (role == "user" and is_small_talk(content)):
                continue
            if terms:
                matched = []
                for term in terms:
                    if any(term.lower() in m.lower() for m in matched):
                        continue
                    if term_regex(term).search(content):
                        matched.append(term)
                        if len(matched) == 2:
                            break
                if matched:
                    return matched
            if role == "user":
                stripped = _QUESTION_PREFIX.sub("", content).strip(" ?.!,;:")
                stripped = re.sub(r"\b(?:work|works|mean|means|happen|happens|used for|in this document)\s*$",
                                  "", stripped, flags=re.IGNORECASE).strip(" ?.!,;:")
                # Ignore previous turn if it was itself pure anaphora.
                if stripped and not _ELLIPTICAL_SHORT.match(stripped) and not _ANAPHORA.fullmatch(stripped):
                    if len(stripped.split()) <= 10:
                        return [stripped]
                    tokens = tokenize(stripped)
                    if tokens:
                        return [" ".join(tokens[:4])]
    return []


def heuristic_rewrite(question: str, history: list[dict] | None,
                      known_terms: list[str] | None = None) -> str:
    """Resolve follow-up pronouns/ellipses deterministically using chat history (offline fallback)."""
    q = _clean_query(question)
    if not needs_history_rewrite(q, history):
        return q
    anchors = _extract_history_anchors(history or [], known_terms)
    if not anchors:
        return q

    plural = bool(_PLURAL_ANAPHORA.search(q))
    anchor = " and ".join(anchors[:2]) if plural and len(anchors) >= 2 else anchors[0]

    # Mask document-level demonstratives ("this document", "the text") so they aren't overwritten.
    doc_refs: list[str] = []

    def _mask(match: re.Match) -> str:
        doc_refs.append(match.group(0))
        return f"__DOCREF{len(doc_refs) - 1}__"

    working = _DOC_DEMONSTRATIVE.sub(_mask, q)
    replaced = False

    def _sub_possessive(_: re.Match) -> str:
        nonlocal replaced
        replaced = True
        return f"{anchor}'s"

    def _sub_pronoun(_: re.Match) -> str:
        nonlocal replaced
        replaced = True
        return anchor

    working = re.sub(r"\b(?:its|their|theirs)\b", _sub_possessive, working, flags=re.IGNORECASE)
    working = re.sub(r"\b(?:it|itself|that|this|they|them|these|those)\b", _sub_pronoun, working, flags=re.IGNORECASE)
    working = re.sub(r"\b(?:the\s+)?(?:former|latter|above|previous|earlier)\b",
                     _sub_pronoun, working, flags=re.IGNORECASE)

    for i, original_ref in enumerate(doc_refs):
        working = working.replace(f"__DOCREF{i}__", original_ref)

    if not replaced:
        base = working.rstrip("?.! ")
        if re.match(r"^(?:what|how)\s+about\b", base, re.IGNORECASE):
            working = f"{base} in relation to {anchor}?"
        elif re.match(r"^(?:and|also)\b", base, re.IGNORECASE):
            working = f"{base} (regarding {anchor})"
        else:
            working = f"{base} regarding {anchor}"
    return _clean_query(working)


def expand_document_terms(question: str, known_terms: list[str] | None = None) -> tuple[str, list[str]]:
    """Expand unambiguous acronyms (e.g. 'GD' -> 'gradient descent') and long prefixes
    (e.g. 'backprop' -> 'backpropagation') using the document's extracted concept vocabulary."""
    q = _clean_query(question)
    if not q or not known_terms:
        return q, []

    clean_terms = [t.strip() for t in known_terms if t and t.strip()]
    known_lower = {t.lower() for t in clean_terms}

    # Build unambiguous acronym map from multi-word document concepts.
    acronym_candidates: dict[str, list[str]] = {}
    for term in clean_terms:
        words = re.findall(r"[a-z0-9]+", term.lower())
        if 2 <= len(words) <= 5:
            acr = "".join(w[0] for w in words)
            if len(acr) >= 2 and acr not in _COMMON_SHORT_WORDS and acr not in known_lower:
                acronym_candidates.setdefault(acr, []).append(term)
    acronyms = {acr: vals[0] for acr, vals in acronym_candidates.items() if len(vals) == 1}

    # Build unambiguous prefix expansion map for single-word concepts (e.g. backprop -> backpropagation).
    single_concepts = [t for t in clean_terms if len(t.split()) == 1 and len(t) >= 7]

    expanded: list[str] = []
    rewritten = q

    for match in list(re.finditer(r"\b([A-Za-z][A-Za-z0-9]{1,})\b", q)):
        raw_tok = match.group(1)
        tok = raw_tok.lower()
        if tok in acronyms:
            full = acronyms[tok]
            if not term_regex(full).search(rewritten):
                rewritten = re.sub(rf"\b{re.escape(raw_tok)}\b", full, rewritten, count=1)
                if full not in expanded:
                    expanded.append(full)
        elif len(tok) >= 5 and tok not in ENGLISH_STOP_WORDS and tok not in known_lower:
            hits = [c for c in single_concepts
                    if c.lower().startswith(tok) and len(c) > len(tok) + 2 and singular(tok) != singular(c.lower())]
            if len(hits) == 1 and not term_regex(hits[0]).search(rewritten):
                full = hits[0]
                rewritten = re.sub(rf"\b{re.escape(raw_tok)}\b", full, rewritten, count=1)
                if full not in expanded:
                    expanded.append(full)

    return _clean_query(rewritten), expanded


def _trim_clause(clause: str) -> str:
    cleaned = re.sub(r"^(?:the|an?|our|this|that)\s+", "", clause.strip(" ?.!,;:\"'"), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:in|on|for|of|within)\s+(?:this|the)\s+(?:document|text|paper|notes?|pdf)\s*$",
                     "", cleaned, flags=re.IGNORECASE)
    return _clean_query(cleaned)


def decompose_query(question: str, known_terms: list[str] | None = None,
                    limit: int = MAX_SUB_QUERIES) -> list[str]:
    """Break multi-question, comparative, or multi-concept queries into targeted sub-queries."""
    q = _clean_query(question)
    if not q:
        return []
    sub_queries = [q]

    # 1. Explicit multi-question input ("What is X? How does Y stop it?")
    parts = [p.strip() for p in re.split(r"\?\s+", q) if p.strip()]
    if len(parts) > 1:
        first_part = parts[0] + "?"
        sub_queries.append(first_part)
        pseudo_history = [{"role": "user", "content": first_part}]
        for part in parts[1:]:
            clause = part if part.endswith("?") else part + "?"
            resolved = heuristic_rewrite(clause, pseudo_history, known_terms)
            sub_queries.append(resolved)
            pseudo_history.append({"role": "user", "content": resolved})

    # 2. Comparative or relational questions ("Compare X and Y", "How does X reduce Y?")
    for pattern in _COMPARE_PATTERNS:
        m = pattern.search(q)
        if m:
            left, right = _trim_clause(m.group(1)), _trim_clause(m.group(2))
            for side in (left, right):
                if 2 <= len(side) <= 60 and len(side.split()) <= 6:
                    sub_queries.append(side)
            break

    # 3. Multiple distinct document concepts mentioned together
    if known_terms:
        matched: list[str] = []
        for term in sorted({t.strip() for t in known_terms if t and t.strip()}, key=len, reverse=True):
            if any(term.lower() in m.lower() for m in matched):
                continue
            if term_regex(term).search(q):
                matched.append(term)
        if len(matched) >= 2:
            sub_queries.extend(matched[:3])

    return _dedupe_queries(sub_queries, limit=limit)


def should_llm_rewrite(question: str, history: list[dict] | None, bm25_hits: int,
                       mode: str = "auto") -> bool:
    """Decide whether to invoke the local LLM to rewrite/expand this query."""
    mode = (mode or "auto").lower()
    if mode in ("off", "heuristic", "none", "false", "0"):
        return False
    if mode == "always":
        return True
    # auto mode: only pay LLM latency when it genuinely improves retrieval.
    if needs_history_rewrite(question, history):
        return True
    if bm25_hits == 0 and len(tokenize(question)) >= 2:
        return True
    q = _clean_query(question)
    if len(q.split()) >= 14 or q.count("?") >= 2:
        return True
    return False


def build_rewrite_prompt(question: str, history: list[dict] | None = None,
                         known_terms: list[str] | None = None) -> str:
    """Build a compact JSON-mode prompt for LLM query rewriting and decomposition."""
    concepts_block = ""
    if known_terms:
        concepts_block = "\nDocument concepts: " + ", ".join(known_terms[:15]) + "\n"
    history_block = ""
    if history:
        recent = [m for m in history[-4:] if m.get("content")]
        if recent:
            lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {_clean_query(m['content'])[:220]}"
                     for m in recent]
            history_block = "\nRecent conversation:\n" + "\n".join(lines) + "\n"
    return QUERY_REWRITE_PROMPT.format(
        concepts_block=concepts_block,
        history_block=history_block,
        question=_clean_query(question),
    )


def parse_query_rewrite(raw: str) -> tuple[str, list[str]] | None:
    """Parse LLM JSON output `{"standalone": "...", "sub_queries": [...]}` robustly."""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    data = None
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                return None
    if not isinstance(data, dict):
        return None
    standalone = _clean_query(str(data.get("standalone", "")))
    if not 3 <= len(standalone) <= 300:
        return None
    raw_subs = data.get("sub_queries") or []
    subs: list[str] = []
    if isinstance(raw_subs, list):
        for item in raw_subs:
            s = _clean_query(str(item))
            if 2 <= len(s) <= 220:
                subs.append(s)
    return standalone, _dedupe_queries([standalone, *subs], limit=MAX_SUB_QUERIES)


def build_query_plan(question: str, history: list[dict] | None = None,
                     known_terms: list[str] | None = None,
                     llm_result: tuple[str, list[str]] | None = None,
                     mode: str = "auto") -> QueryPlan:
    """Assemble the final pre-index QueryPlan from deterministic and optional LLM transforms."""
    original = _clean_query(question)
    mode = (mode or "auto").lower()
    if mode in ("off", "none", "false", "0"):
        return QueryPlan(original=original, standalone=original, sub_queries=[original],
                         strategy="direct", rewritten=False)

    follow_up = needs_history_rewrite(original, history)

    if llm_result is not None:
        llm_standalone, llm_subs = llm_result
        expanded_standalone, expanded_terms = expand_document_terms(llm_standalone, known_terms)
        candidates = [expanded_standalone, *llm_subs]
        # Preserve original single-turn wording so recall never drops below the raw query.
        if not follow_up:
            candidates.append(original)
        sub_queries = _dedupe_queries(candidates, limit=MAX_SUB_QUERIES)
        rewritten = (expanded_standalone.lower() != original.lower()) or len(sub_queries) > 1 or bool(expanded_terms)
        strategy = "llm_multi_query" if len(sub_queries) > 1 else "llm_rewrite"
        return QueryPlan(
            original=original,
            standalone=expanded_standalone,
            sub_queries=sub_queries,
            expanded_terms=expanded_terms,
            strategy=strategy,
            rewritten=rewritten,
        )

    # Deterministic pipeline: conversational coreference -> concept expansion -> decomposition.
    rewritten_q = heuristic_rewrite(original, history, known_terms)
    history_changed = rewritten_q.lower() != original.lower()
    expanded_q, expanded_terms = expand_document_terms(rewritten_q, known_terms)
    sub_queries = decompose_query(expanded_q, known_terms, limit=MAX_SUB_QUERIES)
    if not follow_up and expanded_terms and original.lower() != expanded_q.lower():
        sub_queries = _dedupe_queries([*sub_queries, original], limit=MAX_SUB_QUERIES)

    rewritten = (expanded_q.lower() != original.lower()) or len(sub_queries) > 1 or bool(expanded_terms)
    if history_changed and len(sub_queries) > 1:
        strategy = "heuristic_rewrite+decomposed"
    elif history_changed:
        strategy = "heuristic_rewrite"
    elif expanded_terms and len(sub_queries) > 1:
        strategy = "concept_expanded+decomposed"
    elif expanded_terms:
        strategy = "concept_expanded"
    elif len(sub_queries) > 1:
        strategy = "decomposed"
    else:
        strategy = "direct"

    return QueryPlan(
        original=original,
        standalone=expanded_q,
        sub_queries=sub_queries or [expanded_q],
        expanded_terms=expanded_terms,
        strategy=strategy,
        rewritten=rewritten,
    )


# ==========================
# === Reranking
# ==========================

def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _calibrate_cosine(sim: float, low: float = 0.15, high: float = 0.80) -> float:
    return max(0.0, min(1.0, (sim - low) / (high - low)))


def _split_chunk_sentences(text: str, max_sentences: int = 16) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT.split(text) if len(s.strip()) >= 12]
    return parts[:max_sentences] if parts else ([text.strip()] if text.strip() else [])


class CrossEncoderReranker:
    """Two-stage neural cross-encoder reranker over (query, passage) pairs."""

    name = "cross-encoder"

    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, device: str = "cpu",
                 max_length: int = 512,
                 scorer: Callable[[list[tuple[str, str]]], list[float]] | None = None,
                 apply_sigmoid: bool = True,
                 local_files_only: bool = False):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.apply_sigmoid = apply_sigmoid
        self._scorer = scorer
        if scorer is None:
            from sentence_transformers import CrossEncoder
            kwargs = {"device": device, "max_length": max_length}
            if local_files_only:
                kwargs["local_files_only"] = True
            self._model = CrossEncoder(model_name, **kwargs)
        else:
            self._model = None

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(query, t) for t in texts]
        if self._scorer is not None:
            raw = self._scorer(pairs)
        else:
            raw = self._model.predict(pairs, show_progress_bar=False)
        scores = [float(s) for s in raw]
        return [_sigmoid(s) for s in scores] if self.apply_sigmoid else scores


class SentenceMaxSimReranker:
    """Offline late-interaction reranker using sentence-level MaxSim + lexical coverage.

    Avoids chunk-embedding dilution (where one relevant sentence is averaged across a 1000-char
    chunk) without needing a separate cross-encoder download.
    """

    name = "sentence-maxsim"
    model_name = "sentence-maxsim"

    def __init__(self, embed_fn: Callable[[list[str]], np.ndarray]):
        self._embed_fn = embed_fn

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        chunk_sentences = [_split_chunk_sentences(t) for t in texts]
        flat = [query]
        spans: list[tuple[int, int]] = []
        for sents in chunk_sentences:
            start = len(flat)
            flat.extend(sents)
            spans.append((start, len(flat)))

        vectors = np.asarray(self._embed_fn(flat), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms
        q_vec = vectors[0]

        q_tokens = list(dict.fromkeys(tokenize(query)))
        q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) >= 2 else set()

        scores: list[float] = []
        for text, (start, end) in zip(texts, spans):
            if end > start:
                sims = (vectors[start:end] @ q_vec).tolist()
                sims.sort(reverse=True)
                max_sim = _calibrate_cosine(sims[0])
                top2_sim = _calibrate_cosine(sum(sims[:2]) / min(2, len(sims)))
            else:
                max_sim = top2_sim = 0.0

            doc_tokens = tokenize(text)
            doc_set = set(doc_tokens)
            lex = (sum(1 for t in q_tokens if t in doc_set) / len(q_tokens)) if q_tokens else 0.0
            bigram_bonus = 0.0
            if q_bigrams and len(doc_tokens) >= 2:
                doc_bigrams = set(zip(doc_tokens, doc_tokens[1:]))
                bigram_bonus = sum(1 for bg in q_bigrams if bg in doc_bigrams) / len(q_bigrams)

            combined = 0.55 * max_sim + 0.20 * top2_sim + 0.18 * lex + 0.07 * bigram_bonus
            scores.append(max(0.0, min(1.0, float(combined))))
        return scores


def create_reranker(model_name: str = DEFAULT_RERANKER_MODEL, device: str = "cpu",
                    embed_fn: Callable[[list[str]], np.ndarray] | None = None,
                    enabled: bool = True, local_files_only: bool = False):
    """Load CrossEncoder reranker, falling back cleanly to SentenceMaxSimReranker if offline."""
    if not enabled:
        return None
    if model_name and model_name.lower() not in ("sentence-maxsim", "maxsim", "fallback"):
        try:
            reranker = CrossEncoderReranker(model_name=model_name, device=device,
                                            local_files_only=local_files_only)
            log.info("Loaded cross-encoder reranker %s on %s", model_name, device)
            return reranker
        except Exception as e:
            log.warning("Cross-encoder '%s' unavailable (%s); falling back to sentence-MaxSim reranker.",
                        model_name, e)
    if embed_fn is not None:
        return SentenceMaxSimReranker(embed_fn)
    return None


def rerank_candidates(query: str, candidates: list[dict], reranker, top_k: int) -> list[dict]:
    """Score fused candidates with `reranker`, attach metadata, and return the top `top_k`."""
    if not candidates:
        return []
    if reranker is None:
        return [{**c, "rerank_score": None, "reranked_by": None} for c in candidates[:top_k]]

    reranker_name = getattr(reranker, "name", "reranker")
    scores = reranker.score(query, [c["text"] for c in candidates])
    max_rrf = max((float(c.get("rrf_score") or 0.0) for c in candidates), default=0.0)
    scored = []
    for cand, raw_score in zip(candidates, scores):
        score = float(raw_score)
        # Preserve hybrid BM25+dense consensus as a mild prior for the offline MaxSim fallback.
        if reranker_name == "sentence-maxsim" and max_rrf > 0:
            rrf_prior = float(cand.get("rrf_score") or 0.0) / max_rrf
            score = 0.78 * score + 0.22 * rrf_prior
        scored.append({
            **cand,
            "rerank_score": round(max(0.0, min(1.0, score)), 4),
            "reranked_by": reranker_name,
        })
    scored.sort(key=lambda c: (-c["rerank_score"], -(c.get("rrf_score") or 0.0)))
    return scored[:top_k]


def source_label(chunk: dict, kind: str, index: int) -> str:
    if kind != "pdf":
        return f"Excerpt {index + 1}"
    a, b = chunk["page_start"], chunk["page_end"]
    return f"p. {a}" if a == b else f"pp. {a}–{b}"


def build_context_block(sources: list[dict]) -> str:
    return "\n\n".join(f"[{s['label']}]\n{s['text']}" for s in sources)


def fit_history(history: list[dict], budget_chars: int) -> list[dict]:
    """Keep the most recent messages that fit the budget, starting on a user turn."""
    kept, used = [], 0
    for message in reversed(history):
        used += len(message["content"])
        if used > budget_chars:
            break
        kept.append(message)
    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    return kept


def is_small_talk(message: str) -> bool:
    """Only whole-message greetings/thanks count; a short question like 'Define overfitting' does not."""
    cleaned = re.sub(r"\s+", " ", re.sub(r"[^a-z ]+", " ", message.lower())).strip()
    return bool(_SMALL_TALK.match(cleaned))


def small_talk_reply(message: str) -> str:
    lower = message.lower()
    if any(w in lower for w in ("thank", "thx")) or re.search(r"\bty\b", lower):
        return "You're welcome. Ask me anything else about the document whenever you're ready."
    if any(w in lower for w in ("bye", "night")):
        return "Good luck with your studying. Your progress on this document is saved."
    if re.match(r"\s*(?:ok|okay|cool|great|nice)\b", lower):
        return "Sounds good. What would you like to explore next?"
    return "Hey! I'm Lexo, your document analyst. Ask me anything about the document you've uploaded."
