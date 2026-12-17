# Visual Document Q&A

📄 **An offline study engine with production local RAG.** Ask questions with pre-index query rewriting, hybrid search + cross-encoder reranking, page citations, and live faithfulness/citation metrics; explore an evidence-backed concept map, follow a prerequisite learning path, and quiz yourself on what you haven't mastered yet. Everything runs locally: FastAPI, ChromaDB, sentence-transformers, and Ollama (`phi3`).

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.143-green?logo=fastapi&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-phi3-black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-orange)

---

## ✨ What makes it different

- **Production local RAG.** Questions pass through pre-index query rewriting (multi-turn follow-up resolution, document acronym/shorthand expansion, and comparative decomposition), two-stage hybrid retrieval (multi-query dense + BM25 → weighted RRF → CPU cross-encoder reranker with offline MaxSim fallback), and live per-answer faithfulness & citation verification.
- **Measured, not generated.** Concept importance is a transparent four-signal score. Click a concept to see its score breakdown, its definition (with page number) and where it appears; click a link to see the exact sentences where two concepts meet.
- **A learning path built from the text.** Concepts are ordered so prerequisites come first, using what each definition relies on and explicit statements like *"X is a type of Y"* or *"X relies on Y"*.
- **It tracks what you know.** Per-concept mastery with spaced repetition (SM-2). Quizzes target important concepts you haven't mastered, wait until you know their prerequisites, and grade your answer against the document.
- **The LLM only nominates.** The local model suggests concepts, but anything it names that isn't in the document is rejected, and every concept is scored by the same measurement engine.
- **Works without the LLM.** If Ollama is down, you still get the concept map, learning path, deterministic query rewriting, hybrid retrieval + Sentence-MaxSim reranking, offline RAG ablation benchmarks, and fill-in-the-blank quizzes graded by exact match.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / TXT] --> B[PyMuPDF text +<br/>font-size headings]
        B --> C[Clean: headers, page numbers,<br/>TOC lines, reflow]
        C --> D[Page-aware chunks<br/>1000 / 200]
        D --> E[MiniLM embeddings<br/>CPU]
        E --> F[(ChromaDB<br/>per document)]
    end
    subgraph Chat
        Q[Question + History] --> QR[Query Rewriting,<br/>Expansion & Decomposition]
        QR --> G[Multi-query Dense top-20<br/>+ BM25 top-20 → Weighted RRF]
        F --> G
        G --> RR[Cross-Encoder Reranker<br/>top-15 → top-5]
        RR --> I[Ollama phi3<br/>streamed via SSE]
        I --> EV[Online RAG Metrics:<br/>Faithfulness, Relevance, Citations]
    end
    subgraph Concepts
        C --> J[TF-IDF nominates candidates]
        J --> K[Composite score:<br/>frequency, spread,<br/>headings, PageRank]
        K --> L[Concept graph +<br/>evidence drawer]
        K --> M[Prerequisite DAG<br/>learning path]
        I -. nominates .-> K
    end
    subgraph Learning
        M --> N[Quiz targeting]
        N --> O[Grade: LLM +<br/>embedding similarity]
        O --> P[(Mastery + SM-2<br/>schedule)]
    end
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+ (tested on 3.14)
- [Ollama](https://ollama.com) with `phi3` pulled (optional, but needed for written answers)

### Setup

```bash
git clone https://github.com/Hemanthraj09/Document-Q-A.git
cd Document-Q-A
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt

ollama pull phi3
ollama serve                     # in a separate terminal

uvicorn main:app --reload
```

Open **[http://localhost:8000](http://localhost:8000)**. Copy `.env.example` to `.env` to change any settings.

---

## 🔍 How it works

### Ingestion
PyMuPDF extracts each page's text and tiers headings by font size relative to the body text (H1 > 1.6×, H2 > 1.3×, H3 > 1.15×). The text is cleaned: lines repeated on >30% of pages (running headers and footers), page numbers, dates, URLs and table-of-contents or index lines are removed, and hard-wrapped lines are rejoined. It's then split into 1000-character chunks with 200 characters of overlap, snapped to sentence boundaries, with each chunk tagged with the pages it spans. Chunks are embedded with `all-MiniLM-L6-v2` on the CPU and stored in their own ChromaDB collection. The document record is saved to `data/docs/`, so a restart loses nothing, and uploading the same file again reopens it with your progress.

### Chat (Production RAG)
Every question passes through a three-stage production RAG pipeline before and after generation:
1. **Pre-index Query Transformation** — Before hitting ChromaDB or BM25, conversational follow-ups (*"How does it prevent overfitting?"*, *"Give me an example"*) are rewritten into standalone queries using chat history, document acronyms/shorthand (*GD*, *NN*, *backprop*) are expanded from the document's concept map, and comparative or multi-part questions are decomposed into focused sub-queries. In `auto` mode (default), Ollama `phi3` handles follow-ups and zero-BM25 lexical mismatches in JSON mode, with a fast deterministic fallback when Ollama is offline.
2. **Two-Stage Hybrid Retrieval + Reranking** — Each sub-query retrieves top-20 semantic candidates (ChromaDB) and top-20 BM25 keyword candidates, fused with weighted reciprocal rank fusion (`k = 60`). The top-15 fused candidates are then jointly scored by a CPU cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, with an automatic offline sentence-level MaxSim fallback if uncached) to pick the best 5 excerpts, each labelled with its pages (`[p. 4]`).
3. **Grounded Streaming + Live RAG Evaluation** — Lexo answers strictly from those excerpts and cites them; conversation history is trimmed to fit `num_ctx`. Once streaming finishes, lightweight per-turn RAG metrics (**Faithfulness**, **Answer Relevance**, **Context Relevance**, **Citation Precision/Coverage/Support**) are computed, persisted to `data/metrics/`, and surfaced in the chat UI alongside each answer.

### RAG evaluation & ablation
- **Online quality telemetry:** Every streamed answer emits a collapsible **RAG Quality** scorecard in the chat UI and records rolling per-document stats at `GET /documents/{id}/rag-metrics` (faithfulness claim ratio, answer/context relevance, citation precision & coverage, unmatched citation warnings, rewrite rate, and retrieval latency).
- **Offline retrieval ablation:** `POST /documents/{id}/evaluate` and `python eval_rag.py` compare five pipeline stages (`dense`, `bm25`, `hybrid_rrf`, `hybrid_rerank`, `production_rag`) on `Hit@K`, `Recall@K`, `Precision@K`, `MRR`, `NDCG@K`, and `Context Precision@K`. When no custom dataset is supplied, grounded single-turn, comparative, and multi-turn follow-up cases are auto-generated directly from the document's extracted definitions and prerequisite links.

Built-in 16-page benchmark (`python eval_rag.py --local-only --k 3`, offline `sentence-maxsim` fallback):

| Pipeline | Hit@3 | Recall@3 | Prec@3 | MRR | NDCG@3 | Context Prec |
|----------|------:|---------:|-------:|----:|-------:|-------------:|
| `dense` | 1.000 | 0.845 | 0.452 | 0.964 | 0.867 | 0.964 |
| `bm25` | 1.000 | 0.893 | 0.559 | 0.929 | 0.879 | 0.917 |
| `hybrid_rrf` (v5.0) | 1.000 | 0.893 | 0.500 | 0.964 | 0.901 | 0.964 |
| **`production_rag` (v5.1)** | **1.000** | **0.964** | **0.548** | **1.000** | **0.967** | **0.988** |

*(Biggest gains on multi-turn follow-ups: NDCG@3 `0.847 → 0.980`, MRR `0.875 → 1.000`; and shorthand/acronym queries: NDCG@3 `0.806 → 1.000`.)*

### Concept engine
TF-IDF over heading-based sections nominates candidate terms. Fragments of longer terms ("descent" inside "gradient descent") are dropped. Each concept is then scored:

```
importance = (0.30 × frequency       TF-IDF, normalised
            + 0.25 × spread          share of sections that mention it
            + 0.20 × heading_weight  H1 = 1.0, H2 = 0.67, H3 = 0.5
            + 0.25 × centrality)     PageRank on the co-occurrence graph
            × multipliers            defined explicitly ×1.3, near a figure/table ×1.2,
                                     worked examples ×1.15, endorsed by the LLM ×2
```

Scores are scaled so the top concept is 100%.

| Tier | Score | Colour |
|------|-------|--------|
| Core | > 0.55 | 🔵 Blue |
| Supporting | 0.30 – 0.55 | 🟡 Yellow |
| Minor | ≤ 0.30 | ⚪ Grey |

### LLM refinement
After the graph renders, a background request sends phi3 a digest of the whole document: the outline plus an excerpt from every section, within 8000 characters. Ollama's JSON mode returns the model's suggested concepts. Suggestions that don't occur in the text are rejected and listed in the UI. Accepted ones are measured like any other concept and get a ×2 endorsement before re-ranking (top 25).

### Learning path
An edge *A → B* ("learn A first") is added when B's definition uses A and A was introduced earlier, when a sentence states the dependency ("B is a type of A", "B relies on A"), or when B is a more specific version of A ("neural network" → "network"). Low-importance concepts never act as prerequisites. Cycles are broken by removing the weakest edge, a transitive reduction removes redundant edges, and a topological sort puts concepts that unlock the most others first. Every edge links to the sentence that justifies it.

### Mastery and quizzes
Each concept tracks mastery (an exponential moving average of quiz scores, mastered at ≥ 80%) and an SM-2 review schedule. The next quiz goes to the concept with the highest *importance × (1 − mastery) × due-for-review × prerequisites-ready*. Questions are written by the LLM from the concept's evidence, with a fill-in-the-blank fallback taken straight from the text when the LLM is unavailable. Free-text answers are graded as 0.6 × LLM judgement + 0.4 × embedding similarity to the reference answer. Asking about a concept in chat marks it as explored.

---

## 📡 API

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Web UI |
| `/health` | GET | Status: Ollama reachability, active reranker type/model, query rewrite mode |
| `/upload-pdf` | POST | Extract, clean, chunk and index a PDF |
| `/ingest` | POST | Index pasted text or a `.txt` file |
| `/analyze` | POST | Concept graph, learning path and mastery for a document |
| `/analyze-llm` | POST | Background LLM refinement (SSE) |
| `/chat-stream` | POST | Query rewriting, hybrid search + reranking, cited answer & RAG metrics (SSE) |
| `/documents/{id}/rag-metrics` | GET | Rolling online RAG quality telemetry (faithfulness, relevance, citations, latency) |
| `/documents/{id}/evaluate` | POST | Offline retrieval ablation (`dense` vs `bm25` vs `hybrid_rrf` vs `hybrid_rerank` vs `production_rag`) |
| `/documents/{id}/concept?term=` | GET | Evidence for one concept |
| `/documents/{id}/relation?a=&b=` | GET | Evidence for a link between two concepts |
| `/documents/{id}/mastery` | GET | Mastery state for every concept |
| `/documents/{id}/quiz` | POST | Next quiz question (optionally for a chosen concept) |
| `/documents/{id}/quiz/{quiz_id}/answer` | POST | Grade an answer and update mastery |

---

## ⚙️ Configuration

Copy `.env.example` to `.env` to customize local models and RAG pipeline behavior:

| Variable | Default | Purpose |
|----------|---------|---------|
| `OLLAMA_MODEL` | `phi3:latest` | Local Ollama model for chat, topic nomination, quizzes, and LLM query rewrites |
| `OLLAMA_NUM_CTX` | `4096` | Context window sent to Ollama |
| `EMBED_DEVICE` | `cpu` | Device for embeddings and reranker (`cpu` preserves GPU VRAM for Ollama) |
| `QUERY_REWRITE_MODE` | `auto` | Pre-index query transformation mode: `auto`, `always`, `heuristic`, or `off` |
| `QUERY_REWRITE_TIMEOUT` | `15` | Timeout (seconds) for LLM query rewriting before deterministic fallback |
| `RERANK_ENABLED` | `true` | Enable second-stage reranking over top fused candidates |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model (falls back to offline `sentence-maxsim` if uncached/offline) |
| `RERANK_CANDIDATES` | `15` | Number of RRF candidates scored by the reranker before selecting top-5 |
| `RERANK_LOCAL_ONLY` | `false` | Set `true` to skip HuggingFace network checks and use cached/offline fallback only |

---

## 🧪 Tests & Evaluation

```bash
pytest                                       # 58 unit tests: analysis, path, mastery, retrieval, RAG eval
python eval_rag.py                           # offline RAG ablation benchmark (16-page built-in corpus)
python eval_rag.py --local-only --k 3        # run completely offline using cached/fallback models
python eval_rag.py --pdf notes.pdf --json out.json  # auto-benchmark any PDF and export JSON report
python test_endpoints.py                     # live smoke test against a running server
```

---

## 📁 Project Structure

```
Document-Q-A/
├── main.py            # FastAPI app: endpoints, storage, Ollama calls
├── analysis.py        # Cleaning, sections, sentences, concept-importance engine, LLM merge
├── learning.py        # Evidence lookups and the prerequisite learning path
├── mastery.py         # Mastery tracking, SM-2 scheduling, quiz targeting and grading
├── rag.py             # Page-aware chunking, BM25, query rewriting, weighted RRF, reranking, chat context
├── rag_eval.py        # Retrieval IR metrics, faithfulness/relevance/citation eval, telemetry store
├── eval_rag.py        # CLI ablation benchmark runner (dense vs BM25 vs RRF vs rerank vs full RAG)
├── index.html         # UI: chat with query rewrites & RAG scorecard, D3 concept graph, evidence drawer, path, quiz
├── static/            # D3 v7 (served locally so the UI works offline)
├── tests/             # pytest suite (analysis, learning, mastery, rag, rag_eval)
├── test_endpoints.py  # manual smoke test
├── .env.example       # configuration reference
└── requirements.txt
```

---

## ⚙️ Hardware

Tested on an NVIDIA RTX 4050 Laptop GPU (6 GB VRAM). `phi3` (2.2 GB) fits entirely on the GPU at ~12 tokens/s; both the embedding model (`all-MiniLM-L6-v2`) and cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) are pinned to the CPU (`EMBED_DEVICE=cpu`) to avoid VRAM contention.

---

## 📝 License

MIT License

## 👤 Author

**Hemanth Raj** — [GitHub](https://github.com/Hemanthraj09)
