# RAG From Scratch — Production-Grade Hybrid Retrieval & Evaluation Pipeline

A modular, framework-free Retrieval-Augmented Generation (RAG) system built from first principles using **Python**, **ChromaDB**, **BM25 + Reciprocal Rank Fusion (RRF)**, **Gemini API**, **Ragas**, **Streamlit**, and **Docker**.

Instead of hiding core mechanics behind high-level orchestration frameworks, every stage—PDF extraction, paragraph-aware chunking with overlap, batched embedding with rate-limit backoff, hybrid retrieval, strict citation grounding, refusal guards, and quantitative evaluation—is implemented and tested explicitly.

## Architecture

```mermaid
flowchart LR
    PDF[PDF Documents] --> ING[pdfplumber Loader &<br/>Overlap Chunker]
    ING --> EMB[Gemini Embedder<br/>3072-dim + Retry]
    EMB --> VDB[(ChromaDB<br/>Persistent HNSW)]
    ING --> BM25[(BM25Okapi<br/>In-Memory Index)]

    Q[User Query] --> VS[Vector Search<br/>Cosine Similarity]
    Q --> KS[BM25 Search<br/>Lexical Matching]
    VDB --> VS
    BM25 --> KS

    VS --> RRF[Reciprocal Rank Fusion<br/>k = 60]
    KS --> RRF
    RRF --> PROMPT[Strict Grounding Prompt<br/>+ Metadata Citations]
    PROMPT --> LLM[Gemini LLM<br/>temp = 0.0 + 429/503 Retry]
    LLM --> GUARD{Refusal Guard<br/>INSUFFICIENT_CONTEXT?}
    GUARD -- Yes --> REF[Clean Refusal<br/>No Citations]
    GUARD -- No --> ANS[Grounded Answer<br/>+ Page Citations]
```

## Evaluation Results (Vector-Only vs. Hybrid RRF)

Evaluated on a custom **30-question golden dataset** (`data/eval/eval_dataset.json`) built from OpenAI's *A Practical Guide to Building Agents*:
- **25 answerable questions** covering factual lookups, exact terminology, and multi-chunk comparisons.
- **5 unanswerable out-of-domain questions** to measure hallucination resistance (**Refusal Accuracy**).

| Metric | Vector-Only | Hybrid (RRF) | Delta |
| :--- | :---: | :---: | :---: |
| **Context Recall** (Ragas) | `0.8000` | **`0.8800`** | **`+0.0800`** |
| **Faithfulness** (Ragas) | `0.9440` | **`1.0000`** | **`+0.0560`** |
| **Context Precision** (Ragas) | `0.7562` | `0.7333` | `-0.0229` |
| **Refusal Accuracy** (5 unanswerable) | `1.0000` (5/5) | **`1.0000`** (5/5) | `0.0000` |
| **False Refusals** (25 answerable) | `1/25` | **`0/25`** | **`-1`** |
| **Avg Latency (sec)** | `2.66s` | `4.54s`* | `+1.88s` |

*\*Note on Latency: In-memory BM25 over 76 chunks executes in under 1 ms. The higher average latency in the Hybrid run was caused by transient Gemini Free Tier API variance, including a single automatic 20-second `503 UNAVAILABLE` retry on `q11`.*

### Key Engineering Takeaways

1. **Why Hybrid Search Matters:** Vector-only search missed exact architectural terms in multi-concept queries (causing 1 false refusal and lower recall). Combining BM25 with semantic search via RRF boosted Context Recall by **+8%** and pushed Faithfulness to **1.00**.
2. **Recall vs. Precision Trade-off:** RRF slightly reduced Context Precision (`-2.3%`) because lexical matches occasionally pull superficially overlapping chunks into top-5. Adding a **Cross-Encoder Reranker** after RRF is the natural next step to recover precision without sacrificing recall.
3. **Data Quality Bottlenecks:** Two-column diagram text in PDFs (e.g., page 17) introduced minor sentence fragmentation during extraction—highlighting why layout-aware PDF parsing directly impacts retrieval quality.
4. **Resilience in Production:** Implemented checkpointed inference (resuming per question on disk) and automatic exponential backoff for both `429` rate limits and transient `503` server spikes.

## Project Structure

```text
rag-from-scratch/
├── app.py                          # Streamlit UI (Chat + Ragas Benchmark Dashboard)
├── Dockerfile
├── docker-compose.yml
├── data/
│   ├── raw/                        # Source PDF documents
│   └── eval/                       # 30-question dataset, checkpoints & Ragas reports
├── src/
│   ├── ingestion/                  # PDF loading & paragraph-aware chunking
│   ├── retrieval/                  # Gemini embedder, ChromaDB store, BM25 + RRF retriever
│   ├── generation/                 # Strict grounding prompt, LLM client, RAG pipeline
│   └── evaluation/                 # Checkpointed inference runner & Ragas evaluator
└── tests/                          # Offline CI unit tests (no API key required)
```

## Quick Start

### 1. Local Setup

```bash
git clone [https://github.com/vALPEREN00/rag-from-scratch.git](https://github.com/vALPEREN00/rag-from-scratch.git)
cd rag-from-scratch

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file based on `.env.example`:

```env
GEMINI_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=gemini-embedding-001
```

Build the vector index (if `chroma_db/` is not already populated) and launch the UI:

```bash
python -m src.retrieval.vector_store
streamlit run app.py
```

### 2. Run with Docker Compose

```bash
docker compose up --build
```

Open `http://localhost:8501` in your browser.

### 3. Run Tests & Evaluation

```bash
# Run offline unit test suite
python -m pytest

# Run checkpointed Vector & Hybrid inference on the 30-question dataset
python -m src.evaluation.run_inference --mode both --sleep 2.5

# Run Ragas scoring & generate summary_report.json
python -m src.evaluation.evaluate_ragas --mode hybrid
```

## Future Improvements

- Add a Cross-Encoder reranking stage (`bge-reranker` / Cohere Rerank) post-RRF to improve Context Precision.
- Integrate layout-aware PDF parsing (e.g., Docling / Marker) to cleanly handle multi-column diagrams and tables.
- Add live PDF upload & incremental indexing directly from the Streamlit sidebar.