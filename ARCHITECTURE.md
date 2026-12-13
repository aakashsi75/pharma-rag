# Architecture

GitHub draws the diagrams below automatically from the Mermaid code. Solid boxes are built
and measured. Dashed boxes are planned.

## 1. Ingestion (run once, resumable)

```mermaid
flowchart TD
    A["NCBI E-utilities search"] --> B["download.py: paper IDs"]
    B --> C["PMC Open Access bucket - pmc-oa-opendata"]
    C --> D["data/ - full text .txt and metadata .json"]
    D --> E["ingest.py: cut reference list"]
    E --> F["Split into chunks - 800 characters, 150 overlap"]
    F --> G["Merge very short chunks into the next chunk"]
    G --> H["Embed with all-MiniLM-L6-v2 on GPU - batches of 500"]
    H --> I[("Chroma vector store - chroma_db")]
```

## 2. Query pipeline

```mermaid
flowchart TD
    Q["User question"] --> V["Vector search - top 20"]
    Q --> K["BM25 keyword search - top 20"]
    I[("Chroma vector store")] --> V
    I -. "chunk texts loaded at start-up" .-> B["In-memory BM25 index"]
    B --> K
    V --> R["Reciprocal rank fusion - weights 0.7 vector, 0.3 keyword"]
    K --> R
    R --> X["Cross-encoder reranker bge-reranker-v2-m3 - keep top 4"]
    X --> P["Prompt with the 4 chunks and the question"]
    P --> L["Gemini LLM"]
    L --> O["Answer with cited source files"]
```

## 3. Evaluation

```mermaid
flowchart LR
    T["questions.json - 22 answerable, 10 unanswerable"] --> S["Query pipeline up to the top 4 chunks"]
    S --> J["LLM judge - does a chunk answer the question? YES or NO"]
    J --> C{"Verdict matches expected answer?"}
    C -->|yes| H["Counted correct"]
    C -->|no| W["Printed as WRONG with the retrieved chunks"]
    H --> Z["Score logged in RESULTS.md"]
    W --> Z
```

## 4. Planned backend

```mermaid
flowchart LR
    U["Client"] --> E["Express API - auth, rate limiting, streaming"]
    E --> F["FastAPI RAG service - POST /ask"]
    F --> M["Query pipeline - models and BM25 index loaded once at start-up"]
    M --> Ch[("Chroma")]
    M --> G["Gemini"]

    style E stroke-dasharray: 5 5
    style F stroke-dasharray: 5 5
```

## Component summary

| Component | Choice |
|---|---|
| Data source | PubMed Central Open Access subset |
| Chunking | RecursiveCharacterTextSplitter, 800 / 150 |
| Embeddings | all-MiniLM-L6-v2, 384 dimensions |
| Vector store | Chroma |
| Keyword search | BM25 in memory (rank_bm25) |
| Fusion | Reciprocal rank fusion, k = 60 |
| Reranker | bge-reranker-v2-m3, top 4 of 20 |
| LLM | Gemini |
| Evaluation | LLM judge on a 32-question set |

Known limit: the BM25 index lives in memory and is rebuilt at every start-up, which is the first
thing expected to break when scaling past a few thousand papers. See `RESULTS.md`.
