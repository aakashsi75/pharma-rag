# Results log

RAG system over PubMed Central open-access papers (mostly metformin, type 2 diabetes,
prediabetes and metabolism). Every number below was measured on my laptop
(GTX 1650 4 GB, 24 GB RAM, Windows). Items marked **[fill in]** are numbers I did not
record at the time.

## 1. Pipeline

| Stage | Choice |
|---|---|
| Source | PMC Open Access bucket (`pmc-oa-opendata`), papers found with NCBI E-utilities |
| Loading | `.txt` full text, reference list cut at the last `References` heading |
| Chunking | `RecursiveCharacterTextSplitter`, 800 characters, 150 overlap, chunks of 200 characters or less merged into the next chunk of the same paper |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector store | Chroma, persisted to disk |
| Keyword search | BM25 (`rank_bm25`), in memory, built over all chunks at start-up |
| Fusion | Reciprocal rank fusion (k = 60), weights 0.7 vector / 0.3 keyword, 20 candidates |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder, keeps the top 4 of 20 |
| Answering LLM | `gemini-3.8-flash` |
| Judge LLM | `gemini-3.5-flash-lite` |

## 2. Corpus and ingestion

| Item | Value |
|---|---|
| Papers | about 1,000 |
| Chunks stored | 118,600 |
| Unique chunks | 116,068 (2,532 duplicates, about 2 percent) |
| Embedding speed, CPU | about 25 chunks/s (500 chunks per 20 s) |
| Embedding speed, GPU | about 160 chunks/s (33,996 chunks in 211 s, measured in the model comparison) |
| Full 1,000-paper ingestion time | **[fill in]** |

Duplicates are removed after retrieval, because the fusion step merges chunks with identical
text. Source of the duplicates (repeated text inside papers vs shared boilerplate) was **not investigated**.

## 3. How retrieval is evaluated

1. **Paper-level answer key** (early version): a question passes if a chunk from a listed
   paper appears in the top 4. Problem: several papers can answer the same question, so
   correct results were marked as misses and the key had to be edited by hand.
2. **LLM judge** (current): the judge sees the question and the top 4 chunks and answers
   YES or NO to "does at least one passage directly answer the question". No paper labels needed.
   Unanswerable questions carry `"expect_answer": false`, and a NO counts as correct for them.

Score = questions where the judge's verdict matched the expectation.

## 4. Experiment log

All runs: top 4 chunks after reranking, same judge unless noted.

| # | Corpus | Setup | Question set | Result |
|---|---|---|---|---|
| 1 | about 40 papers | vector search, k=4, no reranker, paper-key eval | 10 questions | 8/10 |
| 2 | about 40 papers | + answer key fixed (accepted a second valid paper) | 10 questions | 9/10 |
| 3 | about 40 papers | + merged heading-only chunks, bge reranker | 10 questions | 9/10, remaining miss was a real retrieval miss |
| 4 | about 40 papers | LLM judge, vector + rerank | 10 answerable + 3 unanswerable | 10 found, 3/3 rejected |
| 5 | 1,000 papers | vector, k=20, rerank, judge | same 13 | 9 found (of 10), 3/3 rejected |
| 6 | 1,000 papers | hybrid 0.7/0.3, k=20, rerank, judge | same 13 | **10 found (of 10), 3/3 rejected** |
| 7 | 1,000 papers | hybrid 0.7/0.3, k=20, rerank, judge | new set of 32 (22 answerable, 10 unanswerable) | 30/32, then 31/32 on a rerun |

Notes on the table:

- Run 7 was executed twice with the same retrieval settings and scored 30 and 31. Whether
  anything else changed between the two runs: **[fill in]**. If nothing changed, this is
  judge variance of about one question, so differences of one question between setups are noise.
- Both misses in run 7 were answerable questions. All 10 unanswerable questions were rejected in both runs.
- **Vector-only on the 32-question set has not been run yet**, so the benefit of hybrid search
  is shown by run 5 vs 6 only (9 vs 10 on 10 questions), which is within noise.

## 5. Embedding model comparison (partial)

Test on 301 papers (33,996 chunks), rank of the chunk containing a known answer phrase:

| Model | Time to embed | Prediabetes question | IFG vs IGT question |
|---|---|---|---|
| all-MiniLM-L6-v2 | 211 s | rank 2 | not in top 100 |
| bge-base-en-v1.5 | not completed | - | - |
| bge-m3 | not completed | - | - |

The IFG vs IGT result may be a test artefact: the answer phrase can be split across two chunks,
which would make the check fail whatever the model does. The same prediabetes passage was
missed in the full 118,600-chunk database, which suggests that more chunks competing for the
top slots hurt retrieval. I stopped the comparison because of the time cost, so there is no
evidence yet for or against switching embedding models.

## 6. Scaling estimates (not measured at scale)

| | 1,000 papers (measured) | 5,000 papers | 50,000 papers |
|---|---|---|---|
| Chunks | 118,600 | about 590,000 | about 5.9 million |
| GPU embedding time at 160 chunks/s | about 12 min | about 1 hour | about 10 hours |

The in-memory BM25 index is the first thing expected to break. RAM used by it at 1,000 papers:
**[fill in]**. Plan: measure at 1k, 2.5k and 5k papers and extrapolate.

## 7. Known issues

- **Boilerplate chunks** (journal header, license, keywords, funding) match topic words and take
  top-4 slots. Seen in the retrieved chunks for the failed BCG/bladder cancer question.
  A filter at retrieval time and stripping them at ingestion are both untested.
- **Table and number-heavy chunks** are retrieved for unrelated questions (Brazil statistics, drug
  concentration tables). The judge rejected them, but they waste slots.
- **Encoding damage** in some papers (`\x9f` characters, dashes turned into other symbols).
- **Judge strictness.** "What differences were observed" questions need information spread over
  several chunks and can get a NO even when the corpus covers them. I kept the strict YES/NO judge
  so that unanswerable questions stay rejected.
- **Judge variance** of about one question between identical runs; the judge and the answering
  model come from the same model family.
- **Free-tier limits** on the Gemini API: the judge run needs a 5 second pause per question.
- **Question sets** are small (32 questions) and the answerable labels were written without
  checking the corpus first.

## 8. Not measured yet

- Faithfulness of the final answers (every claim supported by the retrieved chunks).
- Vector-only and different weights (1/1, 0.3/0.7) on the 32-question set.
- Query latency, split into retrieval, reranking and judge or LLM time.
- Larger synthetic question set generated from random chunks.

## 9. Reproduce

```
python download.py       # fetch papers into data/
python ingest.py         # chunk and embed into chroma_db/ (resumable)
python ask.py            # ask one question with citations
python eval.py           # run the 32-question judge evaluation
```
