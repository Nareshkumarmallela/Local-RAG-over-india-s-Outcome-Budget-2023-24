# Local RAG over India's Outcome Budget 2023-24

Ask questions in plain English about the Government of India's **Outcome Budget 2023-24** and get answers drawn only from the document, with page-level citations. Everything runs on your own machine: no OpenAI or Anthropic key, no cloud calls, no cost per query.

![Evaluation results](images/eval_results.svg)

## Example output

Real answers from `python ask.py`, taken from the query log:

```
> What is the financial outlay for PM-KISAN in 2023-24?

The financial outlay for Pradhan Mantri Kisan Samman Nidhi (PM-KISAN) in 2023-24 is Rs 60,000 crores [1].

Sources:
 [1] Outcome.pdf, page 10 (distance 0.257)
 [2] Outcome.pdf, page 178 (distance 0.267)
 [3] Outcome.pdf, page 209 (distance 0.271)
 [4] Outcome.pdf, page 271 (distance 0.274)
```

```
> Which is larger, the outlay for urea subsidy or the outlay for food subsidy to FCI?

The outlay for urea subsidy is 1,31,100.12 crores [4]. The outlay for food subsidy
to FCI is 1,37,207 crores [3]. Therefore, the outlay for food subsidy to FCI is larger.
```

```
> What is the capital of Brazil?

I could not find that in the provided documents.
```

In the Streamlit app, follow-up questions are rewritten before searching. After *"what is budget allocation for women safety"*, the follow-up *"what about men?"* was searched as *"What is the budget allocation for men's safety?"*, and correctly refused.

## How it works

```mermaid
flowchart LR
    subgraph Ingest["ingest.py (run once)"]
        A[docs/Outcome.pdf] --> B[Load pages<br/>pypdf]
        B --> C[Split into ~1,000-char chunks]
        C --> D[Embed<br/>nomic-embed-text]
        D --> E[(ChromaDB<br/>cosine)]
    end
    subgraph Query["ask.py / app.py"]
        Q[Question] --> R[Rewrite follow-up<br/>as standalone]
        R --> S[Top-k search]
        E --> S
        S --> T{Any chunk within<br/>MAX_DISTANCE?}
        T -- no --> U[Refuse]
        T -- yes --> V[Llama 3.1 8B<br/>temperature 0]
        V --> W[Answer with citations<br/>1, 2 ...]
    end
```

Two design choices keep the answers honest:

- **A distance threshold before the LLM is called.** If no chunk is close enough to the question, the model never sees it and the app refuses instead of guessing.
- **A strict system prompt.** The model may use only the supplied context, must quote figures exactly, and must cite the chunks it used.

The 280-page PDF produces 529 chunks after tiny header and footer fragments are dropped.

## Tech stack

| Part | Tool |
|---|---|
| LLM | Llama 3.1 8B via [Ollama](https://ollama.com) |
| Embeddings | `nomic-embed-text` via Ollama |
| Vector store | ChromaDB (persisted to `chroma_db/`) |
| Orchestration | LangChain (`langchain-ollama`, `langchain-chroma`) |
| PDF / DOCX loading | pypdf, docx2txt |
| Chat UI | Streamlit |
| Logging | Python `logging` with a rotating file + JSONL query log |

## Project structure

```
.
├── config.py          # every tunable setting: paths, models, chunking, k, threshold, prompts
├── core.py            # store, LLM, chains, retrieve(), ask(), condense()
├── ingest.py          # builds the vector store from docs/
├── ask.py             # command-line Q&A (interactive or one-shot)
├── app.py             # Streamlit chat UI with follow-up questions and source viewer
├── evaluate.py        # retrieval (Recall@k, MRR) and answer-quality evaluation
├── eval_set.json      # questions with expected answers / pages
├── logging_setup.py   # console + rotating file logging
├── query_log.py       # one JSON line per question in logs/queries.jsonl
├── requirements.txt
├── images/            # charts used in this README
└── docs/
    └── Outcome.pdf    # the source document
```

`chroma_db/` and `logs/` are created at runtime and are not tracked in git.

## Setup

**Prerequisites:** Python 3.10+ and [Ollama](https://ollama.com/download).

1. Pull the two models (about 5 GB in total):

   ```bash
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
   ```

2. Clone the repo and install dependencies:

   ```bash
   git clone https://github.com/Nareshkumarmallela/Local-RAG-over-india-s-Outcome-Budget-2023-24.git
   cd Local-RAG-over-india-s-Outcome-Budget-2023-24
   python -m venv .venv
   ```

   Activate it, then install:

   ```bash
   # Windows (PowerShell)
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

3. Build the vector store (run again whenever `docs/` changes):

   ```bash
   python ingest.py          # add or update
   python ingest.py --reset  # wipe and rebuild from scratch
   ```

   Chunk IDs are a hash of source, position and text, so re-running overwrites rather than duplicates.

## Usage

**Command line**

```bash
python ask.py                                   # interactive, type 'exit' to quit
python ask.py "budget allocation for health"    # one question, then exit
```

**Web chat**

```bash
streamlit run app.py
```

The sidebar lets you change `k` and the distance threshold live and view the retrieved text. Follow-up questions such as "and for education?" are rewritten into standalone questions before searching, using the conversation history.

**Evaluation**

```bash
python evaluate.py --retrieval   # fast: Recall@k and MRR against expected pages
python evaluate.py               # also grades every answer with the LLM as judge
```

Cases with `"expected_answer": "NOT_IN_DOCS"` check that the system refuses questions the document cannot answer.

## Results

`eval_set.json` holds 37 questions: 32 that the document answers (scheme outlays, physical targets, document metadata, one multi-step comparison) and 5 that it does not (out-of-scope, wrong year, actual spending). The answers from the latest run in the query log were graded against the expected answers and pages.

| Metric | Result |
|---|---|
| Correct answers | 27 / 37 (73%), plus 1 partial |
| Out-of-scope questions refused | 5 / 5 |
| Retrieval Recall@4 (expected page in top 4) | 25 / 32 (78%) |
| Median retrieval time | 2.1 s |
| Median generation time | 41 s on a CPU-only laptop |

What the failures show:

- **7 of the 10 misses were retrieval failures.** The page with the answer was not in the top 4, so the model had nothing to answer from. Better retrieval (see Roadmap) is the biggest lever.
- **2 refusals happened with the right page retrieved** (food subsidy to FCI, PM-KUSUM). The figures sit in tables that pypdf flattens, so the model could not tie the number to the scheme.
- **One answer was an unsupported inference:** asked since when outcomes have been published (expected 2017-18), the model guessed 2023-24 from context.

![Closest-chunk distance for answerable and out-of-scope questions](images/retrieval_distance.svg)

The distance threshold did not filter any of these questions: even "What is the capital of Brazil?" had a closest chunk at 0.54, well under 0.80. Every refusal of an out-of-scope question came from the strict prompt. Lowering `MAX_DISTANCE` to about 0.45 would catch clearly off-topic questions without calling the LLM, but not in-domain ones such as "PM-KISAN in 2024-25", which sit as close as real questions do.

## Configuration

All settings live in `config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `CHAT_MODEL` | `llama3.1:8b` | Ollama model that writes answers |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama embedding model |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Characters per chunk and overlap |
| `MIN_CHUNK_CHARS` | 100 | Drop chunks shorter than this |
| `K` | 4 | Chunks retrieved per question |
| `MAX_DISTANCE` | 0.80 | Cosine distance cut-off; lower is stricter |
| `NUM_CTX` | 8192 | LLM context window |
| `TEMPERATURE` | 0 | Deterministic, factual answers |
| `LOG_TRANSCRIPTS` | `True` | Write questions and answers to `logs/queries.jsonl` |

## Logging

- `logs/rag.log` — rotating diagnostic log with retrieval timings and per-chunk distances.
- `logs/queries.jsonl` — one record per question: the rewritten search query, retrieved pages and distances, the answer, whether it was a refusal, and timings. Load it with `pd.read_json("logs/queries.jsonl", lines=True)` to find questions the system could not answer and turn them into new evaluation cases.

Set `LOG_TRANSCRIPTS = False` to stop recording questions and answers.

## Known limitations

- **Tables.** Much of the Outcome Budget is tabular. pypdf flattens tables into text, so some figures lose their row and column labels. Broad questions such as "budget allocation for the agriculture sector" are refused, because the document lists schemes rather than sector totals.
- **Pure vector search.** Exact terms such as scheme names and ministry codes can be missed by embeddings alone.
- **Speed.** Generation takes about 40 seconds per answer on a CPU-only laptop; a GPU makes Ollama much faster.
- **Refusal wording varies.** The model sometimes rephrases the refusal ("I could not find the outlay for…"), which the `refused` flag in the query log does not catch.

## Roadmap

- Hybrid search: BM25 keyword retrieval combined with vector search (`rank-bm25`)
- Cross-encoder reranking of retrieved chunks (`sentence-transformers`)
- Table-aware PDF extraction
- Voice interface: plug `ask()` into a local voice assistant (faster-whisper for speech-to-text, pyttsx3 / edge-tts for speech) for a fully offline spoken Q&A with cited sources

## Author

**Naresh Kumar Mallela** — [GitHub](https://github.com/Nareshkumarmallela)
