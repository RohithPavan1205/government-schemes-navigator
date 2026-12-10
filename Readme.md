# Government Schemes Navigator

## Problem

Information about government schemes is spread across many documents. Citizens
may find it difficult to confirm eligibility, benefits, required documents,
and application steps, particularly when information is scheme- or
state-specific.

Government Schemes Navigator is a retrieval-augmented question-answering
application over a local collection of Indian government scheme PDFs. It
retrieves relevant passages first and searches the web for current or
insufficiently covered information, then displays PDF and web sources
separately.

## Features

- Search a persistent ChromaDB collection using semantic similarity.
- Search the web selectively for current details or when local PDF results
  are insufficient, prioritizing official Indian government sources.
- Answer questions with Groq's OpenAI-compatible API and
  `openai/gpt-oss-20b`.
- Show PDF filenames and page numbers alongside clickable web citations in
  the Streamlit chat.
- Keep chat history and use recent turns to resolve follow-up questions.
- Instruct the model to acknowledge missing information, surface conflicts,
  and avoid generalizing regional schemes.
- Run the existing terminal chat with `python -m src.main`.
- Evaluate retrieval at k=3, 5, and 8 with a small, source-labeled dataset.

## Architecture

```text
data/cleaned/*.pdf
       |
       v
src/ingestion.py -- PyPDF page extraction with filename/page metadata
       |
       v
src/storage.py -- data/processed/documents.pkl
       |
       v
src/chunking.py -- 600-token chunks, 100-token overlap
       |
       v
data/processed/chunks.pkl
       |
       v
src/embedding.py -- all-MiniLM-L6-v2, normalized 384-dimensional vectors
       |
       v
chroma_db/ -- persistent collection: government_schemes
       |
       v
src/rag.py -- local-first retrieval, selective Tavily search, grounded Groq answer
       |
       +--> app.py (Streamlit chat)
       +--> src/main.py (terminal chat)
       +--> Tavily (selective web search)
```

Ingestion and indexing are separate from application startup. Both chat
interfaces load the existing persistent collection; they do not extract PDFs,
recreate chunks, or regenerate embeddings.

## Tech stack

- Python 3.13
- PyPDF
- LangChain document and text-splitting utilities
- Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`)
- ChromaDB with local persistent storage
- Tavily web search for current or insufficiently covered information
- Groq API through the OpenAI Python client
- Streamlit

## Existing corpus and local files

The current project data contains:

- 2,066 cleaned PDF files.
- 2,894 extracted page documents in `data/processed/documents.pkl`.
- 15,958 text chunks in `data/processed/chunks.pkl`.
- 15,958 vectors in the existing `government_schemes` ChromaDB collection.

The PDFs, pickle files, and `chroma_db/` are local data and are excluded by
`.gitignore`. Keep a copy of the complete data directories and ChromaDB files
when moving or deploying the application. The app expects the existing
`chroma_db/` index to be present; it does not silently build a replacement.
Do not rerun indexing against this populated collection unless intentionally
creating and validating a separate index.

## Setup and run

Use Python 3.13 and install the dependencies:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Set both API keys in the process environment or in a local `.env` file:

```text
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

`.env.example` documents the variable names. Tavily is used only for current
questions or when local PDF results are insufficient. For Streamlit Community
Cloud, add `GROQ_API_KEY` and `TAVILY_API_KEY` to the app's Secrets settings.
If you already have a `.env` file, edit it in place; do not overwrite it with
the example file.

Run the Streamlit chat:

```bash
streamlit run app.py
```

Or run the terminal chat:

```bash
python -m src.main
```

The terminal application accepts `exit` or `quit` to end the session.

## Data processing pipeline

The existing pipeline is organized into small modules:

1. `src/ingestion.py` extracts non-empty PDF pages and stores their original
   filename and one-based page number in document metadata.
2. `src/storage.py` persists extracted documents and chunks as pickle files.
3. `src/chunking.py` uses `RecursiveCharacterTextSplitter` with a 600-token
   chunk size and 100-token overlap.
4. `src/embedding.py` creates normalized embeddings using
   `all-MiniLM-L6-v2`.
5. `src/vector_store.py` creates a persistent ChromaDB collection during
   indexing and opens the existing collection for queries.

Indexing is an explicit operation, not part of starting the CLI or Streamlit
app. The question path reuses its embedding model and ChromaDB instance within
the running process.

## RAG workflow and citations

1. The application retrieves the three most similar chunks for the question.
2. Each context passed to the LLM is tagged with a context number, source PDF,
   and page number.
3. The prompt tells the model to stay within the retrieved evidence, acknowledge
   absent details, identify conflicting documents, and retain known geographic
   scope.
4. The application builds source references from retrieved document metadata.
   The LLM is not asked to create filenames, page numbers, or citation labels.
5. The chat displays those references separately from the answer, so the
   citations are directly available to the UI and cannot be invented by the
   answer model.

These prompt and retrieval controls reduce unsupported answers but cannot
guarantee that every generated answer is correct. Always check the displayed
source pages for important decisions.

## Retrieval evaluation

The compact evaluation set is in `data/evaluation_questions.json` and contains
12 questions with labeled relevant source PDFs and 3 questions intended to
check missing-information behavior. Run:

```bash
python evaluate.py
```

The evaluation uses the existing index and does not regenerate embeddings.
Precision@k is the fraction of retrieved chunks whose PDF filename is labeled
relevant; Recall@k is the fraction of labeled source PDFs found in the
retrieved chunks. No-answer questions are excluded from these retrieval
metrics because they have no relevant source labels.

Measured results from the current index:

| k | Precision@k | Recall@k |
|---:|---:|---:|
| 3 | 0.472 | 0.750 |
| 5 | 0.433 | 0.750 |
| 8 | 0.323 | 0.833 |

k=3 remains the application default: it had the highest measured precision,
and k=5 did not improve recall. k=8 retrieved one additional labeled source
across this small set but had lower precision, so it was not selected as the
default. These results are a small, filename-labeled sample, not a general
benchmark. Some target sources were not retrieved in the top results, which
indicates room to improve query coverage. In this run, the Atal Pension
Yojana and Namo Shetkari target PDFs were not retrieved within the top 8;
Pradhan Mantri Jan Dhan Yojana appeared at rank 6. Repeated chunks from the
same PDF also reduce chunk-level precision as k increases.

The script does not call the LLM or calculate answer faithfulness/relevance
scores. No automatic answer-quality scores are claimed. To check answer
faithfulness and relevance, run the three no-answer questions in the app and
manually review whether the answer clearly states the missing information and
stays on topic; also inspect a sample of answerable questions against the
displayed PDF pages.

## Demo and screenshots

Start the app with `streamlit run app.py`, ask a scheme question, and inspect
the **Sources** expander below the answer. Follow up with a question such as
"What documents are required?" to see chat history used for context. Use
**Clear chat** in the sidebar to reset the conversation. Capture screenshots
from the running app if you want to add them to a portfolio; no screenshot is
included in this repository.

## Limitations and future improvements

- The corpus may contain outdated or incomplete scheme documents.
- PDF text extraction can include page-layout noise, and some source filenames
  are abbreviated.
- Semantic retrieval can return irrelevant or duplicate chunks; the small
  evaluation set shows a precision/recall trade-off.
- The application does not independently verify scheme status, deadlines, or
  eligibility against live government websites.
- Faithfulness and answer relevance are not automatically scored.
- The local PDF corpus, processed files, ChromaDB index, and Groq credentials
  must be supplied securely in a deployment environment.

Possible future work includes expanding the manually labeled evaluation set,
improving PDF cleanup, and reviewing retrieval misses before considering more
complex retrieval methods.
