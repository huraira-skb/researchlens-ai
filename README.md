# ResearchLens AI

A local, privacy-oriented research evidence assistant that indexes a collection of supplied texts, retrieves relevant passages and creates a traceable, extractive evidence brief. It is a compact NLP pipeline built with Python, scikit-learn and FastAPI. No LLM API key or paid service is required.

## Quick start

Python 3.10+ required.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8001
```

Open http://127.0.0.1:8001. API docs: http://127.0.0.1:8001/docs.

## Use it

1. Load the demonstration notes or paste your own collection using `## Source title` headings.
2. Ask a focused research question.
3. Review the ranked, exact source passages with their source IDs and similarity scores.
4. Copy the evidence brief and independently verify source quality.

The demo notes are original explanatory sample text, **not research paper citations**. Upload only text you have permission to process. The server does not call external services or write the corpus to disk; do not deploy it to a shared network without appropriate authentication and privacy controls.

## Design

```text
Question + sources -> input validation -> sentence extraction
  -> TF-IDF unigram/bigram indexing -> cosine similarity
  -> ranked exact quotes + citation IDs -> FastAPI -> web interface
```

The pipeline rejects malformed input, deduplicates repeated passages, and reports insufficient evidence instead of inventing an answer. Scores are retrieval similarity, not credibility or probability. This is an extractive assistant, not an LLM agent or autonomous web researcher.

- `engine.py`: source parser, TF-IDF retrieval and evidence assembly
- `app.py`: API and request validation
- `index.html`: interactive local UI
- `test_engine.py`: ranking, exact quotations and no-evidence behavior

## API

- `GET /api/demo`: original sample notes
- `POST /api/search`: JSON with `question` and optional `corpus`

```json
{"question":"How does chronological validation work?","corpus":"## My notes\nChronological validation protects against future leakage."}
```

## Test suite

```bash
python -m unittest discover -v
```

## Roadmap

Add PDF extraction, local embedding models, multi-query retrieval, reranking, evaluation datasets and optional grounded LLM synthesis. The baseline prioritizes inspectability over unsupported generative claims.
