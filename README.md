# Self-Correcting Agentic RAG (CRAG)

A question answering app over PDF notes. It checks whether retrieved chunks are relevant and falls back to web search when none are.

Trained and Built by [SanjayKumaran](https://sanjaykumaran.vercel.app/)

**Live demo:** https://sanjaykumaran.streamlit.app

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Retrieve PDF chunks] --> G{Any relevant?}
    G -- Yes --> A[Answer]
    G -- No --> W[Rewrite query and search web] --> A
```

## Features

- PDF chunking and embeddings
- LLM relevance grading of retrieved chunks
- Query rewriting and web search fallback
- Side by side Agentic and Naive RAG answers
- Evaluation tab with Ragas scores

## Tech stack

| Part | Local version | Cloud demo |
|---|---|---|
| LLM | Ollama (llama3.2) | Groq (openai/gpt-oss-20b) |
| Embeddings | nomic-embed-text | FastEmbed |
| Vector store | Chroma | In-memory |

Also used: LangGraph, ddgs (web search), Ragas, Streamlit.

## Run the cloud version locally

Requires Python 3.12 and a [Groq API key](https://console.groq.com).

```bash
pip install -r requirements.txt
```

Add your text-based PDFs to `docs/`, then create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_key"
```

```bash
streamlit run app.py
```

Never commit your API key.

## Evaluation

Measured on the **local Ollama version** with a 30 question test set (PDF, web and unanswerable).

| Metric | Agentic | Naive |
|---|---|---|
| Context precision | 1.00 | 0.81 |
| Context recall | 0.97 | 0.78 |
| Answer relevancy | 0.67 | 0.84 |
| Refusal on unanswerable | 90% | 100% |

The first three metrics exclude unanswerable questions.

## Limitations

- Faithfulness could not be computed with the small local model.
- The same small model answered and judged, so scores are only indicative.
- Web search can fail or return weak results.
- The rewritten query is used only for web search, not to search the PDFs again.
