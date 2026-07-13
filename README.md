# RAG Document Q&A

A Retrieval-Augmented Generation (RAG) system that lets you upload a document and ask natural language questions about it. Answers are grounded strictly in the document — the LLM cannot hallucinate beyond the retrieved context.

---

## How It Works

```
Document (PDF / TXT)
    → Text chunking (500 words, 50-word overlap)
    → Embeddings via all-MiniLM-L6-v2 (local, no API cost)
    → Stored in ChromaDB (persistent vector store)

User Question
    → Embedded with same model
    → Top-5 semantically similar chunks retrieved (cosine similarity)
    → Chunks + question sent to Claude
    → Grounded answer returned
```

The overlap between chunks ensures no context is lost at chunk boundaries. The system prompt instructs Claude to answer only from retrieved context and flag when the document doesn't contain enough information.

---

## Stack

| Component | Tool |
|-----------|------|
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector store | `ChromaDB` (persistent, local) |
| LLM | Anthropic Claude (`claude-sonnet-4-6`) |
| PDF parsing | `PyPDF2` |
| UI | `Streamlit` |

---

## Getting Started

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Set up your API key**
```bash
cp .env.example .env
# Add your Anthropic API key to .env
```

**4. Run the UI**
```bash
streamlit run app.py
```

Or use the CLI:
```bash
python cli.py ingest path/to/document.pdf
python cli.py query "What is the main argument?"
python cli.py clear
```

---

## Project Structure

```
rag-document-qa/
├── src/
│   ├── document_loader.py   # PDF and TXT parsing
│   ├── chunker.py           # Overlapping text chunking
│   ├── vector_store.py      # ChromaDB + embedding operations
│   └── rag.py               # Core pipeline (ingest → retrieve → generate)
├── app.py                   # Streamlit UI
├── cli.py                   # Command-line interface
├── requirements.txt
├── .env.example
└── README.md
```

---

## Design Decisions

- **Local embeddings**: `all-MiniLM-L6-v2` runs entirely on CPU — no embedding API cost and no data sent externally during indexing.
- **Overlapping chunks**: A 50-word overlap between 500-word chunks prevents context loss at boundaries, improving retrieval quality for questions that span chunk edges.
- **Persistent vector store**: ChromaDB persists to disk, so ingested documents survive between sessions without re-processing.
- **Strict prompting**: The system prompt explicitly instructs Claude not to answer beyond retrieved context, reducing hallucination risk.

---

## Example

Upload an annual report PDF, then ask:

> *"What were the key risk factors identified in 2024?"*
> *"Summarise the company's revenue breakdown by segment."*
> *"What did management say about capital allocation?"*

---

## Limitations & Future Work

- Chunk size and overlap are fixed; adaptive chunking based on sentence boundaries would improve quality
- No re-ranking step (e.g. cross-encoder reranking) — adding one would improve precision on longer documents
- Single-document at a time; multi-document ingestion with source filtering is a natural extension
- No streaming responses yet

---

## License

MIT
