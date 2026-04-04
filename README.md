# 🔮 Multimodal RAG — Gemini Embedding 2

> Search across text, images, audio, video, and PDFs with a single unified query — powered by Google's first natively multimodal embedding model.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![Gemini](https://img.shields.io/badge/Gemini_Embedding_2-preview-4285F4?logo=google&logoColor=white)](https://aistudio.google.com)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-vector_store-FF6B6B)](https://www.trychroma.com)
[![Gradio](https://img.shields.io/badge/Gradio-UI-FF7C00)](https://gradio.app)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What This Is

Most RAG systems treat each modality as a separate problem — you need one pipeline for images, another for audio, another for text. This project collapses all of that into a single embedding space.

Gemini Embedding 2 embeds text, images, audio, video, and PDFs into the **same 3072-dimensional vector space**, meaning a text query like *"wild animals in nature"* can surface a matching `.jpg`, a `.wav` of birdsong, and a `.pdf` article — ranked together by semantic similarity.

The result is a RAG system that works the way human memory does: query in one modality, retrieve across all of them.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     Ingestion Layer                      │
│  .txt  .md  .json  │  .png  .jpg  │  .mp3  .wav  .flac  │
│  .pdf (6 pages)    │  .mp4  .mov  │  .ogg               │
└──────────────────────────┬──────────────────────────────┘
                           │
                 embeddings.py
                           │
          ┌────────────────▼─────────────────┐
          │   gemini-embedding-2-preview      │
          │   Unified 3072-d vector space     │
          │   Auto-detects modality           │
          └────────────────┬─────────────────┘
                           │
                 vector_store.py
                           │
          ┌────────────────▼─────────────────┐
          │   ChromaDB  (cosine similarity)   │
          │   Persistent · Metadata-tagged    │
          │   Default + custom DB support     │
          └────────────────┬─────────────────┘
                           │
                  rag_pipeline.py
                  ┌─────────┴──────────┐
             retrieve()         generate_response()
          top-k vector           Gemini 2.0 Flash
             search              grounded answer
                  └─────────┬──────────┘
                           │
                         app.py
                     Gradio web UI
               Search tab │ Upload & Create DB tab
```

---

## Key Features

- **True multimodal search** — one query embedding finds results across all five modalities simultaneously
- **Cross-modal retrieval** — search with an image to find related audio; search with text to find matching video
- **Custom vector databases** — upload any file collection and create a named, persistent DB from the UI
- **RAG generation** — Gemini 2.0 Flash synthesizes an answer grounded in retrieved results
- **Notebook included** — `multimodal_rag_pipeline.ipynb` walks through every step with t-SNE embedding visualizations

---

## Supported Modalities

| Modality | Formats | Limit |
|----------|---------|-------|
| 📝 Text | `.txt` `.md` `.csv` `.json` | Up to 8,192 tokens |
| 🖼️ Image | `.png` `.jpg` `.jpeg` | Up to 6 per request |
| 🔊 Audio | `.mp3` `.wav` `.ogg` `.flac` | Native audio ingestion |
| 🎥 Video | `.mp4` `.mov` | Up to 120 seconds |
| 📄 PDF | `.pdf` | Up to 6 pages |

All modalities are embedded into the same 3072-dimensional space by a single model.

---

## Quickstart

### 1. Clone and install

```bash
git clone https://github.com/your-org/multimodal-rag.git
cd multimodal-rag
pip install -e .
```

Or with `uv` (recommended):

```bash
uv sync
```

### 2. Set your API key

Get a free Gemini API key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey).

```bash
cp .env.example .env
# Add your key:
# GEMINI_API_KEY=your_key_here
```

### 3. Add data

Place your files in the `data/` directory. Subdirectories are supported:

```
data/
├── images/
│   ├── eiffel_tower.jpg
│   └── tiger.png
├── audio/
│   └── birdsong.wav
├── video/
│   └── wildlife.mp4
├── pdfs/
│   └── ai_overview.pdf
└── texts/
    └── article.txt
```

### 4. Launch the app

```bash
python app.py
```

Open [http://localhost:7860](http://localhost:7860), enter your API key, click **Build Default Vector DB**, then start searching.

---

## Usage

### Gradio Web App

**Search tab**
- Enter a text query, upload an image, or record/upload audio
- Adjust the Top-K slider (1–10)
- Choose between the default DB or any custom DB you've created
- Results are ranked by cosine similarity across all modalities
- An AI-generated answer appears below the results table

**Upload & Create DB tab**
- Drag in any supported files
- Give the DB a name
- Click "Create Vector DB" — files are embedded and stored immediately
- Switch to the new DB on the Search tab via the "Custom" option

### Jupyter Notebook

```bash
jupyter lab multimodal_rag_pipeline.ipynb
```

The notebook covers all six stages: setup, embedding functions, vector DB creation, multimodal search (text, image, audio), full RAG pipeline, and t-SNE embedding space visualization.

### Python API

```python
from embeddings import get_client, embed_file
from vector_store import create_vector_db, search_vector_db
from rag_pipeline import rag_query

client = get_client(api_key="YOUR_KEY")

# Build a vector DB
collection, stats = create_vector_db(client, data_dir="data/", db_path="chroma_db/")

# Run a multimodal RAG query
result = rag_query(
    client, collection,
    query="wild animals in nature",
    top_k=5,
)

for r in result["results"]:
    print(f"#{r['rank']} {r['icon']} {r['filename']} — {r['similarity']:.4f}")

print(result["response"])
```

---

## Project Structure

```
multimodal-rag/
├── app.py                      # Gradio web application
├── embeddings.py               # Gemini Embedding 2 wrappers (all modalities)
├── vector_store.py             # ChromaDB creation, loading, search
├── rag_pipeline.py             # Retrieval + generation pipeline
├── multimodal_rag_pipeline.ipynb  # Step-by-step notebook with visualizations
├── data/                       # Default data directory (add your files here)
├── chroma_db/                  # Default vector DB (auto-created)
├── custom_dbs/                 # Named custom vector DBs
├── uploads/                    # Staging area for UI uploads
├── pyproject.toml
└── .env                        # GEMINI_API_KEY goes here
```

---

## Known Limitations & Roadmap

**Current limitations:**

- Large documents are embedded as a single vector — no chunking. A 50-page PDF is represented by one point in vector space, which degrades retrieval quality for long documents.
- Rate limiting is a fixed `time.sleep(1)` — no exponential backoff on quota errors.
- No file-hash cache — re-running the build step re-embeds files that haven't changed (the ChromaDB `id` check prevents duplicates, but the API call still fires).
- Audio and video previews show only the top result, not a ranked list.

**Planned improvements:**

- [ ] Sliding-window chunking for text and page-by-page chunking for PDFs
- [ ] Retry logic with jitter for API calls
- [ ] File-hash-based embedding cache to skip unchanged files
- [ ] Cross-encoder re-ranking pass after initial retrieval
- [ ] Metadata filtering (modality, date range) in the search UI
- [ ] Async batch embedding pipeline for large collections
- [ ] Collection management (rename, delete, inspect) from the UI

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `google-genai` | Gemini Embedding 2 + Gemini 2.0 Flash |
| `chromadb` | Persistent vector store with cosine similarity |
| `gradio` | Web UI |
| `numpy` | Embedding vector operations |
| `python-dotenv` | Environment variable management |
| `pillow` | Image handling in the notebook |
| `scikit-learn` | t-SNE visualization in the notebook |
| `pymupdf` | PDF page extraction |

---

## References

- [Gemini Embedding 2 announcement](https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-embedding-2/)
- [Gemini Embedding 2 deep dive](https://medium.com/google-cloud/what-you-need-to-know-about-the-gemini-embedding-2-model-c7721a89a067)
- [ChromaDB documentation](https://docs.trychroma.com)
- [Gradio documentation](https://www.gradio.app/docs)

---

## License

MIT