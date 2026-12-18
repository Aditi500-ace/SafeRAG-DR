# SafeRAG-DR: Safety-Aware Retrieval-Augmented Generation Framework for Trustworthy Disaster Response Assistance

Prototype implementation aligned with the **SafeRAG-DR Project Stage-I Report** (Department of CSE(AI&ML), KMIT, 2026-27).

## Architecture & Tech Stack
- **Frontend**: Web / Chat Interface (`templates/index.html`, `static/styles.css`, `static/app.js`) displaying safe responses, confidence scores, highlighted evidence, source citations, and the 6-step pipeline trace.
- **Middleware**: **Flask** REST API Server (`app.py`) with request routing, CORS, error handling, and `X-Admin-Key` authentication for Knowledge Base ingestion.
- **Backend Services (`saferag_dr/`)**:
  1. `QueryUnderstanding` (`query_understanding.py`): Semantic intent detection, hazard classification, and key concept extraction.
  2. `HybridRetriever` (`retriever.py`): Combines **Semantic Search** (**Sentence Transformers** + **FAISS**) and **BM25 Keyword Search** (`rank_bm25.BM25Okapi`) via Reciprocal Rank Fusion + weighted scoring.
  3. `KnowledgeBase` & `VectorDatabase` (`knowledge_base.py`): Document ingestion, preprocessing, chunking, embedding generation, and FAISS vector indexing across 5 trusted disaster resource categories (`NDMA Guidelines`, `Emergency Response Manuals`, `Weather Advisories`, `SOPs`, `Case Reports & Best Practices`).
  4. `LLMResponseGenerator` (`generator.py`): Context-grounded response generation supporting `local` (deterministic grounded synthesizer, zero API key required), `openai`, `gemini`, and `ollama`, plus safe-constraint regeneration.
  5. `SafetyValidationLayer` (`safety_validator.py`): Source consistency verification, calibrated confidence estimation, rule-based safety checks, and claim-to-evidence alignment.
  6. `SafeRAGPipeline` (`pipeline.py`): End-to-end orchestration of Steps 1–6 (including the Reject/Regenerate loop from the State Chart Diagram) and SRS Section 3.6 evaluation benchmarking.

## Quick Start (Windows PowerShell)
```powershell
cd C:\Users\Aditi\.gemini\antigravity\scratch\SafeRAG-DR
.\venv\Scripts\Activate.ps1
python app.py
```
Then open `http://127.0.0.1:5000` in your browser.

## Environment Configuration (`.env`)
Copy `.env.example` to `.env` and adjust as needed:
- `LLM_PROVIDER`: `local` (default, works offline), `openai`, `gemini`, or `ollama`
- `VECTOR_DB_BACKEND`: `faiss` (default) or `numpy`
- `EMBEDDING_MODEL`: `sentence-transformers/all-MiniLM-L6-v2` (automatically falls back to TF-IDF/LSA if offline)
- `ADMIN_API_KEY`: API key for `/api/knowledge/ingest` (`X-Admin-Key` header)

## Running Tests
```powershell
.\venv\Scripts\pytest.exe -v
```

## Cloud & Production Deployment
Deployment configuration files are included in the repository root:
- [Dockerfile](Dockerfile) & [.dockerignore](.dockerignore) (works on Docker, Hugging Face Spaces, Render, Railway, Cloud Run)
- [render.yaml](render.yaml) (Render Blueprint)
- [Procfile](Procfile) (Railway / PaaS)

### 1. Local Docker
```powershell
docker build -t saferag-dr .
docker run -p 7860:7860 -e SECRET_KEY=change-me -e ADMIN_API_KEY=change-me saferag-dr
```
Then open `http://localhost:7860`.

### 2. Render (via `render.yaml`)
1. Push this repository to GitHub.
2. In Render, choose **New + -> Blueprint**, select your repo, and Render will automatically read `render.yaml` (Docker runtime, `/api/health` check, auto-generated `SECRET_KEY` and `ADMIN_API_KEY`).

### 3. Railway (via `Dockerfile` or `Procfile`)
1. Push this repository to GitHub.
2. In Railway, click **New Project -> Deploy from GitHub Repo** and set `SECRET_KEY`, `ADMIN_API_KEY`, and optionally `LLM_PROVIDER` (`gemini` or `openai`) + API key.

### 4. Hugging Face Spaces (Docker SDK)
1. Create a new **Space** with **SDK: Docker**.
2. Push this repository to the Space's Git remote. The `Dockerfile` listens on port `7860` automatically (`PORT=7860`).

### 5. Windows Production (Waitress)
```powershell
.\venv\Scripts\waitress-serve.exe --host=0.0.0.0 --port=5000 --threads=4 --call app:create_app
```
