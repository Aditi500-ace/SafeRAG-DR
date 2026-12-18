"""Knowledge Base, Document Processor, Embedding Generator, and Vector Database (FAISS / fallback)."""

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .models import DisasterResource, DocumentChunk

try:
    import faiss  # type: ignore
    FAISS_AVAILABLE = True
except Exception:
    faiss = None
    FAISS_AVAILABLE = False

try:
    from pypdf import PdfReader  # type: ignore
    PYPDF_AVAILABLE = True
except Exception:
    PdfReader = None
    PYPDF_AVAILABLE = False


CATEGORY_MAP = {
    "ndma_guidelines": "NDMA Guidelines",
    "emergency_manuals": "Emergency Response Manuals",
    "weather_advisories": "Weather Advisories",
    "sops": "Standard Operating Procedures (SOPs)",
    "case_reports": "Case Reports & Best Practices",
}


class DocumentProcessor:
    """Ingests and parses trusted disaster documents (.txt, .md, .pdf)."""

    @staticmethod
    def parse_file(file_path: Path, default_type: str = "Trusted Disaster Document") -> DisasterResource:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            if not PYPDF_AVAILABLE:
                raise RuntimeError("pypdf is required to ingest PDF files.")
            reader = PdfReader(str(file_path))
            raw_text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            raw_text = file_path.read_text(encoding="utf-8", errors="ignore")

        title = file_path.stem.replace("_", " ").title()
        resource_type = default_type
        authority = "Official Disaster Authority"
        reference_code = ""

        lines = raw_text.splitlines()
        body_start = 0
        for idx, line in enumerate(lines[:10]):
            stripped = line.strip()
            if stripped.lower().startswith("document title:"):
                title = stripped.split(":", 1)[1].strip()
                body_start = idx + 1
            elif stripped.lower().startswith("resource type:"):
                resource_type = stripped.split(":", 1)[1].strip()
                body_start = idx + 1
            elif stripped.lower().startswith("authority:"):
                authority = stripped.split(":", 1)[1].strip()
                body_start = idx + 1
            elif stripped.lower().startswith("reference code:"):
                reference_code = stripped.split(":", 1)[1].strip()
                body_start = idx + 1

        content = "\n".join(lines[body_start:]).strip() or raw_text.strip()
        doc_id = re.sub(r"[^a-zA-Z0-9_-]", "_", file_path.stem.lower())
        return DisasterResource(
            doc_id=doc_id,
            title=title,
            resource_type=resource_type,
            content=content,
            authority=authority,
            reference_code=reference_code,
            file_path=str(file_path),
        )


class EmbeddingGenerator:
    """Generates semantic embeddings using Sentence Transformers with offline LSA fallback."""

    def __init__(self, model_name: str, allow_offline_fallback: bool = True) -> None:
        self.model_name = model_name
        self.allow_offline_fallback = allow_offline_fallback
        self._st_model = None
        self._tfidf: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self.backend_name = "uninitialized"
        self._init_sentence_transformer()

    def _init_sentence_transformer(self) -> None:
        local_model_dir = Path(__file__).resolve().parent.parent / "models" / "all-MiniLM-L6-v2"
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            if local_model_dir.exists():
                self._st_model = SentenceTransformer(str(local_model_dir), local_files_only=True)
                self.backend_name = f"sentence-transformers:{self.model_name} (local)"
                return

            try:
                self._st_model = SentenceTransformer(self.model_name, local_files_only=True)
                self.backend_name = f"sentence-transformers:{self.model_name}"
                return
            except Exception:
                # Fast reachability probe so offline environments do not hang on HF Hub retries
                if self.allow_offline_fallback:
                    import socket
                    try:
                        with socket.create_connection(("huggingface.co", 443), timeout=2):
                            pass
                    except OSError as net_exc:
                        raise RuntimeError("HuggingFace Hub unreachable; using offline fallback") from net_exc

                self._st_model = SentenceTransformer(self.model_name)
                self.backend_name = f"sentence-transformers:{self.model_name}"
        except Exception as exc:
            if not self.allow_offline_fallback:
                raise RuntimeError(f"Failed to load SentenceTransformer '{self.model_name}': {exc}") from exc
            self._st_model = None
            self.backend_name = "tfidf-lsa-offline-fallback"

    def fit_corpus(self, texts: List[str]) -> None:
        """Fit fallback TF-IDF/LSA embedder if SentenceTransformer is unavailable."""
        if self._st_model is not None or not texts:
            return
        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=4096)
        matrix = self._tfidf.fit_transform(texts)
        n_components = max(2, min(128, matrix.shape[0] - 1, matrix.shape[1] - 1))
        if n_components >= 2:
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            self._svd.fit(matrix)
        else:
            self._svd = None

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        if self._st_model is not None:
            vectors = self._st_model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return np.asarray(vectors, dtype=np.float32)

        if self._tfidf is None:
            self.fit_corpus(texts)
        assert self._tfidf is not None
        matrix = self._tfidf.transform(texts)
        if self._svd is not None:
            dense = self._svd.transform(matrix)
        else:
            dense = matrix.toarray()
        dense = np.asarray(dense, dtype=np.float32)
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return dense / norms


class VectorDatabase:
    """Vector Database storing chunk embeddings (FAISS IndexFlatIP or NumPy cosine index)."""

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        preferred_backend: str = "faiss",
        storage_dir: Optional[Path] = None,
    ) -> None:
        self.embedding_generator = embedding_generator
        self.storage_dir = storage_dir
        self.chunks: List[DocumentChunk] = []
        self._vectors: Optional[np.ndarray] = None
        self._faiss_index = None

        if preferred_backend == "faiss" and FAISS_AVAILABLE:
            self.index_type = "FAISS (IndexFlatIP)"
        else:
            self.index_type = "NumPy Cosine Index"

    def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Embed and index DocumentChunks into the vector store."""
        self.chunks = list(chunks)
        if not self.chunks:
            self._vectors = None
            self._faiss_index = None
            return

        texts = [f"{c.source_title}. {c.section_title}. {c.text}" for c in self.chunks]
        self.embedding_generator.fit_corpus(texts)
        vectors = self.embedding_generator.encode(texts)
        self._vectors = vectors

        if self.index_type.startswith("FAISS") and FAISS_AVAILABLE:
            dim = vectors.shape[1]
            index = faiss.IndexFlatIP(dim)
            index.add(vectors)
            self._faiss_index = index
        else:
            self._faiss_index = None

        self._persist()

    def similarity_search(self, query: str, k: int = 8) -> List[Tuple[DocumentChunk, float]]:
        """Return top-k chunks ranked by cosine similarity."""
        if not self.chunks or self._vectors is None:
            return []

        q_vec = self.embedding_generator.encode([query])
        top_k = min(k, len(self.chunks))

        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q_vec, top_k)
            results: List[Tuple[DocumentChunk, float]] = []
            for idx, score in zip(indices[0], scores[0]):
                if 0 <= idx < len(self.chunks):
                    results.append((self.chunks[idx], float(max(0.0, score))))
            return results

        sims = np.dot(self._vectors, q_vec[0])
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(self.chunks[int(i)], float(max(0.0, sims[int(i)]))) for i in top_indices]

    def _persist(self) -> None:
        if self.storage_dir is None:
            return
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        meta = [c.to_dict() for c in self.chunks]
        (self.storage_dir / "chunks_metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        if self._faiss_index is not None and FAISS_AVAILABLE:
            faiss.write_index(self._faiss_index, str(self.storage_dir / "disaster_kb.faiss"))


class KnowledgeBase:
    """Manages trusted disaster documents, chunking, and VectorDatabase indexing."""

    def __init__(
        self,
        kb_dir: Path,
        storage_dir: Path,
        embedding_model: str,
        vector_db_backend: str = "faiss",
        chunk_size: int = 450,
        chunk_overlap: int = 80,
        allow_offline_fallback: bool = True,
    ) -> None:
        self.kb_dir = kb_dir
        self.storage_dir = storage_dir
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.embedder = EmbeddingGenerator(
            model_name=embedding_model,
            allow_offline_fallback=allow_offline_fallback,
        )
        self.vector_db = VectorDatabase(
            embedding_generator=self.embedder,
            preferred_backend=vector_db_backend,
            storage_dir=storage_dir,
        )
        self.resources: List[DisasterResource] = []
        self.chunks: List[DocumentChunk] = []

    def build_index(self) -> int:
        """Scan trusted_resources directory, preprocess, chunk, and index."""
        self.kb_dir.mkdir(parents=True, exist_ok=True)
        resources: List[DisasterResource] = []
        chunks: List[DocumentChunk] = []

        for file_path in sorted(self.kb_dir.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in {".txt", ".md", ".pdf"}:
                continue
            parent_folder = file_path.parent.name.lower()
            default_type = CATEGORY_MAP.get(parent_folder, "Trusted Disaster Document")
            resource = DocumentProcessor.parse_file(file_path, default_type=default_type)
            resources.append(resource)
            chunks.extend(
                resource.get_chunks(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)
            )

        self.resources = resources
        self.chunks = chunks
        self.vector_db.add_chunks(self.chunks)
        return len(self.chunks)

    def ingest_document(
        self,
        title: str,
        resource_type: str,
        content: str,
        authority: str = "Official Disaster Authority",
        reference_code: str = "",
        category_folder: str = "ndma_guidelines",
    ) -> Dict[str, object]:
        """Add a new trusted disaster document and rebuild the vector index."""
        safe_folder = category_folder if category_folder in CATEGORY_MAP else "ndma_guidelines"
        target_dir = self.kb_dir / safe_folder
        target_dir.mkdir(parents=True, exist_ok=True)

        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_") or "custom_disaster_doc"
        target_file = target_dir / f"{slug}.txt"
        formatted = (
            f"Document Title: {title}\n"
            f"Resource Type: {resource_type}\n"
            f"Authority: {authority}\n"
            f"Reference Code: {reference_code or 'CUSTOM-DOC'}\n\n"
            f"{content.strip()}\n"
        )
        target_file.write_text(formatted, encoding="utf-8")
        total_chunks = self.build_index()
        return {
            "file_path": str(target_file),
            "title": title,
            "total_documents": len(self.resources),
            "total_chunks": total_chunks,
        }

    def summary(self) -> Dict[str, object]:
        by_type: Dict[str, int] = {}
        for r in self.resources:
            by_type[r.resource_type] = by_type.get(r.resource_type, 0) + 1
        return {
            "total_documents": len(self.resources),
            "total_chunks": len(self.chunks),
            "categories": by_type,
            "vector_db_backend": self.vector_db.index_type,
            "embedding_backend": self.embedder.backend_name,
            "documents": [
                {
                    "doc_id": r.doc_id,
                    "title": r.title,
                    "resource_type": r.resource_type,
                    "authority": r.authority,
                    "reference_code": r.reference_code,
                    "chunk_count": sum(1 for c in self.chunks if c.doc_id == r.doc_id),
                }
                for r in self.resources
            ],
        }
