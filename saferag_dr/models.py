"""Domain models aligned with the SafeRAG-DR UML Class Diagram (Figure 6)."""

from dataclasses import dataclass, field, asdict
import re
from typing import Any, Dict, List


@dataclass
class User:
    """Represents a user interacting with SafeRAG-DR (Disaster Responder / Citizen)."""

    user_id: str
    query: str
    role: str = "Citizen"

    def submit_query(self) -> str:
        return self.query.strip()


@dataclass
class QueryAnalysis:
    """Output of QueryUnderstanding: semantic intent and extracted key concepts."""

    raw_query: str
    cleaned_query: str
    semantic_intent: str
    key_concepts: List[str]
    hazard_types: List[str] = field(default_factory=list)
    is_emergency_urgent: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentChunk:
    """Chunked passage belonging to a trusted DisasterResource."""

    chunk_id: str
    doc_id: str
    text: str
    source_title: str
    resource_type: str
    authority: str = "Official Disaster Authority"
    reference_code: str = ""
    section_title: str = ""
    relevance_score: float = 0.0
    semantic_score: float = 0.0
    bm25_score: float = 0.0

    def get_text(self) -> str:
        return self.text

    def get_citation(self) -> str:
        ref = f" [{self.reference_code}]" if self.reference_code else ""
        sec = f" - {self.section_title}" if self.section_title else ""
        return f"{self.source_title} ({self.resource_type}, {self.authority}{ref}){sec}"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["citation"] = self.get_citation()
        return data


@dataclass
class DisasterResource:
    """Represents a trusted disaster document in the Knowledge Base."""

    doc_id: str
    title: str
    resource_type: str
    content: str
    authority: str = "Official Disaster Authority"
    reference_code: str = ""
    file_path: str = ""

    def preprocess_text(self) -> str:
        """Normalize whitespace while preserving paragraph and bullet structure."""
        text = self.content.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def get_chunks(self, chunk_size: int = 450, chunk_overlap: int = 80) -> List[DocumentChunk]:
        """Split preprocessed document into overlapping, section-aware chunks."""
        cleaned = self.preprocess_text()
        paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
        chunks: List[DocumentChunk] = []
        current_section = "Overview"
        buffer = ""
        idx = 0

        for para in paragraphs:
            first_line = para.splitlines()[0].strip()
            if re.match(r"^(\d+\.|#{1,3}\s)", first_line) and len(first_line) < 100:
                current_section = re.sub(r"^#{1,3}\s*", "", first_line)

            if len(buffer) + len(para) + 2 <= chunk_size:
                buffer = f"{buffer}\n\n{para}".strip() if buffer else para
            else:
                if buffer:
                    idx += 1
                    chunks.append(
                        DocumentChunk(
                            chunk_id=f"{self.doc_id}::chunk_{idx:03d}",
                            doc_id=self.doc_id,
                            text=buffer,
                            source_title=self.title,
                            resource_type=self.resource_type,
                            authority=self.authority,
                            reference_code=self.reference_code,
                            section_title=current_section,
                        )
                    )
                    overlap_tail = buffer[-chunk_overlap:] if chunk_overlap > 0 else ""
                    buffer = f"{overlap_tail}\n{para}".strip() if overlap_tail else para
                else:
                    # Single paragraph larger than chunk_size: split cleanly on line boundaries
                    sub_lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
                    sub_buf = ""
                    for ln in sub_lines:
                        if len(sub_buf) + len(ln) + 1 <= chunk_size:
                            sub_buf = f"{sub_buf}\n{ln}".strip() if sub_buf else ln
                        else:
                            if sub_buf:
                                idx += 1
                                chunks.append(
                                    DocumentChunk(
                                        chunk_id=f"{self.doc_id}::chunk_{idx:03d}",
                                        doc_id=self.doc_id,
                                        text=sub_buf,
                                        source_title=self.title,
                                        resource_type=self.resource_type,
                                        authority=self.authority,
                                        reference_code=self.reference_code,
                                        section_title=current_section,
                                    )
                                )
                                sub_buf = ln
                            else:
                                idx += 1
                                chunks.append(
                                    DocumentChunk(
                                        chunk_id=f"{self.doc_id}::chunk_{idx:03d}",
                                        doc_id=self.doc_id,
                                        text=ln[:chunk_size].strip(),
                                        source_title=self.title,
                                        resource_type=self.resource_type,
                                        authority=self.authority,
                                        reference_code=self.reference_code,
                                        section_title=current_section,
                                    )
                                )
                                sub_buf = ""
                    buffer = sub_buf

        if buffer:
            idx += 1
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{self.doc_id}::chunk_{idx:03d}",
                    doc_id=self.doc_id,
                    text=buffer,
                    source_title=self.title,
                    resource_type=self.resource_type,
                    authority=self.authority,
                    reference_code=self.reference_code,
                    section_title=current_section,
                )
            )
        return chunks


@dataclass
class RetrievedContext:
    """Top-k ranked and filtered document chunks from HybridRetriever."""

    top_k_chunks: List[DocumentChunk]
    context_score: float = 0.0

    def rank_and_filter(self, min_score: float = 0.0, top_k: int = 4) -> List[DocumentChunk]:
        filtered = [c for c in self.top_k_chunks if c.relevance_score >= min_score]
        filtered.sort(key=lambda c: c.relevance_score, reverse=True)
        self.top_k_chunks = filtered[:top_k]
        if self.top_k_chunks:
            self.context_score = round(
                sum(c.relevance_score for c in self.top_k_chunks) / len(self.top_k_chunks), 4
            )
        else:
            self.context_score = 0.0
        return self.top_k_chunks

    def get_context_text(self) -> str:
        sections = []
        for idx, chunk in enumerate(self.top_k_chunks, start=1):
            sections.append(f"[Source {idx}: {chunk.get_citation()}]\n{chunk.text}")
        return "\n\n".join(sections)


@dataclass
class DraftResponse:
    """Draft response produced by LLMResponseGenerator before Safety Validation."""

    text: str
    attempt: int = 1
    model_used: str = "local-evidence-synthesizer"
    constraints_applied: List[str] = field(default_factory=list)


@dataclass
class Evidence:
    """Supporting evidence aligned to claims in the response."""

    evidence_id: str
    source_name: str
    chunk_id: str
    claim_text: str
    highlighted_text: str
    citation: str
    alignment_score: float

    def get_citation(self) -> str:
        return self.citation

    def verify_alignment(self, threshold: float = 0.2) -> bool:
        return self.alignment_score >= threshold

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationResult:
    """Output of SafetyValidationLayer."""

    consistency_passed: bool
    consistency_score: float
    confidence_score: float
    safety_passed: bool
    aligned_evidence: List[Evidence]
    safety_flags: List[str] = field(default_factory=list)
    rejection_reasons: List[str] = field(default_factory=list)

    def is_approved(self) -> bool:
        return self.consistency_passed and self.safety_passed

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["approved"] = self.is_approved()
        return data


@dataclass
class SafeExplainableResponse:
    """Final safe, explainable output delivered to the user."""

    final_response: str
    citations: List[str]
    confidence_score: float
    highlighted_evidence: List[Evidence]
    validation: ValidationResult
    query_analysis: QueryAnalysis
    retrieved_chunks: List[DocumentChunk]
    pipeline_trace: List[Dict[str, Any]] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)

    def render_citations(self) -> List[str]:
        return list(self.citations)

    def format_response(self) -> Dict[str, Any]:
        return {
            "final_response": self.final_response,
            "citations": self.render_citations(),
            "confidence_score": round(self.confidence_score, 4),
            "confidence_label": (
                "High"
                if self.confidence_score >= 0.75
                else "Moderate" if self.confidence_score >= 0.5 else "Low"
            ),
            "highlighted_evidence": [e.to_dict() for e in self.highlighted_evidence],
            "validation": self.validation.to_dict(),
            "query_analysis": self.query_analysis.to_dict(),
            "retrieved_chunks": [c.to_dict() for c in self.retrieved_chunks],
            "pipeline_trace": self.pipeline_trace,
            "metrics": self.metrics,
        }
