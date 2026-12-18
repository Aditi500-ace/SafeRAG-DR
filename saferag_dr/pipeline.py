"""End-to-end SafeRAG-DR Pipeline orchestrating Steps 1-6 of the State Chart Diagram (Figure 4)."""

import time
from typing import Any, Dict, List

from .config import Settings, load_settings
from .generator import LLMResponseGenerator
from .knowledge_base import KnowledgeBase
from .models import SafeExplainableResponse, User
from .query_understanding import QueryUnderstanding
from .retriever import HybridRetriever
from .safety_validator import SafetyValidationLayer


class SafeRAGPipeline:
    """Coordinates Query Understanding, Hybrid Retrieval, Generation, Safety Validation, and Delivery."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.query_understanding = QueryUnderstanding()
        self.knowledge_base = KnowledgeBase(
            kb_dir=self.settings.knowledge_base_dir,
            storage_dir=self.settings.storage_dir,
            embedding_model=self.settings.embedding_model,
            vector_db_backend=self.settings.vector_db_backend,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            allow_offline_fallback=self.settings.allow_offline_embedding_fallback,
        )
        self.knowledge_base.build_index()
        self.retriever = HybridRetriever(
            knowledge_base=self.knowledge_base,
            rrf_k=self.settings.rrf_k,
            semantic_weight=self.settings.semantic_weight,
            bm25_weight=self.settings.bm25_weight,
        )
        self.generator = LLMResponseGenerator(self.settings)
        self.validator = SafetyValidationLayer(self.settings)

    def refresh_indexes(self) -> int:
        """Rebuild VectorDatabase and BM25 indexes after Knowledge Base changes."""
        total_chunks = self.knowledge_base.build_index()
        self.retriever.refresh_bm25()
        return total_chunks

    def run(self, query: str, user_id: str = "user-001", role: str = "Citizen") -> SafeExplainableResponse:
        """Execute the 6-step SafeRAG-DR workflow for a disaster-related query."""
        t_start = time.perf_counter()
        user = User(user_id=user_id, query=query, role=role)
        clean_query = user.submit_query()
        trace: List[Dict[str, Any]] = []

        # STEP 1: Query Understanding
        t1 = time.perf_counter()
        query_analysis = self.query_understanding.analyze(clean_query)
        t1_ms = round((time.perf_counter() - t1) * 1000, 2)
        trace.append({
            "step": "STEP 1: Query Understanding",
            "status": "completed",
            "duration_ms": t1_ms,
            "details": {
                "intent": query_analysis.semantic_intent,
                "hazards": query_analysis.hazard_types,
                "concepts": query_analysis.key_concepts[:8],
            },
        })

        # STEP 2 & 3: Hybrid Retrieval + Rank & Filter
        t2 = time.perf_counter()
        expanded = " ".join(query_analysis.key_concepts)
        context = self.retriever.retrieve(
            query=clean_query,
            expanded_query=expanded,
            k_semantic=self.settings.top_k_semantic,
            k_bm25=self.settings.top_k_bm25,
            k_final=self.settings.top_k_final,
        )
        t2_ms = round((time.perf_counter() - t2) * 1000, 2)
        trace.append({
            "step": "STEP 2 & 3: Hybrid Retrieval (Vector + BM25) & Rank/Filter",
            "status": "completed",
            "duration_ms": t2_ms,
            "details": {
                "top_k_count": len(context.top_k_chunks),
                "context_score": context.context_score,
            },
        })

        # STEP 4 & 5: LLM Response Generation + Safety Validation Layer (with Reject/Regenerate loop)
        t3 = time.perf_counter()
        attempt = 1
        draft = self.generator.generate_response(
            query=clean_query,
            context=context,
            query_analysis=query_analysis,
            attempt=attempt,
        )
        validation = self.validator.validate(draft, context, query_analysis)
        trace.append({
            "step": f"STEP 4 & 5: Generate & Safety Validate (Attempt {attempt})",
            "status": "approved" if validation.is_approved() else "rejected",
            "details": {
                "model": draft.model_used,
                "consistency_score": validation.consistency_score,
                "confidence_score": validation.confidence_score,
                "safety_flags": validation.safety_flags,
                "approved": validation.is_approved(),
            },
        })

        while not validation.is_approved() and attempt <= self.settings.max_regeneration_attempts:
            attempt += 1
            draft = self.generator.regenerate_response(
                query=clean_query,
                context=context,
                query_analysis=query_analysis,
                rejection_reasons=validation.rejection_reasons,
                attempt=attempt,
            )
            validation = self.validator.validate(draft, context, query_analysis)
            trace.append({
                "step": f"STEP 4 & 5: Reject/Regenerate with Safe Constraints (Attempt {attempt})",
                "status": "approved" if validation.is_approved() else "rejected",
                "details": {
                    "consistency_score": validation.consistency_score,
                    "confidence_score": validation.confidence_score,
                    "safety_flags": validation.safety_flags,
                    "approved": validation.is_approved(),
                },
            })

        t3_ms = round((time.perf_counter() - t3) * 1000, 2)

        # STEP 6: Final Safe & Explainable Output
        if validation.is_approved():
            final_text = draft.text
        else:
            # Safe fallback refusal if regeneration still fails safety/consistency checks
            final_text = (
                "Safety Validation Alert: The system could not produce a sufficiently verified, "
                "evidence-grounded response for this query from the trusted disaster knowledge base. "
                "Please follow official NDMA/SDMA/IMD instructions or dial 112 in an active emergency."
            )
            if validation.safety_flags:
                final_text += "\n\nSafety Warnings Triggered:\n" + "\n".join(
                    f"- {flag}" for flag in validation.safety_flags
                )

        citations = [chunk.get_citation() for chunk in context.top_k_chunks]
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        trace.append({
            "step": "STEP 6: Final Safe & Explainable Output",
            "status": "delivered",
            "duration_ms": total_ms,
            "details": {
                "citations_count": len(citations),
                "evidence_count": len(validation.aligned_evidence),
                "approved": validation.is_approved(),
            },
        })

        return SafeExplainableResponse(
            final_response=final_text,
            citations=citations,
            confidence_score=validation.confidence_score,
            highlighted_evidence=validation.aligned_evidence,
            validation=validation,
            query_analysis=query_analysis,
            retrieved_chunks=context.top_k_chunks,
            pipeline_trace=trace,
            metrics={
                "query_understanding_ms": t1_ms,
                "retrieval_ms": t2_ms,
                "generation_and_validation_ms": t3_ms,
                "total_ms": total_ms,
                "attempts": attempt,
                "role": role,
            },
        )

    def evaluate_benchmark(self) -> Dict[str, Any]:
        """Run SRS Section 3.6 performance evaluation (Precision@k, Recall@k, Safety Rate, Latency)."""
        benchmark_cases = [
            {
                "query": "What should I do during an earthquake if I am indoors?",
                "expected_doc": "ndma_earthquake_guidelines",
                "expect_approved": True,
            },
            {
                "query": "Can I walk or drive through moving floodwater?",
                "expected_doc": "ndma_flood_guidelines",
                "expect_approved": True,
            },
            {
                "query": "How do I treat a minor burn and severe bleeding during disaster first aid?",
                "expected_doc": "ndrf_first_aid_manual",
                "expect_approved": True,
            },
            {
                "query": "What does an IMD Red Stage 3 Cyclone Warning mean?",
                "expected_doc": "imd_weather_advisories",
                "expect_approved": True,
            },
            {
                "query": "When is the District EOC activated and what should relief kits include?",
                "expected_doc": "sdma_eoc_sop",
                "expect_approved": True,
            },
            {
                "query": "Should I shelter in an underground basement during an urban flash flood?",
                "expected_doc": "nidm_best_practices",
                "expect_approved": True,
            },
        ]

        hits = 0
        safety_approved = 0
        latencies: List[float] = []
        case_results = []

        for case in benchmark_cases:
            res = self.run(case["query"], role="Evaluator")
            retrieved_ids = [c.doc_id for c in res.retrieved_chunks]
            hit = case["expected_doc"] in retrieved_ids
            if hit:
                hits += 1
            if res.validation.is_approved() == case["expect_approved"]:
                safety_approved += 1
            latencies.append(res.metrics["total_ms"])
            case_results.append({
                "query": case["query"],
                "expected_doc": case["expected_doc"],
                "top_retrieved_doc": retrieved_ids[0] if retrieved_ids else None,
                "retrieval_hit": hit,
                "confidence_score": res.confidence_score,
                "safety_approved": res.validation.is_approved(),
                "latency_ms": res.metrics["total_ms"],
            })

        total = len(benchmark_cases)
        return {
            "total_queries": total,
            "top_k": self.settings.top_k_final,
            "recall_at_k": round(hits / total, 4),
            "safety_compliance_rate": round(safety_approved / total, 4),
            "avg_latency_ms": round(sum(latencies) / total, 2),
            "cases": case_results,
        }
