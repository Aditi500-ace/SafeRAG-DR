"""Step 4: LLM Response Generator (external LLM APIs + grounded local synthesizer)."""

import re
from typing import List, Optional, Tuple
import requests

from .config import Settings
from .models import DocumentChunk, DraftResponse, QueryAnalysis, RetrievedContext


SYSTEM_PROMPT = (
    "You are SafeRAG-DR, a safety-aware disaster response assistant. "
    "Answer ONLY using facts explicitly present in the provided Trusted Disaster Context. "
    "Cite sources inline as [Source 1], [Source 2], etc. "
    "Never invent procedures, dosages, phone numbers, or unverified remedies. "
    "If the context does not support a safe answer, state clearly what is missing."
)


def _tokenize_content(text: str) -> set[str]:
    stop = {
        "the", "and", "for", "with", "that", "this", "from", "into", "your", "are",
        "was", "were", "will", "should", "must", "can", "not", "only", "during",
        "when", "have", "has", "had", "they", "their", "them", "than", "then",
    }
    return {t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) > 2 and t not in stop}


class LLMResponseGenerator:
    """Generates context-grounded draft responses and supports safe constraint regeneration."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate_response(
        self,
        query: str,
        context: RetrievedContext,
        query_analysis: QueryAnalysis,
        attempt: int = 1,
        safety_constraints: Optional[List[str]] = None,
    ) -> DraftResponse:
        """Generate a context-aware draft response."""
        constraints = list(safety_constraints or [])
        if not context.top_k_chunks:
            return DraftResponse(
                text=(
                    "No verified disaster response guidelines matching this query were found in "
                    "the trusted knowledge base. Please consult official NDMA/SDMA/IMD bulletins "
                    "or contact emergency services (112)."
                ),
                attempt=attempt,
                model_used=f"{self.settings.llm_provider}-safe-fallback",
                constraints_applied=constraints,
            )

        provider = self.settings.llm_provider
        if provider == "openai" and self.settings.openai_api_key:
            text = self._call_openai(query, context, constraints)
            model_used = f"openai:{self.settings.openai_model}"
        elif provider == "gemini" and self.settings.gemini_api_key:
            text = self._call_gemini(query, context, constraints)
            model_used = f"gemini:{self.settings.gemini_model}"
        elif provider == "ollama":
            text = self._call_ollama(query, context, constraints)
            model_used = f"ollama:{self.settings.ollama_model}"
        else:
            text = self._local_grounded_synthesis(query, context, query_analysis, constraints)
            model_used = "local-grounded-synthesizer"

        return DraftResponse(
            text=text.strip(),
            attempt=attempt,
            model_used=model_used,
            constraints_applied=constraints,
        )

    def regenerate_response(
        self,
        query: str,
        context: RetrievedContext,
        query_analysis: QueryAnalysis,
        rejection_reasons: List[str],
        attempt: int,
    ) -> DraftResponse:
        """Regenerate response with stricter safety constraints after Safety Layer rejection."""
        constraints = [
            "Strictly cite only verbatim-supported facts from retrieved context.",
            "Explicitly warn against any hazardous action mentioned in the query.",
            "Remove all unverified or potentially unsafe statements.",
            *[f"Address safety issue: {r}" for r in rejection_reasons],
        ]
        return self.generate_response(
            query=query,
            context=context,
            query_analysis=query_analysis,
            attempt=attempt,
            safety_constraints=constraints,
        )

    def _build_prompt(self, query: str, context: RetrievedContext, constraints: List[str]) -> str:
        constraint_block = ""
        if constraints:
            constraint_block = "\nSafety Constraints:\n" + "\n".join(f"- {c}" for c in constraints)
        return (
            f"User Query: {query}\n"
            f"Trusted Disaster Context:\n{context.get_context_text()}"
            f"{constraint_block}\n\n"
            "Provide a clear, actionable, safety-verified response grounded strictly in the sources above. "
            "Include inline citations like [Source 1]."
        )

    def _call_openai(self, query: str, context: RetrievedContext, constraints: List[str]) -> str:
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        resp = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {self.settings.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.settings.openai_model,
                "temperature": self.settings.llm_temperature,
                "max_tokens": self.settings.llm_max_tokens,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": self._build_prompt(query, context, constraints)},
                ],
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def _call_gemini(self, query: str, context: RetrievedContext, constraints: List[str]) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.settings.gemini_model}:generateContent?key={self.settings.gemini_api_key}"
        )
        prompt = f"{SYSTEM_PROMPT}\n\n{self._build_prompt(query, context, constraints)}"
        resp = requests.post(
            url,
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.settings.llm_temperature,
                    "maxOutputTokens": self.settings.llm_max_tokens,
                },
            },
            timeout=30,
        )
        resp.raise_for_status()
        return resp.json()["candidates"][0]["content"]["parts"][0]["text"]

    def _call_ollama(self, query: str, context: RetrievedContext, constraints: List[str]) -> str:
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/generate"
        prompt = f"{SYSTEM_PROMPT}\n\n{self._build_prompt(query, context, constraints)}"
        resp = requests.post(
            url,
            json={
                "model": self.settings.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": self.settings.llm_temperature},
            },
            timeout=45,
        )
        resp.raise_for_status()
        return resp.json()["response"]

    def _local_grounded_synthesis(
        self,
        query: str,
        context: RetrievedContext,
        query_analysis: QueryAnalysis,
        constraints: List[str],
    ) -> str:
        """Deterministic, evidence-grounded local synthesizer for offline/no-key execution."""
        q_terms = _tokenize_content(query) | set(query_analysis.key_concepts)
        if constraints:
            q_terms |= _tokenize_content(" ".join(constraints))
        scored_lines: List[Tuple[float, str, int, DocumentChunk]] = []
        seen_lines: set[str] = set()

        for src_idx, chunk in enumerate(context.top_k_chunks, start=1):
            raw_lines = [ln.strip() for ln in chunk.text.splitlines() if ln.strip()]
            for line in raw_lines:
                # Skip bare section headings
                if re.match(r"^\d+\.\s+[A-Z].{3,80}$", line) and not line.endswith("."):
                    continue
                clean_line = re.sub(r"^[-*•]\s*", "", line).strip()
                if len(clean_line) < 25:
                    continue
                norm_key = clean_line.lower()
                if norm_key in seen_lines:
                    continue
                seen_lines.add(norm_key)

                line_terms = _tokenize_content(clean_line)
                overlap = len(q_terms & line_terms)
                # Boost safety-critical negative rules ("Do NOT", "NEVER", "Avoid")
                safety_boost = 0.6 if re.search(r"\b(do not|never|avoid|warning|immediately)\b", clean_line, re.I) else 0.0
                score = (overlap * 1.4) + (chunk.relevance_score * 2.0) + safety_boost
                scored_lines.append((score, clean_line, src_idx, chunk))

        scored_lines.sort(key=lambda item: item[0], reverse=True)
        selected = scored_lines[:5]

        if not selected:
            first_chunk = context.top_k_chunks[0]
            return (
                f"Based on {first_chunk.source_title}, follow official disaster guidance: "
                f"{first_chunk.text[:320].strip()} [Source 1]."
            )

        hazards_label = ", ".join(h.replace("_", " ").title() for h in query_analysis.hazard_types)
        intro = f"Based on verified official guidelines for {hazards_label} ({query_analysis.semantic_intent.replace('_', ' ')}):"
        if constraints:
            intro = f"Verified Safe Guidance ({hazards_label}) — strictly grounded in official sources:"

        bullets = [f"- {text} [Source {src_idx}]" for _, text, src_idx, _ in selected]
        return f"{intro}\n" + "\n".join(bullets)
