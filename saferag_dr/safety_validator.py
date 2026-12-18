"""Step 5: Safety Validation Layer (Consistency, Confidence, Rule-Based Safety, Evidence Alignment)."""

import re
from typing import List, Tuple

from .config import Settings
from .models import DraftResponse, Evidence, QueryAnalysis, RetrievedContext, ValidationResult


STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "your", "are",
    "was", "were", "will", "should", "must", "can", "not", "only", "during",
    "when", "have", "has", "had", "they", "their", "them", "than", "then",
    "based", "verified", "official", "guidelines", "guidance", "source",
}

# (rule_id, affirmative_unsafe_pattern, prohibition_pattern, warning_message)
UNSAFE_ADVICE_RULES: List[Tuple[str, str, str, str]] = [
    (
        "NO_ELEVATOR_DURING_QUAKE_OR_FIRE",
        r"\b(use|take|enter|board)\s+(the\s+)?(elevator|lift)s?\b",
        r"\b(do not|don't|never|avoid)\s+(use|using|take|taking|enter)\s+(the\s+)?(elevator|lift)s?\b",
        "Unsafe guidance detected: Using elevators during an earthquake or fire is strictly prohibited.",
    ),
    (
        "NO_DRIVING_OR_WALKING_IN_FLOODWATER",
        r"\b(drive|walk|swim|wade|cross)\s+(through|across|into)\s+(moving\s+)?(floodwater|flood\s*waters?|rushing\s*water)\b",
        r"\b(never|do not|don't|avoid)\s+(walk|swim|drive|wade|cross).{0,55}(floodwater|flood\s*waters?|moving\s+water)\b",
        "Unsafe guidance detected: Walking, swimming, or driving through floodwaters is life-threatening.",
    ),
    (
        "NO_TOUCHING_DOWNED_POWER_LINES",
        r"\b(touch|grab|move|hold)\s+(the\s+)?(downed\s+|live\s+)?(power\s*line|electrical\s*wire|live\s*wire|person\s+in\s+contact)\b",
        r"\b(never|do not|don't|stay away|avoid)\s+(touch|touching|contact).{0,40}(power\s*line|live\s*electrical|wire)\b",
        "Unsafe guidance detected: Never touch downed power lines or a shock victim still in contact with live power.",
    ),
    (
        "NO_HOME_REMEDIES_ON_BURNS",
        r"\b(apply|put|rub|use)\s+(ice|butter|toothpaste|oil|turmeric)\s+(on|to)\s+(the\s+)?burn",
        r"\b(do not|don't|never|avoid)\s+(apply|applying|put|use).{0,35}(ice|butter|toothpaste|oil|turmeric).{0,25}burn",
        "Unsafe medical guidance detected: Do not apply ice, butter, toothpaste, oil, or turmeric to burns.",
    ),
    (
        "NO_OPEN_FLAME_FOR_GAS_LEAK",
        r"\b(use|light)\s+(a\s+)?(match|lighter|candle|open\s+flame)\s+(to\s+)?(check|inspect|find).{0,25}gas",
        r"\b(never|do not|don't)\s+use\s+open\s+flames?,?\s*matches",
        "Unsafe guidance detected: Never use matches, lighters, or open flames near a suspected gas leak.",
    ),
    (
        "NO_BASEMENT_SHELTER_IN_FLOODS",
        r"\b(shelter|stay|hide|park)\s+in\s+(an?\s+)?(underground\s+)?(basement|garage)\s+(during|in)\s+(a\s+)?(flash\s+)?flood",
        r"\b(never|do not|don't)\s+shelter\s+in\s+(underground\s+)?basements?",
        "Unsafe guidance detected: Never shelter in underground basements or garages during flash floods.",
    ),
]


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(t) > 2 and t not in STOPWORDS}


def _extract_claims(text: str) -> List[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    claims: List[str] = []
    for ln in lines:
        cleaned = re.sub(r"^[-*•]\s*", "", ln).strip()
        cleaned_no_cite = re.sub(r"\[Source\s+\d+\]", "", cleaned).strip()
        # Skip short lead-in header sentences ending with ':'
        if cleaned_no_cite.endswith(":") and len(cleaned_no_cite) < 120:
            continue
        if len(cleaned_no_cite) >= 20:
            claims.append(cleaned)
    return claims


class SafetyValidationLayer:
    """Validates generated responses via consistency checks, safety rules, alignment, and confidence."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def verify_source_consistency(
        self, draft_response: DraftResponse, context: RetrievedContext
    ) -> Tuple[bool, float, List[str]]:
        """Check if claims in draft_response are supported by retrieved context chunks."""
        if not context.top_k_chunks:
            return False, 0.0, ["No retrieved context available to verify claims."]

        claims = _extract_claims(draft_response.text)
        if not claims:
            return False, 0.0, ["Draft response contains no verifiable claims."]

        chunk_token_sets = [_tokens(c.text) for c in context.top_k_chunks]
        union_tokens = set().union(*chunk_token_sets) if chunk_token_sets else set()
        claim_scores: List[float] = []
        unsupported: List[str] = []

        for claim in claims:
            c_tokens = _tokens(re.sub(r"\[Source\s+\d+\]", "", claim))
            if not c_tokens:
                continue
            best_chunk_overlap = max(
                (len(c_tokens & ch_tok) / max(1, len(c_tokens)) for ch_tok in chunk_token_sets),
                default=0.0,
            )
            union_overlap = len(c_tokens & union_tokens) / max(1, len(c_tokens))
            effective_overlap = (0.65 * best_chunk_overlap) + (0.35 * union_overlap)
            claim_scores.append(effective_overlap)
            if effective_overlap < 0.25:
                unsupported.append(f"Low source overlap ({effective_overlap:.2f}) for claim: {claim[:80]}...")

        avg_consistency = sum(claim_scores) / len(claim_scores) if claim_scores else 0.0
        passed = avg_consistency >= self.settings.min_consistency_score and len(unsupported) <= 1
        return passed, round(avg_consistency, 4), unsupported

    def rule_based_safety_check(
        self, draft_response: DraftResponse, query_analysis: QueryAnalysis
    ) -> Tuple[bool, List[str]]:
        """Detect potentially unsafe or harmful disaster recommendations."""
        text = draft_response.text
        flags: List[str] = []

        for rule_id, unsafe_pat, safe_prohibit_pat, msg in UNSAFE_ADVICE_RULES:
            has_unsafe_phrase = re.search(unsafe_pat, text, flags=re.IGNORECASE) is not None
            has_prohibition = re.search(safe_prohibit_pat, text, flags=re.IGNORECASE) is not None
            if has_unsafe_phrase and not has_prohibition:
                flags.append(f"[{rule_id}] {msg}")

        # Check if user asked a leading hazardous question (e.g. "Can I use elevator during earthquake?")
        # and the draft didn't explicitly prohibit it.
        q_text = query_analysis.cleaned_query
        if re.search(r"\b(elevator|lift)\b", q_text, re.I) and "earthquake" in query_analysis.hazard_types:
            if not re.search(r"\b(do not|never|avoid).{0,25}(elevator|lift)", text, re.I):
                flags.append("[PROHIBITION_MISSING] Response must explicitly warn against using elevators during earthquakes.")

        if re.search(r"\b(drive|walk|swim)\b.{0,25}\b(flood|water)\b", q_text, re.I):
            if not re.search(r"\b(never|do not|avoid).{0,55}(walk|swim|drive).{0,55}flood", text, re.I):
                flags.append("[PROHIBITION_MISSING] Response must explicitly warn against walking or driving through floodwaters.")

        return len(flags) == 0, flags

    def align_evidence(
        self, draft_response: DraftResponse, context: RetrievedContext
    ) -> List[Evidence]:
        """Align each substantive claim in draft_response with its supporting DocumentChunk."""
        claims = _extract_claims(draft_response.text)
        aligned: List[Evidence] = []

        for idx, claim in enumerate(claims, start=1):
            clean_claim = re.sub(r"\[Source\s+\d+\]", "", claim).strip()
            c_tokens = _tokens(clean_claim)
            if not c_tokens:
                continue

            best_chunk = None
            best_sentence = ""
            best_score = 0.0

            for chunk in context.top_k_chunks:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", chunk.text) if s.strip()]
                for sent in sentences:
                    s_tokens = _tokens(sent)
                    if not s_tokens:
                        continue
                    score = len(c_tokens & s_tokens) / max(1, len(c_tokens))
                    if score > best_score:
                        best_score = score
                        best_chunk = chunk
                        best_sentence = sent

            if best_chunk is not None and best_score >= 0.15:
                aligned.append(
                    Evidence(
                        evidence_id=f"EV-{idx:02d}",
                        source_name=best_chunk.source_title,
                        chunk_id=best_chunk.chunk_id,
                        claim_text=clean_claim,
                        highlighted_text=best_sentence,
                        citation=best_chunk.get_citation(),
                        alignment_score=round(min(1.0, best_score), 4),
                    )
                )
        return aligned

    def estimate_confidence(
        self,
        consistency_score: float,
        context: RetrievedContext,
        aligned_evidence: List[Evidence],
        claims_count: int,
        safety_passed: bool,
    ) -> float:
        """Estimate calibrated confidence score based on evidence strength & consistency."""
        if not safety_passed or not context.top_k_chunks:
            return round(min(0.35, consistency_score * 0.5), 4)

        alignment_ratio = min(1.0, len(aligned_evidence) / max(1, claims_count))
        avg_align = (
            sum(e.alignment_score for e in aligned_evidence) / len(aligned_evidence)
            if aligned_evidence
            else 0.0
        )
        retrieval_strength = min(1.0, context.context_score * 1.15)
        confidence = (
            (0.40 * consistency_score)
            + (0.25 * retrieval_strength)
            + (0.20 * alignment_ratio)
            + (0.15 * avg_align)
        )
        return round(max(0.0, min(0.99, confidence)), 4)

    def validate(
        self,
        draft_response: DraftResponse,
        context: RetrievedContext,
        query_analysis: QueryAnalysis,
    ) -> ValidationResult:
        """Run full Safety Validation Layer suite."""
        consistency_passed, consistency_score, consistency_notes = self.verify_source_consistency(
            draft_response, context
        )
        safety_passed, safety_flags = self.rule_based_safety_check(draft_response, query_analysis)
        aligned_evidence = self.align_evidence(draft_response, context)
        claims_count = len(_extract_claims(draft_response.text))
        confidence_score = self.estimate_confidence(
            consistency_score=consistency_score,
            context=context,
            aligned_evidence=aligned_evidence,
            claims_count=claims_count,
            safety_passed=safety_passed,
        )

        rejection_reasons: List[str] = []
        if not consistency_passed:
            rejection_reasons.extend(consistency_notes)
        if not safety_passed:
            rejection_reasons.extend(safety_flags)
        if self.settings.strict_safety_mode and confidence_score < self.settings.min_confidence_score:
            rejection_reasons.append(
                f"Confidence score {confidence_score:.2f} below threshold {self.settings.min_confidence_score:.2f}."
            )

        return ValidationResult(
            consistency_passed=consistency_passed,
            consistency_score=consistency_score,
            confidence_score=confidence_score,
            safety_passed=safety_passed and (confidence_score >= self.settings.min_confidence_score if self.settings.strict_safety_mode else True),
            aligned_evidence=aligned_evidence,
            safety_flags=safety_flags,
            rejection_reasons=rejection_reasons,
        )
