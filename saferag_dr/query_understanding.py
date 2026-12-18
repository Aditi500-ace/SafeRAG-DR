"""Step 1: Query Understanding module (intent classification & key concept extraction)."""

import re
from typing import Dict, List, Tuple
from .models import QueryAnalysis


HAZARD_KEYWORDS: Dict[str, List[str]] = {
    "flood": [
        "flood", "flooding", "floodwater", "waterlogging", "submerged", "inundation",
        "flash flood", "river", "overflow", "drowning", "basement",
    ],
    "earthquake": [
        "earthquake", "quake", "seismic", "tremor", "aftershock", "shaking",
        "drop cover hold", "elevator", "collapse", "gas leak",
    ],
    "cyclone": [
        "cyclone", "hurricane", "typhoon", "storm surge", "landfall", "gale",
        "coastal", "eye of the cyclone", "wind",
    ],
    "heatwave": [
        "heatwave", "heat wave", "heatstroke", "sunstroke", "dehydration",
        "ors", "hot", "sun exposure", "temperature",
    ],
    "landslide": [
        "landslide", "mudslide", "slope", "hill", "debris flow", "retaining wall",
    ],
    "medical_first_aid": [
        "first aid", "bleeding", "burn", "burns", "fracture", "spinal", "neck injury",
        "cpr", "shock", "electrical shock", "wound", "triage", "injured",
    ],
    "weather_alert": [
        "imd", "alert", "warning", "red alert", "orange alert", "yellow alert",
        "pre-cyclone", "rainfall", "advisory", "bulletin",
    ],
    "eoc_operations": [
        "eoc", "sop", "relief", "evacuation", "shelter", "ndrf", "sdrf",
        "rescue", "command post", "ddma", "sdma", "convoy", "ration",
    ],
}

INTENT_PATTERNS: List[Tuple[str, List[str]]] = [
    ("first_aid_medical", ["bleeding", "burn", "burns", "fracture", "cpr", "first aid", "injury", "heatstroke", "shock", "wound"]),
    ("warning_interpretation", ["stage", "red alert", "orange alert", "yellow alert", "warning", "imd", "advisory", "bulletin", "watch"]),
    ("evacuation_shelter", ["evacuate", "evacuation", "shelter", "leave", "escape", "basement", "higher ground", "assembly"]),
    ("eoc_operations", ["sop", "eoc", "relief kit", "coordination", "ndrf", "sdrf", "command", "convoy", "golden period"]),
    ("immediate_safety", ["what should i do", "during", "right now", "safe", "can i", "should i", "how to survive", "actions"]),
    ("preparedness", ["prepare", "preparedness", "go-bag", "emergency kit", "before", "stock", "checklist"]),
]

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for",
    "from", "how", "i", "if", "in", "is", "it", "me", "my", "of", "on", "or",
    "our", "should", "the", "there", "this", "to", "use", "we", "what", "when",
    "where", "which", "who", "why", "with", "would", "you", "your",
}


class QueryUnderstanding:
    """Analyzes user disaster queries to determine intent and extract key concepts."""

    def understand_intent(self, query: str) -> str:
        """Classify the primary disaster response intent of the user query."""
        q_lower = query.lower()
        for intent, keywords in INTENT_PATTERNS:
            if any(kw in q_lower for kw in keywords):
                return intent
        return "general_disaster_guidance"

    def extract_concepts(self, query: str) -> List[str]:
        """Extract key domain terms and normalized concepts from the query."""
        tokens = re.findall(r"[a-zA-Z0-9\-]+", query.lower())
        concepts: List[str] = []
        for token in tokens:
            if len(token) > 2 and token not in STOPWORDS and token not in concepts:
                concepts.append(token)

        # Add matched multi-word hazard/domain phrases
        q_lower = query.lower()
        for phrases in HAZARD_KEYWORDS.values():
            for phrase in phrases:
                if " " in phrase and phrase in q_lower and phrase not in concepts:
                    concepts.append(phrase)
        return concepts

    def detect_hazards(self, query: str) -> List[str]:
        """Identify disaster types referenced in the query using word-boundary matching."""
        q_lower = query.lower()
        detected = []
        for hazard, keywords in HAZARD_KEYWORDS.items():
            if any(re.search(rf"\b{re.escape(kw)}\b", q_lower) for kw in keywords):
                detected.append(hazard)
        return detected or ["general"]

    def analyze(self, query: str) -> QueryAnalysis:
        """Run full query understanding and return QueryAnalysis."""
        cleaned = re.sub(r"\s+", " ", query).strip()
        q_lower = cleaned.lower()
        urgent_markers = ["immediately", "right now", "trapped", "bleeding", "rising water", "shaking", "emergency", "help"]
        return QueryAnalysis(
            raw_query=query,
            cleaned_query=cleaned,
            semantic_intent=self.understand_intent(cleaned),
            key_concepts=self.extract_concepts(cleaned),
            hazard_types=self.detect_hazards(cleaned),
            is_emergency_urgent=any(m in q_lower for m in urgent_markers),
        )
