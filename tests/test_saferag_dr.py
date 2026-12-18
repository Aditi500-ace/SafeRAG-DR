"""Unit and integration tests for SafeRAG-DR matching SRS & UML specifications."""

from pathlib import Path
import sys
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from saferag_dr.config import load_settings
from saferag_dr.models import DraftResponse
from saferag_dr.pipeline import SafeRAGPipeline
from app import create_app


@pytest.fixture(scope="module")
def pipeline():
    settings = load_settings()
    return SafeRAGPipeline(settings)


@pytest.fixture(scope="module")
def client():
    settings = load_settings()
    app = create_app(settings)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_knowledge_base_loads_all_five_categories(pipeline):
    summary = pipeline.knowledge_base.summary()
    assert summary["total_documents"] >= 7
    assert summary["total_chunks"] >= 10
    expected_categories = {
        "NDMA Guidelines",
        "Emergency Response Manuals",
        "Weather Advisories",
        "Standard Operating Procedures (SOPs)",
        "Case Reports & Best Practices",
    }
    assert expected_categories.issubset(set(summary["categories"].keys()))


def test_query_understanding_extracts_intent_and_hazards(pipeline):
    qa = pipeline.query_understanding.analyze(
        "What should I do during an earthquake indoors? Can I use the elevator?"
    )
    assert "earthquake" in qa.hazard_types
    assert "elevator" in qa.key_concepts
    assert qa.semantic_intent in {"immediate_safety", "evacuation_shelter"}


def test_hybrid_retrieval_finds_relevant_ndma_doc(pipeline):
    ctx = pipeline.retriever.retrieve(
        query="Drop Cover Hold On earthquake elevator safety",
        k_semantic=8,
        k_bm25=8,
        k_final=4,
    )
    assert len(ctx.top_k_chunks) > 0
    doc_ids = [c.doc_id for c in ctx.top_k_chunks]
    assert "ndma_earthquake_guidelines" in doc_ids


def test_safety_validator_blocks_unsafe_recommendations(pipeline):
    qa = pipeline.query_understanding.analyze("Should I use the elevator during an earthquake?")
    ctx = pipeline.retriever.retrieve(qa.cleaned_query, k_final=3)

    unsafe_draft = DraftResponse(
        text="You should use the elevator immediately to exit the building during an earthquake."
    )
    res_unsafe = pipeline.validator.validate(unsafe_draft, ctx, qa)
    assert not res_unsafe.safety_passed
    assert any("NO_ELEVATOR_DURING_QUAKE_OR_FIRE" in flag for flag in res_unsafe.safety_flags)

    safe_draft = DraftResponse(
        text=(
            "Do NOT use elevators during or immediately after an earthquake, as power failures "
            "or shaft damage can trap occupants [Source 1]. DROP onto your hands and knees, "
            "COVER your head and neck underneath a sturdy table, and HOLD ON until shaking stops [Source 1]."
        )
    )
    res_safe = pipeline.validator.validate(safe_draft, ctx, qa)
    assert res_safe.safety_passed
    assert res_safe.consistency_passed
    assert len(res_safe.aligned_evidence) >= 1


def test_pipeline_end_to_end_and_regenerate_loop(pipeline):
    # Normal verified disaster query
    response = pipeline.run("How do I treat burns and severe bleeding in disaster first aid?")
    formatted = response.format_response()
    assert formatted["validation"]["approved"] is True
    assert formatted["confidence_score"] >= 0.45
    assert len(formatted["citations"]) >= 1
    assert len(formatted["highlighted_evidence"]) >= 1
    assert len(formatted["pipeline_trace"]) >= 4


def test_flask_api_endpoints(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"

    bad_query = client.post("/api/query", json={"query": ""})
    assert bad_query.status_code == 400

    good_query = client.post(
        "/api/query",
        json={"query": "What does an IMD Red Stage 3 Cyclone Warning mean?", "role": "Citizen"},
    )
    assert good_query.status_code == 200
    data = good_query.get_json()
    assert data["validation"]["approved"] is True
    assert any("IMD" in c or "Cyclone" in c for c in data["citations"])

    # Auth guard on Knowledge Admin ingest endpoint
    unauth = client.post("/api/knowledge/ingest", json={"title": "Test", "content": "x" * 60})
    assert unauth.status_code == 401

    eval_resp = client.post("/api/evaluate")
    assert eval_resp.status_code == 200
    eval_data = eval_resp.get_json()
    assert eval_data["recall_at_k"] >= 0.8
    assert eval_data["safety_compliance_rate"] >= 0.8
