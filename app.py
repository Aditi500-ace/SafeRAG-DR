"""Flask Middleware & REST API Server for SafeRAG-DR (Architecture Diagram Layer 2)."""

from pathlib import Path
from typing import Optional
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

from saferag_dr.config import Settings, load_settings
from saferag_dr.pipeline import SafeRAGPipeline


def create_app(custom_settings: Optional[Settings] = None) -> Flask:
    """Application factory creating the Flask middleware and initializing SafeRAGPipeline."""
    settings = custom_settings or load_settings()
    base_dir = Path(__file__).resolve().parent

    app = Flask(
        __name__,
        template_folder=str(base_dir / "templates"),
        static_folder=str(base_dir / "static"),
    )
    app.config["SECRET_KEY"] = settings.secret_key
    CORS(app, resources={r"/api/*": {"origins": settings.cors_origins}})

    pipeline = SafeRAGPipeline(settings)
    app.extensions["saferag_pipeline"] = pipeline
    app.extensions["saferag_settings"] = settings

    @app.errorhandler(400)
    def handle_bad_request(err):
        return jsonify({"error": "Bad Request", "message": str(err)}), 400

    @app.errorhandler(401)
    def handle_unauthorized(err):
        return jsonify({"error": "Unauthorized", "message": str(err)}), 401

    @app.errorhandler(404)
    def handle_not_found(err):
        return jsonify({"error": "Not Found", "message": str(err)}), 404

    @app.errorhandler(500)
    def handle_internal_error(err):
        return jsonify({"error": "Internal Server Error", "message": str(err)}), 500

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        kb_summary = pipeline.knowledge_base.summary()
        return jsonify({
            "status": "ok",
            "service": "SafeRAG-DR",
            "llm_provider": settings.llm_provider,
            "vector_db_backend": kb_summary["vector_db_backend"],
            "embedding_backend": kb_summary["embedding_backend"],
            "total_documents": kb_summary["total_documents"],
            "total_chunks": kb_summary["total_chunks"],
            "strict_safety_mode": settings.strict_safety_mode,
        })

    @app.route("/api/query", methods=["POST"])
    def query_endpoint():
        payload = request.get_json(silent=True) or {}
        query = (payload.get("query") or "").strip()
        if not query:
            return jsonify({"error": "Validation Error", "message": "Field 'query' is required."}), 400
        if len(query) > 1000:
            return jsonify({"error": "Validation Error", "message": "Query exceeds 1000 characters."}), 400

        user_id = str(payload.get("user_id") or "web-user-01")
        role = str(payload.get("role") or "Citizen")
        response = pipeline.run(query=query, user_id=user_id, role=role)
        return jsonify(response.format_response())

    @app.route("/api/knowledge", methods=["GET"])
    def list_knowledge():
        return jsonify(pipeline.knowledge_base.summary())

    @app.route("/api/knowledge/ingest", methods=["POST"])
    def ingest_knowledge():
        api_key = request.headers.get("X-Admin-Key", "")
        if settings.admin_api_key and api_key != settings.admin_api_key:
            return jsonify({
                "error": "Unauthorized",
                "message": "Valid X-Admin-Key header is required for Knowledge Admin ingestion.",
            }), 401

        payload = request.get_json(silent=True) or {}
        title = (payload.get("title") or "").strip()
        content = (payload.get("content") or "").strip()
        resource_type = (payload.get("resource_type") or "NDMA Guidelines").strip()
        authority = (payload.get("authority") or "Official Disaster Authority").strip()
        reference_code = (payload.get("reference_code") or "").strip()
        category_folder = (payload.get("category_folder") or "ndma_guidelines").strip()

        if not title or len(content) < 40:
            return jsonify({
                "error": "Validation Error",
                "message": "Both 'title' and 'content' (at least 40 characters) are required.",
            }), 400

        result = pipeline.knowledge_base.ingest_document(
            title=title,
            resource_type=resource_type,
            content=content,
            authority=authority,
            reference_code=reference_code,
            category_folder=category_folder,
        )
        pipeline.retriever.refresh_bm25()
        return jsonify({"status": "indexed", **result}), 201

    @app.route("/api/evaluate", methods=["POST"])
    def evaluate_endpoint():
        return jsonify(pipeline.evaluate_benchmark())

    return app


if __name__ == "__main__":
    cfg = load_settings()
    flask_app = create_app(cfg)
    flask_app.run(host=cfg.flask_host, port=cfg.flask_port, debug=cfg.flask_debug)
