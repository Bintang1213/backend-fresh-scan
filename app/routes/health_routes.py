from flask import Blueprint, jsonify

from app.services.ml import model_available


health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health_check():
    return jsonify({"status": "ok", "model_available": model_available()}), 200
