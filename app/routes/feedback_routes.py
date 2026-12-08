import json
import os

from flask import Blueprint, current_app, jsonify, request
from sqlalchemy import func

from app.errors import ApiError
from app.extensions import db
from app.models import Feedback, ScanHistory


feedback_bp = Blueprint("feedback", __name__)

FRESHNESS_CLASSES = {"segar", "kurang_segar", "busuk"}
STATUS_TO_CLASS = {"Segar": "segar", "Kurang segar": "kurang_segar", "Busuk": "busuk"}
FRUIT_SLUGS = {"apel", "jeruk", "pisang"}


def serialize_feedback(feedback):
    return {
        "id": feedback.id,
        "scan_id": feedback.scan_id,
        "svm_predicted": feedback.svm_predicted,
        "rf_predicted": feedback.rf_predicted,
        "final_predicted": feedback.final_predicted,
        "correct_status": feedback.correct_status,
        "fruit_predicted": feedback.fruit_predicted,
        "correct_fruit": feedback.correct_fruit,
        "notes": feedback.notes,
        "created_at": feedback.created_at.isoformat() if feedback.created_at else None,
    }


@feedback_bp.post("/feedback")
def create_feedback():
    body = request.get_json(silent=True) or {}
    scan_id = body.get("scan_id")
    user_id = (body.get("user_id") or "").strip()
    correct_status = body.get("correct_status")
    correct_fruit = body.get("correct_fruit")
    notes = body.get("notes")

    if not isinstance(scan_id, int) or isinstance(scan_id, bool):
        raise ApiError("scan_id wajib berupa angka. Simpan hasil scan terlebih dahulu.", 400)
    if not user_id:
        raise ApiError("user_id wajib diisi.", 400)
    if correct_status not in FRESHNESS_CLASSES:
        raise ApiError("correct_status harus salah satu dari: segar, kurang_segar, busuk.", 400)
    if correct_fruit is not None and correct_fruit not in FRUIT_SLUGS:
        raise ApiError("correct_fruit harus salah satu dari: apel, jeruk, pisang.", 400)
    if notes is not None and not isinstance(notes, str):
        raise ApiError("notes harus berupa teks.", 400)

    scan = db.session.get(ScanHistory, scan_id)
    if scan is None or scan.user_id != user_id:
        raise ApiError("Riwayat scan tidak ditemukan.", 404)

    feedback = Feedback(
        scan_id=scan.id,
        svm_predicted=scan.svm_class,
        rf_predicted=scan.rf_class,
        final_predicted=scan.final_status,
        correct_status=correct_status,
        fruit_predicted=scan.fruit.slug if scan.fruit else None,
        correct_fruit=correct_fruit,
        notes=(notes or "").strip() or None,
    )
    db.session.add(feedback)
    db.session.commit()
    return jsonify({"status": "success", "data": serialize_feedback(feedback)}), 201


def _accuracy(correct, total):
    return round(correct / total, 4) if total else None


@feedback_bp.get("/evaluation/summary")
def evaluation_summary():
    rows = db.session.query(
        Feedback.svm_predicted, Feedback.rf_predicted, Feedback.final_predicted,
        Feedback.correct_status, Feedback.fruit_predicted, Feedback.correct_fruit,
    ).all()
    total = len(rows)
    svm_correct = sum(r.svm_predicted == r.correct_status for r in rows)
    rf_correct = sum(r.rf_predicted == r.correct_status for r in rows)
    decided = [r for r in rows if r.final_predicted in STATUS_TO_CLASS]
    final_correct = sum(STATUS_TO_CLASS[r.final_predicted] == r.correct_status for r in decided)
    with_fruit = [r for r in rows if r.correct_fruit and r.fruit_predicted]
    fruit_correct = sum(r.fruit_predicted == r.correct_fruit for r in with_fruit)

    metrics_path = os.path.join(current_app.config["MODEL_DIR"], "evaluation_metrics.json")
    offline = None
    if os.path.isfile(metrics_path):
        with open(metrics_path, encoding="utf-8") as file:
            offline = json.load(file)

    status_counts = dict(
        db.session.query(ScanHistory.final_status, func.count(ScanHistory.id))
        .group_by(ScanHistory.final_status)
        .all()
    )

    return jsonify(
        {
            "status": "success",
            "data": {
                "feedback": {
                    "total": total,
                    "svm_accuracy": _accuracy(svm_correct, total),
                    "rf_accuracy": _accuracy(rf_correct, total),
                    "final_accuracy": _accuracy(final_correct, len(decided)),
                    "final_undecided": total - len(decided),
                    "fruit_accuracy": _accuracy(fruit_correct, len(with_fruit)),
                    "fruit_reports": len(with_fruit),
                },
                "saved_scans": {
                    "total": sum(status_counts.values()),
                    "by_status": status_counts,
                },
                "offline_evaluation": offline,
            },
        }
    ), 200
