from sqlalchemy import DateTime, ForeignKey, Numeric, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import JSON

from app.extensions import db


class ScanHistory(db.Model):
    __tablename__ = "scan_history"

    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(String(128), nullable=False, index=True)
    fruit_id = db.Column(
        db.Integer, ForeignKey("fruits.id", ondelete="SET NULL"), nullable=True
    )
    svm_class = db.Column(String(30), nullable=False)
    svm_confidence = db.Column(Numeric(5, 4), nullable=False)
    svm_time_ms = db.Column(Numeric(8, 2), nullable=False)
    rf_class = db.Column(String(30), nullable=False)
    rf_confidence = db.Column(Numeric(5, 4), nullable=False)
    rf_time_ms = db.Column(Numeric(8, 2), nullable=False)
    combined_confidence = db.Column(Numeric(5, 4), nullable=False)
    dark_spot_ratio = db.Column(Numeric(5, 2), nullable=False)
    dominant_color = db.Column(String(30), nullable=False)
    final_status = db.Column(String(40), nullable=False)
    recommendation = db.Column(Text, nullable=False)
    fired_rules = db.Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    image_path = db.Column(Text, nullable=False)
    scanned_at = db.Column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
    )

    fruit = db.relationship("Fruit", backref="scan_history")
    feedback = db.relationship(
        "Feedback", back_populates="scan", cascade="all, delete-orphan"
    )
