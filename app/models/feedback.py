from sqlalchemy import DateTime, ForeignKey, String, Text, func

from app.extensions import db


class Feedback(db.Model):
    __tablename__ = "feedback"

    id = db.Column(db.Integer, primary_key=True)
    scan_id = db.Column(
        db.Integer, ForeignKey("scan_history.id", ondelete="CASCADE"), nullable=False
    )
    svm_predicted = db.Column(String(30), nullable=False)
    rf_predicted = db.Column(String(30), nullable=False)
    final_predicted = db.Column(String(40), nullable=False)
    correct_status = db.Column(String(30), nullable=False)
    fruit_predicted = db.Column(String(50), nullable=True)
    correct_fruit = db.Column(String(50), nullable=True)
    notes = db.Column(Text, nullable=True)
    created_at = db.Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    scan = db.relationship("ScanHistory", back_populates="feedback")
