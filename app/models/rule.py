from sqlalchemy import DateTime, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.types import JSON

from app.extensions import db


class Rule(db.Model):
    __tablename__ = "rules"

    id = db.Column(db.Integer, primary_key=True)
    code = db.Column(String(15), unique=True, nullable=False)
    conditions = db.Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    conclusion = db.Column(JSON().with_variant(JSONB, "postgresql"), nullable=False)
    priority = db.Column(Integer, nullable=False)
    is_active = db.Column(
        db.Boolean, nullable=False, default=True, server_default=db.true()
    )
    created_at = db.Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
