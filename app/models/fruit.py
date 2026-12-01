from sqlalchemy import DateTime, String, Text, func

from app.extensions import db


class Fruit(db.Model):
    __tablename__ = "fruits"

    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(String(50), nullable=False)
    slug = db.Column(String(50), unique=True, nullable=False)
    fresh_traits = db.Column(Text, nullable=False)
    storage_tips = db.Column(Text, nullable=False)
    created_at = db.Column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
