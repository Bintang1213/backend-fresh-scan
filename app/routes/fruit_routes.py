from flask import Blueprint, jsonify

from app.models import Fruit


fruit_bp = Blueprint("fruits", __name__)


def serialize_fruit(fruit):
    return {
        "id": fruit.id,
        "name": fruit.name,
        "slug": fruit.slug,
        "fresh_traits": fruit.fresh_traits,
        "storage_tips": fruit.storage_tips,
    }


@fruit_bp.get("/fruits")
def list_fruits():
    fruits = Fruit.query.order_by(Fruit.id.asc()).all()
    return jsonify(
        {
            "status": "success",
            "data": [serialize_fruit(fruit) for fruit in fruits],
        }
    ), 200


@fruit_bp.get("/fruits/<int:fruit_id>")
def get_fruit(fruit_id):
    fruit = Fruit.query.get_or_404(fruit_id)
    return jsonify({"status": "success", "data": serialize_fruit(fruit)}), 200
