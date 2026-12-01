import click

from app.extensions import db
from app.models import Fruit, Rule


FRUITS = (
    {
        "name": "Apel",
        "slug": "apel",
        "fresh_traits": "Kulit kencang dan mulus, warna cerah merata, serta daging buah padat.",
        "storage_tips": "Simpan di lemari pendingin agar tetap segar lebih lama; pisahkan dari buah yang mudah menyerap aroma.",
    },
    {
        "name": "Jeruk",
        "slug": "jeruk",
        "fresh_traits": "Kulit terasa kencang, berwarna cerah, tidak berjamur, dan terasa berat sesuai ukurannya.",
        "storage_tips": "Simpan di tempat sejuk dan kering; masukkan ke lemari pendingin untuk penyimpanan lebih lama.",
    },
    {
        "name": "Pisang",
        "slug": "pisang",
        "fresh_traits": "Kulit kuning cerah merata, tangkai masih hijau kekuningan, dan daging buah padat.",
        "storage_tips": "Simpan di suhu ruang yang sejuk dan gantung agar tidak memar; pisahkan dari buah lain.",
    },
)

RULES = (
    {
        "code": "R0-C",
        "priority": 0,
        "conditions": {
            "all": [
                {
                    "fact": "looks_like_fruit_photo",
                    "operator": "equals",
                    "value": False,
                }
            ]
        },
        "conclusion": {
            "final_status": "Tidak dapat ditentukan",
            "requires_retake": True,
            "recommendation": "Buah tidak terdeteksi dengan jelas. Foto ulang satu buah apel, jeruk, atau pisang dengan latar polos dan cahaya terang.",
            "stop": True,
        },
    },
    {
        "code": "R0-A",
        "priority": 1,
        "conditions": {
            "all": [
                {
                    "fact": "svm_class",
                    "operator": "equals_fact",
                    "value": "rf_class",
                }
            ]
        },
        "conclusion": {
            "model_agreement": True,
            "combined_confidence": {
                "operation": "average_plus",
                "sources": ["svm_confidence", "rf_confidence"],
                "offset": 0.1,
                "maximum": 1.0,
            },
            "continue_rules": True,
        },
    },
    {
        "code": "R0-B",
        "priority": 1,
        "conditions": {
            "all": [
                {
                    "fact": "svm_class",
                    "operator": "not_equals_fact",
                    "value": "rf_class",
                }
            ]
        },
        "conclusion": {
            "model_agreement": False,
            "final_status": "Tidak pasti",
            "requires_retake": True,
            "recommendation": "Hasil SVM dan Random Forest berbeda. Silakan ambil foto ulang di tempat terang.",
            "stop": True,
        },
    },
    {
        "code": "R1",
        "priority": 2,
        "conditions": {
            "all": [
                {
                    "fact": "combined_confidence",
                    "operator": "less_than",
                    "value": 0.6,
                }
            ]
        },
        "conclusion": {
            "final_status": "Tidak dapat ditentukan",
            "requires_retake": True,
            "recommendation": "Keyakinan model rendah. Silakan ambil foto ulang di tempat terang.",
            "stop": True,
        },
    },
    {
        "code": "R2",
        "priority": 3,
        "conditions": {
            "all": [
                {"fact": "selected_class", "operator": "equals", "value": "segar"},
                {"fact": "dark_spot_ratio", "operator": "less_than", "value": 10},
            ]
        },
        "conclusion": {"final_status": "Segar"},
    },
    {
        "code": "R3",
        "priority": 3,
        "conditions": {
            "all": [
                {"fact": "selected_class", "operator": "equals", "value": "segar"},
                {
                    "fact": "dark_spot_ratio",
                    "operator": "greater_than_or_equal",
                    "value": 10,
                },
            ]
        },
        "conclusion": {
            "final_status": "Kurang segar",
            "recommendation": "Konsumsi segera jika tidak ada tanda kerusakan; jika ragu, jangan dikonsumsi.",
        },
    },
    {
        "code": "R4",
        "priority": 3,
        "conditions": {
            "all": [
                {
                    "fact": "selected_class",
                    "operator": "equals",
                    "value": "kurang_segar",
                }
            ]
        },
        "conclusion": {
            "final_status": "Kurang segar",
            "recommendation": "Konsumsi segera jika tidak ada tanda kerusakan; jika ragu, jangan dikonsumsi.",
        },
    },
    {
        "code": "R5",
        "priority": 3,
        "conditions": {
            "all": [
                {"fact": "selected_class", "operator": "equals", "value": "busuk"}
            ]
        },
        "conclusion": {"final_status": "Busuk"},
    },
    {
        "code": "R6",
        "priority": 4,
        "conditions": {
            "all": [
                {"fact": "final_status", "operator": "equals", "value": "Segar"}
            ]
        },
        "conclusion": {
            "recommendation": "Layak dikonsumsi; simpan di tempat sejuk dan kering"
        },
    },
    {
        "code": "R7",
        "priority": 4,
        "conditions": {
            "all": [
                {
                    "fact": "final_status",
                    "operator": "equals",
                    "value": "Kurang segar",
                },
                {"fact": "fruit_slug", "operator": "equals", "value": "pisang"},
                {
                    "fact": "dominant_color",
                    "operator": "equals",
                    "value": "cokelat",
                },
            ]
        },
        "conclusion": {
            "recommendation": "Segera diolah (misalnya menjadi smoothie atau kue)"
        },
    },
    {
        "code": "R8",
        "priority": 4,
        "conditions": {
            "all": [
                {"fact": "final_status", "operator": "equals", "value": "Busuk"}
            ]
        },
        "conclusion": {"recommendation": "Tidak layak dikonsumsi; buang"},
    },
)


def register_commands(app):
    @app.cli.command("seed-data")
    def seed_data():
        """Insert or update the initial fruits and forward-chaining rules."""
        try:
            for values in FRUITS:
                fruit = db.session.query(Fruit).filter_by(slug=values["slug"]).one_or_none()
                if fruit is None:
                    fruit = Fruit(**values)
                    db.session.add(fruit)
                else:
                    for field, value in values.items():
                        setattr(fruit, field, value)

            for values in RULES:
                rule = db.session.query(Rule).filter_by(code=values["code"]).one_or_none()
                if rule is None:
                    rule = Rule(**values)
                    db.session.add(rule)
                else:
                    for field, value in values.items():
                        setattr(rule, field, value)
                    rule.is_active = True

            db.session.commit()
        except Exception:
            db.session.rollback()
            raise

        click.echo(f"Seeded {len(FRUITS)} fruits and {len(RULES)} rules.")
