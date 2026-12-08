import io
import os
import shutil
import tempfile
import time
import unittest

from PIL import Image

from app import create_app
from app.extensions import db
from app.services.ai.forward_chaining import evaluate_forward_chaining
from app.services.ml import EXTENSION_KEY


def prediction(svm_class="segar", rf_class="segar", spot=4.0, slug="apel",
               color="merah", looks_like_fruit=True):
    def model_output(predicted_class, confidence):
        other = "busuk" if predicted_class == "segar" else "segar"
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": {predicted_class: confidence, other: round(1 - confidence, 4)},
            "inference_time_ms": 1.5,
        }

    return {
        "looks_like_fruit_photo": looks_like_fruit,
        "similarity_distance": 3.0,
        "similarity_threshold": 5.0,
        "computer_vision": {
            "detected_fruit": {"name": slug.title(), "slug": slug, "confidence": 0.97,
                               "probabilities": {}},
            "extracted_features": {
                "object_found": True, "dominant_color": color, "hsv_mean": [10, 120, 150],
                "spot_ratio": spot, "glcm_contrast": 12.3, "glcm_homogeneity": 0.4,
                "feature_time_ms": 20.0,
            },
            "svm_prediction": model_output(svm_class, 0.9),
        },
        "artificial_intelligence": {"random_forest_prediction": model_output(rf_class, 0.8)},
        "model_version": "test",
    }


class FakeModel:
    def __init__(self):
        self.next = prediction()

    def predict(self, image_bytes):
        return self.next


def photo_bytes(fmt="JPEG"):
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48), (200, 30, 30)).save(buffer, fmt)
    return buffer.getvalue()


class ScanApiTests(unittest.TestCase):
    def setUp(self):
        self.upload_dir = tempfile.mkdtemp()
        self.model_dir = tempfile.mkdtemp()

        upload_dir, model_dir = self.upload_dir, self.model_dir

        class TestConfig:
            TESTING = True
            SQLALCHEMY_DATABASE_URI = "sqlite:///:memory:"
            SQLALCHEMY_TRACK_MODIFICATIONS = False
            CORS_ORIGINS = ["*"]
            UPLOAD_FOLDER = upload_dir
            MODEL_DIR = model_dir
            MAX_CONTENT_LENGTH = 1024 * 1024

        self.app = create_app(TestConfig)
        self.model = FakeModel()
        self.app.extensions[EXTENSION_KEY] = self.model
        self.client = self.app.test_client()
        self.context = self.app.app_context()
        self.context.push()
        db.create_all()
        result = self.app.test_cli_runner().invoke(args=["seed-data"])
        self.assertEqual(result.exit_code, 0, result.output)

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.context.pop()
        shutil.rmtree(self.upload_dir, ignore_errors=True)
        shutil.rmtree(self.model_dir, ignore_errors=True)

    def classify(self, data=None):
        data = data if data is not None else {"image": (io.BytesIO(photo_bytes()), "a.jpg")}
        return self.client.post("/api/classify", data=data, content_type="multipart/form-data")

    def save(self, token, user_id="user-1"):
        return self.client.post("/api/history", json={"user_id": user_id, "scan_token": token})

    def test_classify_returns_forward_chaining_result_without_saving(self):
        response = self.classify()
        self.assertEqual(response.status_code, 200, response.get_json())
        data = response.get_json()["data"]
        self.assertEqual(data["final_status"], "Segar")
        self.assertEqual([r["code"] for r in data["fired_rules"]], ["R0-A", "R2", "R6"])
        self.assertEqual(data["fruit"]["slug"], "apel")
        self.assertIn("Kulit kencang", data["fruit"]["fresh_traits"])
        self.assertEqual((data["fresh_percentage"], data["rotten_percentage"]), (85, 15))
        self.assertFalse(data["requires_retake"])
        self.assertRegex(data["scan_token"], r"^[0-9a-f]{32}$")
        image = self.client.get(data["image_url"])
        self.assertEqual(image.status_code, 200)
        image.close()
        history = self.client.get("/api/history?user_id=user-1").get_json()["data"]
        self.assertEqual(history, [])

    def test_save_list_and_delete_history(self):
        token = self.classify().get_json()["data"]["scan_token"]
        self.model.next = prediction("busuk", "busuk", spot=40, slug="pisang", color="cokelat")
        rotten_token = self.classify().get_json()["data"]["scan_token"]

        first = self.save(token)
        self.assertEqual(first.status_code, 201)
        again = self.save(token)
        self.assertEqual(again.status_code, 200)
        self.assertEqual(again.get_json()["data"]["id"], first.get_json()["data"]["id"])
        self.assertEqual(self.save(rotten_token).status_code, 201)

        history = self.client.get("/api/history?user_id=user-1").get_json()["data"]
        self.assertEqual(len(history), 2)
        self.assertEqual({h["final_status"] for h in history}, {"Segar", "Busuk"})
        self.assertIn("Kulit kuning", history[0]["fruit"]["fresh_traits"])
        self.assertEqual(self.client.get("/api/history?user_id=other").get_json()["data"], [])

        scan_id = first.get_json()["data"]["id"]
        self.assertEqual(
            self.client.delete(f"/api/history/{scan_id}?user_id=other").status_code, 404
        )
        self.assertEqual(
            self.client.delete(f"/api/history/{scan_id}?user_id=user-1").status_code, 200
        )
        self.assertFalse(os.path.exists(os.path.join(self.upload_dir, f"{token}.jpg")))
        self.assertEqual(len(self.client.get("/api/history?user_id=user-1").get_json()["data"]), 1)

    def test_save_rejects_unknown_or_foreign_tokens(self):
        token = self.classify().get_json()["data"]["scan_token"]
        self.assertEqual(self.save("../../etc/passwd").status_code, 400)
        self.assertEqual(self.save("0" * 32).status_code, 404)
        self.assertEqual(self.save(token, user_id="").status_code, 400)
        self.assertEqual(self.save(token).status_code, 201)
        self.assertEqual(self.save(token, user_id="someone-else").status_code, 404)

    def test_expired_pending_scans_are_removed(self):
        token = self.classify().get_json()["data"]["scan_token"]
        pending = os.path.join(self.upload_dir, "pending", f"{token}.json")
        old = time.time() - 25 * 3600
        os.utime(pending, (old, old))
        self.classify()
        self.assertFalse(os.path.exists(pending))
        self.assertFalse(os.path.exists(os.path.join(self.upload_dir, f"{token}.jpg")))
        self.assertEqual(self.save(token).status_code, 404)

    def test_not_a_fruit_photo_asks_for_retake(self):
        self.model.next = prediction(looks_like_fruit=False)
        data = self.classify().get_json()["data"]
        self.assertEqual(data["final_status"], "Tidak dapat ditentukan")
        self.assertEqual([r["code"] for r in data["fired_rules"]], ["R0-C"])
        self.assertTrue(data["requires_retake"])

    def test_classify_validates_upload(self):
        missing = self.classify(data={})
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(missing.get_json()["status"], "error")
        not_image = self.classify({"image": (io.BytesIO(b"hello"), "a.jpg")})
        self.assertEqual(not_image.status_code, 400)
        too_big = self.classify({"image": (io.BytesIO(b"0" * (2 * 1024 * 1024)), "a.jpg")})
        self.assertEqual(too_big.status_code, 413)
        self.assertEqual(too_big.get_json()["message"], "Ukuran foto terlalu besar.")

    def test_missing_model_returns_503(self):
        del self.app.extensions[EXTENSION_KEY]
        response = self.classify()
        self.assertEqual(response.status_code, 503)
        self.assertFalse(self.client.get("/api/health").get_json()["model_available"])

    def test_errors_are_json(self):
        response = self.client.get("/api/fruits/999")
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json(), {"status": "error", "message": "Data tidak ditemukan."})

    def test_feedback_and_evaluation_summary(self):
        token = self.classify().get_json()["data"]["scan_token"]
        scan_id = self.save(token).get_json()["data"]["id"]

        bad = self.client.post("/api/feedback", json={
            "scan_id": scan_id, "user_id": "user-1", "correct_status": "Segar"})
        self.assertEqual(bad.status_code, 400)
        foreign = self.client.post("/api/feedback", json={
            "scan_id": scan_id, "user_id": "other", "correct_status": "busuk"})
        self.assertEqual(foreign.status_code, 404)
        bad_fruit = self.client.post("/api/feedback", json={
            "scan_id": scan_id, "user_id": "user-1", "correct_status": "busuk",
            "correct_fruit": "mangga"})
        self.assertEqual(bad_fruit.status_code, 400)

        response = self.client.post("/api/feedback", json={
            "scan_id": scan_id, "user_id": "user-1", "correct_status": "busuk",
            "notes": " ada jamur di bawah "})
        self.assertEqual(response.status_code, 201, response.get_json())
        feedback = response.get_json()["data"]
        self.assertEqual(feedback["svm_predicted"], "segar")
        self.assertEqual(feedback["final_predicted"], "Segar")
        self.assertEqual(feedback["notes"], "ada jamur di bawah")
        self.assertEqual(feedback["fruit_predicted"], "apel")
        self.assertIsNone(feedback["correct_fruit"])

        fixed_fruit = self.client.post("/api/feedback", json={
            "scan_id": scan_id, "user_id": "user-1", "correct_status": "segar",
            "correct_fruit": "jeruk"})
        self.assertEqual(fixed_fruit.status_code, 201, fixed_fruit.get_json())
        self.assertEqual(fixed_fruit.get_json()["data"]["correct_fruit"], "jeruk")

        summary = self.client.get("/api/evaluation/summary").get_json()["data"]
        self.assertEqual(summary["feedback"]["total"], 2)
        self.assertEqual(summary["feedback"]["svm_accuracy"], 0.5)
        self.assertEqual(summary["feedback"]["final_accuracy"], 0.5)
        self.assertEqual(summary["feedback"]["fruit_reports"], 1)
        self.assertEqual(summary["feedback"]["fruit_accuracy"], 0.0)
        self.assertEqual(summary["saved_scans"], {"total": 1, "by_status": {"Segar": 1}})
        self.assertIsNone(summary["offline_evaluation"])

    def test_photo_check_rule_runs_before_model_agreement(self):
        result = evaluate_forward_chaining(
            {"predicted_class": "segar", "confidence": 0.9},
            {"predicted_class": "busuk", "confidence": 0.9},
            5, "apel", "merah", looks_like_fruit_photo=False,
        )
        self.assertEqual([r["code"] for r in result["fired_rules"]], ["R0-C"])


if __name__ == "__main__":
    unittest.main()
