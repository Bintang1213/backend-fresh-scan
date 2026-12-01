import os
import threading

from flask import current_app

from app.errors import ApiError


_lock = threading.Lock()
EXTENSION_KEY = "fresh_scan_model"


def get_model():
    """Load the trained model once per app and reuse it for every request."""
    model = current_app.extensions.get(EXTENSION_KEY)
    if model is not None:
        return model

    with _lock:
        model = current_app.extensions.get(EXTENSION_KEY)
        if model is None:
            model_dir = current_app.config["MODEL_DIR"]
            if not os.path.isfile(os.path.join(model_dir, "model_info.json")):
                current_app.logger.error("Model artifacts not found in %s", model_dir)
                raise ApiError("Model belum tersedia di server.", 503)
            from fresh_scan_ml.predictor import FreshScanModel

            model = FreshScanModel(model_dir)
            current_app.extensions[EXTENSION_KEY] = model
    return model


def model_available():
    return EXTENSION_KEY in current_app.extensions or os.path.isfile(
        os.path.join(current_app.config["MODEL_DIR"], "model_info.json")
    )
