"""Memuat model terlatih dan memprediksi satu foto buah.

Contoh (di Flask, model dimuat sekali saat server start):

    from fresh_scan_ml.predictor import FreshScanModel
    model = FreshScanModel('ml_artifacts')
    hasil = model.predict(request.files['image'].read())
"""
import json
import os
import time

os.environ.setdefault('LOKY_MAX_CPU_COUNT', str(os.cpu_count() or 1))

import joblib
import numpy as np

from .bercak import BUAH, fitur_bercak, persen_bercak
from .features import ekstrak

NAMA_BUAH = {'apel': 'Apel', 'jeruk': 'Jeruk', 'pisang': 'Pisang'}


def _ms(t0):
    return round((time.perf_counter() - t0) * 1000, 1)


def _prediksi(model, x):
    t0 = time.perf_counter()
    p = model.predict_proba(x)[0]
    ms = _ms(t0)
    kelas = [str(k) for k in model.classes_]
    i = int(p.argmax())
    return {
        'predicted_class': kelas[i],
        'confidence': round(float(p[i]), 4),
        'probabilities': {k: round(float(v), 4) for k, v in zip(kelas, p)},
        'inference_time_ms': ms,
    }


class FreshScanModel:
    def __init__(self, folder='ml_artifacts'):
        self.svm_fruit = joblib.load(os.path.join(folder, 'svm_fruit.joblib'))
        self.svm_fresh = joblib.load(os.path.join(folder, 'svm_freshness.joblib'))
        self.rf_fresh = joblib.load(os.path.join(folder, 'rf_freshness.joblib'))
        self.rf_fresh.set_params(n_jobs=1)     # 1 foto per request: paralel justru lebih lambat
        self.mirip = joblib.load(os.path.join(folder, 'similarity_check.joblib'))
        peta = np.load(os.path.join(folder, 'spot_map.npz'))
        self.peta = {b: peta[b] for b in BUAH}
        with open(os.path.join(folder, 'model_info.json'), encoding='utf-8') as f:
            self.info = json.load(f)

    def predict(self, image):
        """image: bytes hasil upload, path file, atau array BGR. Mengembalikan dict siap dijadikan JSON."""
        t0 = time.perf_counter()
        e = ekstrak(image)
        x = np.hstack([e['vektor'], fitur_bercak(e['hist_lab'], self.peta)])[None, :]
        waktu_fitur = _ms(t0)

        buah = _prediksi(self.svm_fruit, x)
        jenis = buah['predicted_class']
        svm = _prediksi(self.svm_fresh, x)
        rf = _prediksi(self.rf_fresh, x)
        bercak = round(float(persen_bercak(e['hist_lab'], self.peta, jenis)), 2)
        jarak = float(self.mirip['nn'].kneighbors(self.mirip['scaler'].transform(x))[0].mean())

        return {
            # False -> foto tidak mirip foto buah di dataset (bukan buah, terlalu gelap, dll.):
            # sebaiknya forward chaining langsung menyimpulkan "Tidak pasti" dan meminta foto ulang.
            'looks_like_fruit_photo': jarak <= self.mirip['threshold'],
            'similarity_distance': round(jarak, 3),
            'similarity_threshold': round(float(self.mirip['threshold']), 3),
            'computer_vision': {
                'detected_fruit': {
                    'name': NAMA_BUAH[jenis], 'slug': jenis,
                    'confidence': buah['confidence'], 'probabilities': buah['probabilities'],
                },
                'extracted_features': {
                    'object_found': e['objek_ditemukan'],   # False -> buah tidak tersegmentasi jelas
                    'dominant_color': e['warna_dominan'],
                    'hsv_mean': e['hsv_mean'],
                    'spot_ratio': bercak,                     # % area warna bercak (0-100)
                    'glcm_contrast': e['glcm_contrast'],
                    'glcm_homogeneity': e['glcm_homogeneity'],
                    'feature_time_ms': waktu_fitur,
                },
                'svm_prediction': svm,
            },
            'artificial_intelligence': {
                'random_forest_prediction': rf,
            },
            'model_version': self.info['model_version'],
        }
