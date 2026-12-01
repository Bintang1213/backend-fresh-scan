# Fresh Scan Backend

REST API Flask untuk aplikasi Fresh Scan. Menerima foto buah, menjalankan model (SVM + Random Forest), lalu menyimpulkan status dan rekomendasi dengan forward chaining. Aturan disimpan di tabel `rules`.

## Menjalankan

Butuh Python 3.11 dan PostgreSQL.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # lalu isi DATABASE_URL
flask --app run db upgrade
flask --app run seed-data
python run.py                     # http://0.0.0.0:5000
```

**File model** (`svm_fruit.joblib`, `svm_freshness.joblib`, `rf_freshness.joblib`, `similarity_check.joblib`, `spot_map.npz`, `model_info.json`, `evaluation_metrics.json`) tidak ikut di-commit. Salin ke folder `ml_artifacts/`, atau arahkan `MODEL_DIR` di `.env` ke folder lain. Model dimuat sekali saat request `/api/classify` pertama. Kalau file belum ada, endpoint itu membalas 503 dan `/api/health` menampilkan `"model_available": false`.

Kode inferensi ada di `fresh_scan_ml/`. Kode ini harus sama dengan yang dipakai saat melatih model.

**Dari HP:** HP dan laptop harus di Wi-Fi yang sama. Pakai `http://<IP laptop>:5000/api`. Kalau tidak bisa terhubung, izinkan port 5000 di Windows Firewall.

## Alur scan

1. `POST /api/classify` mengirim foto. Server langsung membalas hasil, tetapi **belum menyimpannya ke riwayat**. Foto dan hasil disimpan sementara di `uploads/pending`.
2. Saat pengguna menekan **Simpan**, `POST /api/history` mengirim `scan_token` dari langkah 1. Baru di sini hasil masuk ke tabel `scan_history`.
3. Hasil yang tidak disimpan dihapus otomatis setelah `PENDING_SCAN_TTL_HOURS` (default 24 jam).
4. Feedback (`POST /api/feedback`) butuh `scan_id`, jadi hanya bisa untuk scan yang sudah disimpan.

Semua respons berbentuk `{"status": "success", "data": ...}` atau `{"status": "error", "message": "..."}`.

## Endpoint

| Method | Path | Keterangan |
|---|---|---|
| GET | `/api/health` | Status server dan apakah file model ada |
| GET | `/api/fruits`, `/api/fruits/<id>` | Data buah: `fresh_traits`, `storage_tips` |
| POST | `/api/classify` | multipart, field `image` (JPG/PNG, maks. `MAX_UPLOAD_MB`) |
| GET | `/api/history?user_id=&limit=50` | Riwayat tersimpan, terbaru di atas |
| POST | `/api/history` | `{"user_id", "scan_token"}`: 201 baru, 200 kalau token yang sama sudah tersimpan |
| GET / DELETE | `/api/history/<id>?user_id=` | Detail / hapus (foto ikut dihapus) |
| GET | `/api/uploads/<file>` | Foto hasil scan (`image_url` di respons) |
| POST | `/api/feedback` | `{"scan_id", "user_id", "correct_status": "segar"\|"kurang_segar"\|"busuk", "notes"?}` |
| GET | `/api/evaluation/summary` | Akurasi dari feedback, jumlah scan per status, dan metrik evaluasi offline model |

`user_id` adalah Firebase uid dari aplikasi. Server belum memverifikasi token Firebase, jadi `user_id` dipercaya apa adanya.

### Contoh respons `/api/classify`

```json
{
  "status": "success",
  "data": {
    "scan_token": "4d27e6c9e36b4df687dda53ac94b18fd",
    "image_url": "http://192.168.1.10:5000/api/uploads/4d27e6c9e36b4df687dda53ac94b18fd.jpg",
    "fruit": {"id": 1, "name": "Apel", "slug": "apel", "confidence": 0.98,
              "fresh_traits": "...", "storage_tips": "..."},
    "final_status": "Segar",
    "recommendation": "Layak dikonsumsi; simpan di tempat sejuk dan kering",
    "requires_retake": false,
    "model_agreement": true,
    "combined_confidence": 1.0,
    "fired_rules": [{"code": "R0-A", "description": "..."}, {"code": "R2", "description": "..."}, {"code": "R6", "description": "..."}],
    "fresh_percentage": 99,
    "rotten_percentage": 1,
    "svm": {"predicted_class": "segar", "confidence": 0.99, "probabilities": {"busuk": 0.01, "segar": 0.99}, "inference_time_ms": 1.2},
    "random_forest": {"predicted_class": "segar", "confidence": 0.98, "probabilities": {"busuk": 0.02, "segar": 0.98}, "inference_time_ms": 9.8},
    "features": {"dominant_color": "merah", "dark_spot_ratio": 0.93, "looks_like_fruit_photo": true, "object_found": true,
                 "hsv_mean": [0, 0, 0], "glcm_contrast": 0, "glcm_homogeneity": 0, "feature_time_ms": 60.1},
    "model_version": "1.0.0"
  }
}
```

- `fresh_percentage` adalah rata-rata peluang "segar" dari SVM dan Random Forest.
- Kalau `requires_retake` bernilai `true` (`Tidak pasti` / `Tidak dapat ditentukan`), tampilkan ajakan foto ulang. Jangan tampilkan persentase atau jenis buah, karena nilainya tidak bermakna.

## Aturan

`flask seed-data` mengisi aturan R0-C, R0-A, R0-B, R1 sampai R8. Aturan **R0-C** (prioritas 0) baru ditambahkan: kalau foto tidak mirip foto buah di data latih (`looks_like_fruit_photo = false`, misalnya foto kosong, gelap, atau bukan buah), hasilnya `Tidak dapat ditentukan` dan pengguna diminta foto ulang.

## Tes

```bash
python -m unittest discover -s tests
```

Tes memakai SQLite in-memory dan model palsu, jadi tidak butuh PostgreSQL atau file model.
