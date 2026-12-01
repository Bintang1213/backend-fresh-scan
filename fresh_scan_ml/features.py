"""Pra-pemrosesan dan ekstraksi fitur citra buah.

Dipakai SAMA PERSIS saat pelatihan (train.py) dan saat inferensi di server,
supaya fitur yang dihitung dari foto pengguna sama dengan fitur saat model dilatih.
"""
import io

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops

UKURAN = 256                      # semua citra diseragamkan menjadi 256 x 256 piksel
MIN_LUAS_OBJEK = 0.02             # objek < 2% citra dianggap tidak ditemukan
KERNEL = np.ones((5, 5), np.uint8)
LAB_BINS = 16                     # histogram warna Lab 16 x 16 x 16 untuk peta bercak

NAMA_FITUR = [
    # 24 fitur dasar (sama seperti Tugas Diskusi 2)
    'Mean Intensity', 'Std Intensity', 'Min Intensity', 'Max Intensity',
    'Mean Red', 'Mean Green', 'Mean Blue', 'Std Red', 'Std Green', 'Std Blue',
    'Mean Hue', 'Mean Saturation', 'Mean Value', 'Edge Density',
    'GLCM Contrast', 'GLCM Homogeneity', 'GLCM Energy', 'GLCM Correlation',
    'Area', 'Perimeter', 'Aspect Ratio', 'Extent', 'Solidity', 'Circularity',
    # fitur warna di dalam area buah saja (latar belakang dibuang)
    'Obj Mean L', 'Obj Mean A', 'Obj Mean B', 'Obj Std L', 'Obj Std A', 'Obj Std B',
    'Obj Mean Saturation', 'Obj Mean Value', 'Obj Dark Ratio',
]


def baca_citra(sumber):
    """Membaca citra dari path atau bytes (upload) menjadi array BGR.

    - Orientasi EXIF dari kamera ponsel diterapkan.
    - Citra transparan (PNG/WebP) ditempel di atas latar putih.
    """
    if isinstance(sumber, (bytes, bytearray)):
        im = Image.open(io.BytesIO(sumber))
    else:
        im = Image.open(sumber)
    im = ImageOps.exif_transpose(im)
    if im.mode in ('RGBA', 'LA', 'P'):
        im = im.convert('RGBA')
        latar = Image.new('RGBA', im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(latar, im)
    rgb = np.asarray(im.convert('RGB'))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def praproses(bgr):
    """Resize ke 256 x 256 dan konversi ke RGB, grayscale, HSV, Lab."""
    img = cv2.resize(bgr, (UKURAN, UKURAN), interpolation=cv2.INTER_AREA)
    return {
        'bgr': img,
        'rgb': cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
        'gray': cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
        'hsv': cv2.cvtColor(img, cv2.COLOR_BGR2HSV),
        'lab': cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB),
    }


def segmentasi(c):
    """Memisahkan buah dari latar belakang.

    Buah lebih jenuh (saturation tinggi) atau lebih gelap dari latar, sehingga
    max(S, 255 - gray) di-threshold dengan Otsu, dirapikan dengan morfologi, lalu
    diambil kontur terbesar. Mengembalikan (mask, kontur, objek_ditemukan).
    """
    blur = cv2.GaussianBlur(c['bgr'], (5, 5), 0)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
    _, m = cv2.threshold(np.maximum(hsv[..., 1], 255 - gray), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, KERNEL, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, KERNEL)
    kontur, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(m)
    k = max(kontur, key=cv2.contourArea) if kontur else None
    if k is not None:
        cv2.drawContours(mask, [k], -1, 255, -1)
    ditemukan = k is not None and cv2.contourArea(k) >= MIN_LUAS_OBJEK * UKURAN * UKURAN
    if not ditemukan:                       # tidak ada objek jelas: pakai seluruh citra
        mask[:] = 255
        k = None
    inti = cv2.erode(mask, KERNEL) > 0      # buang tepi buah (bayangan / pantulan latar)
    if inti.sum() < 300:
        inti = mask > 0
    return inti, k, ditemukan


def _fitur_dasar(c, kontur):
    gray, rgb, hsv = c['gray'], c['rgb'], c['hsv']
    f = [gray.mean(), gray.std(), float(gray.min()), float(gray.max())]
    f += [rgb[..., i].mean() for i in range(3)] + [rgb[..., i].std() for i in range(3)]
    f += [hsv[..., i].mean() for i in range(3)]
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 100, 200)
    f.append(np.count_nonzero(edges) / edges.size)
    glcm = graycomatrix((gray // 32).astype(np.uint8), distances=[1], angles=[0], levels=8, symmetric=True, normed=True)
    f += [graycoprops(glcm, p)[0, 0] for p in ('contrast', 'homogeneity', 'energy', 'correlation')]
    if kontur is None or cv2.contourArea(kontur) == 0:
        f += [0.0] * 6
    else:
        luas = cv2.contourArea(kontur)
        keliling = cv2.arcLength(kontur, True)
        x, y, w, h = cv2.boundingRect(kontur)
        hull = cv2.contourArea(cv2.convexHull(kontur))
        f += [luas, keliling, w / h if h else 0.0, luas / (w * h) if w * h else 0.0,
              luas / hull if hull else 0.0, 4 * np.pi * luas / keliling ** 2 if keliling else 0.0]
    return f


def _fitur_objek(c, mask):
    lab = c['lab'][mask].astype(np.float32)
    hsv = c['hsv'][mask].astype(np.float32)
    return list(lab.mean(0)) + list(lab.std(0)) + [hsv[:, 1].mean(), hsv[:, 2].mean(), float((hsv[:, 2] < 60).mean())]


def histogram_lab(c, mask):
    """Histogram warna Lab (16^3 bin, dinormalisasi) piksel buah, untuk peta bercak."""
    q = c['lab'][mask] // (256 // LAB_BINS)
    idx = q[:, 0].astype(np.int64) * LAB_BINS * LAB_BINS + q[:, 1].astype(np.int64) * LAB_BINS + q[:, 2]
    return (np.bincount(idx, minlength=LAB_BINS ** 3) / max(len(idx), 1)).astype(np.float32)


# nama warna per piksel (H OpenCV 0-180)
def warna_dominan(c, mask):
    hsv = c['hsv'][mask].astype(np.int32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    nama = np.full(len(h), 'merah', dtype=object)
    nama[(h >= 8) & (h < 22)] = 'oranye'
    nama[(h >= 22) & (h < 35)] = 'kuning'
    nama[(h >= 35) & (h < 90)] = 'hijau'
    nama[(h >= 90) & (h < 160)] = 'biru/ungu'
    nama[(h >= 5) & (h < 30) & (v < 150)] = 'cokelat'
    nama[(s < 45) & (v >= 60)] = 'abu-abu/putih'
    nama[v < 60] = 'hitam'
    u, n = np.unique(nama, return_counts=True)
    return str(u[n.argmax()])


def ekstrak(sumber):
    """Dari path/bytes/array BGR -> dict berisi vektor fitur dan info pendukung."""
    bgr = sumber if isinstance(sumber, np.ndarray) else baca_citra(sumber)
    c = praproses(bgr)
    mask, kontur, ditemukan = segmentasi(c)
    vektor = np.array(_fitur_dasar(c, kontur) + _fitur_objek(c, mask), dtype=np.float64)
    return {
        'vektor': vektor,
        'hist_lab': histogram_lab(c, mask),
        'objek_ditemukan': bool(ditemukan),
        'warna_dominan': warna_dominan(c, mask),
        'hsv_mean': [round(float(x), 1) for x in c['hsv'][mask].mean(0)],
        'glcm_contrast': round(float(vektor[NAMA_FITUR.index('GLCM Contrast')]), 4),
        'glcm_homogeneity': round(float(vektor[NAMA_FITUR.index('GLCM Homogeneity')]), 4),
    }
