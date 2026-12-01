"""Persentase area bercak (warna tidak normal) per jenis buah.

Untuk tiap buah dipelajari histogram warna Lab kulit segar dan kulit busuk dari
data latih. Sebuah warna dianggap "bercak" jika peluangnya muncul pada buah busuk
> AMBANG_PELUANG dibanding buah segar. Persentase bercak = proporsi piksel buah
yang warnanya termasuk warna bercak.

Bercak gelap saja tidak cukup untuk apel dan jeruk (busuknya sering cokelat atau
berjamur putih kehijauan), sehingga warna bercak dipelajari per buah.
"""
import numpy as np

from .features import LAB_BINS

BUAH = ('apel', 'jeruk', 'pisang')
AMBANG_PELUANG = 0.80


def _haluskan(h):
    v = h.reshape(LAB_BINS, LAB_BINS, LAB_BINS).astype(np.float64)
    for ax in range(3):
        v = (np.roll(v, 1, ax) + 2 * v + np.roll(v, -1, ax)) / 4
    return v.ravel()


def latih_peta(hist, jenis, busuk):
    """hist: (N, 4096); jenis: array nama buah; busuk: array bool. -> {buah: mask bool 4096}."""
    peta = {}
    for b in BUAH:
        segar = hist[(jenis == b) & ~busuk]
        rusak = hist[(jenis == b) & busuk]
        ps = _haluskan(segar.mean(0)) + 2e-5
        pb = _haluskan(rusak.mean(0)) + 2e-5
        peta[b] = pb / (ps + pb) > AMBANG_PELUANG
    return peta


def persen_bercak(hist, peta, buah):
    """Persentase (0-100) piksel buah yang berwarna bercak menurut peta buah tersebut."""
    return 100.0 * hist[..., peta[buah]].sum(-1)


def fitur_bercak(hist, peta):
    """Persentase bercak menurut ketiga peta buah (dipakai sebagai fitur model kesegaran)."""
    return np.stack([persen_bercak(hist, peta, b) for b in BUAH], axis=-1)
