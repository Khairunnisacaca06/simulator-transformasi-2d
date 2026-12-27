"""Logika matematika (tanpa Streamlit) agar mudah dites dan dijelaskan."""
import numpy as np

TOL = 1e-9

# Titik disimpan sebagai matriks 2xN: baris 1 = x, baris 2 = y
BANGUN = {
    "Huruf F": [(0, 0), (0, 3), (2, 3), (2, 2.4), (0.6, 2.4), (0.6, 1.8),
                (1.6, 1.8), (1.6, 1.2), (0.6, 1.2), (0.6, 0)],
    "Persegi": [(0, 0), (2, 0), (2, 2), (0, 2)],
    "Segitiga": [(0, 0), (3, 0), (1, 2)],
    "Rumah": [(0, 0), (2, 0), (2, 1.5), (1, 2.5), (0, 1.5)],
}


def rotasi(derajat):
    t = np.radians(derajat)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def skala(sx, sy):
    return np.array([[sx, 0.0], [0.0, sy]])


def geser(kx, ky):
    return np.array([[1.0, kx], [ky, 1.0]])


def refleksi(sumbu):
    pilihan = {
        "Sumbu X": [[1, 0], [0, -1]],
        "Sumbu Y": [[-1, 0], [0, 1]],
        "Garis y = x": [[0, 1], [1, 0]],
        "Garis y = -x": [[0, -1], [-1, 0]],
    }
    return np.array(pilihan[sumbu], dtype=float)


def proyeksi(derajat):
    """Proyeksi ke garis yang melalui titik asal dengan sudut tertentu."""
    t = np.radians(derajat)
    u = np.array([np.cos(t), np.sin(t)])
    return np.outer(u, u)


def interpolasi(A, t):
    """M(t) = (1 - t) I + t A, untuk animasi dari identitas menuju A."""
    return (1 - t) * np.eye(2) + t * A


def determinan(A):
    return float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])


def orientasi(det):
    if abs(det) < TOL:
        return "Runtuh (singular): bidang menjadi garis atau titik"
    if det > 0:
        return "Orientasi dipertahankan"
    return "Orientasi terbalik (tercermin)"


def luas_bertanda(P):
    """Rumus shoelace. Positif = titik berurutan berlawanan jarum jam."""
    x, y = P
    return float(0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _vektor_eigen(A, lam):
    """Vektor satuan v yang memenuhi (A - lam I) v = 0."""
    a, b, c, d = A.ravel()
    v = np.array([b, lam - a])
    w = np.array([lam - d, c])
    if np.linalg.norm(w) > np.linalg.norm(v):
        v = w
    return v / np.linalg.norm(v)


def analisis_eigen(A):
    """Mengembalikan (jenis, nilai_eigen, vektor_eigen).

    jenis: 'dua', 'semua', 'satu', atau 'kompleks'.
    Akar persamaan karakteristik: l^2 - tr(A) l + det(A) = 0
    """
    tr = float(np.trace(A))
    det = determinan(A)
    disk = tr**2 - 4 * det
    batas = TOL * max(1.0, tr**2, abs(4 * det))

    if disk < -batas:
        im = np.sqrt(-disk) / 2
        return "kompleks", [complex(tr / 2, im), complex(tr / 2, -im)], []

    if disk <= batas:
        lam = tr / 2
        if np.allclose(A, lam * np.eye(2), atol=1e-7):
            # Matriks skalar: setiap vektor adalah vektor eigen
            return "semua", [lam, lam], [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
        return "satu", [lam, lam], [_vektor_eigen(A, lam)]

    akar = np.sqrt(disk)
    nilai = [(tr + akar) / 2, (tr - akar) / 2]
    return "dua", nilai, [_vektor_eigen(A, l) for l in nilai]


def baca_titik(teks):
    """Ubah teks 'x, y' per baris menjadi matriks 2xN."""
    titik = []
    for nomor, baris in enumerate(teks.strip().splitlines(), start=1):
        if not baris.strip():
            continue
        bagian = baris.split(",")
        if len(bagian) != 2:
            raise ValueError(f"Baris {nomor}: tulis dengan format x, y")
        try:
            x, y = float(bagian[0]), float(bagian[1])
        except ValueError:
            raise ValueError(f"Baris {nomor}: x dan y harus angka") from None
        if not np.isfinite([x, y]).all():
            raise ValueError(f"Baris {nomor}: angka tidak valid")
        titik.append((x, y))
    if len(titik) < 3:
        raise ValueError("Masukkan minimal 3 titik")
    return np.array(titik).T
