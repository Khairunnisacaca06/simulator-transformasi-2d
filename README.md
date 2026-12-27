# Simulator Transformasi Geometri 2D

Aplikasi Streamlit untuk melihat bagaimana matriks 2×2 mengubah bangun datar.

## Fitur
- Vektor koordinat: bangun bawaan atau titik sendiri, tabel sebelum dan sesudah
- Matriks 2×2: rotasi, skala, geser, refleksi, proyeksi, matriks bebas
- Determinan: luas dan orientasi
- Eigen: nilai, vektor, dan garis eigen (termasuk kasus kompleks dan defektif)
- Slider animasi dari matriks identitas ke matriks tujuan

## Konsep
- Titik hasil: P' = A P
- det(A) > 0 orientasi tetap, < 0 terbalik, = 0 runtuh
- Luas hasil = |det(A)| × luas asli
- Eigen: A v = λ v, dengan λ² − tr(A) λ + det(A) = 0

## Menjalankan (VS Code, terminal)
Windows (PowerShell):

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    .venv\Scripts\python -m streamlit run app.py

macOS / Linux:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m streamlit run app.py

Tes (opsional): pasang `requirements-dev.txt`, lalu jalankan `python -m pytest` dari venv.

## Unggah ke GitHub
1. Buat repository kosong di github.com (tanpa README).
2. Di folder proyek:

       git init
       git add .
       git commit -m "Simulator transformasi geometri 2D"
       git branch -M main
       git remote add origin https://github.com/USERNAME/simulator-transformasi-2d.git
       git push -u origin main

Ganti USERNAME dengan nama akun GitHub kamu.

## Online (opsional)
Di share.streamlit.io, login dengan GitHub, pilih repository ini dan file `app.py`.
