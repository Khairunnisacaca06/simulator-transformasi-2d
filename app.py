import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import transformasi as tf

st.set_page_config(page_title="Simulator Transformasi Geometri 2D", layout="wide")
st.title("Simulator Transformasi Geometri 2D")
st.caption("Vektor koordinat · Matriks 2×2 · Determinan orientasi · Visualisasi eigen")

# ---------- Sidebar: input ----------
with st.sidebar:
    st.header("1. Bangun datar")
    bentuk = st.selectbox("Pilih bangun", list(tf.BANGUN) + ["Custom"])
    if bentuk == "Custom":
        teks = st.text_area("Titik (x, y per baris)", "0, 0\n3, 0\n3, 1\n0, 2")
        try:
            P = tf.baca_titik(teks)
        except ValueError as e:
            st.error(str(e))
            st.stop()
    else:
        P = np.array(tf.BANGUN[bentuk], dtype=float).T

    st.header("2. Transformasi")
    jenis = st.selectbox(
        "Jenis",
        ["Rotasi", "Skala", "Geser (Shear)", "Refleksi", "Proyeksi", "Matriks bebas"],
    )
    if jenis == "Rotasi":
        A = tf.rotasi(st.slider("Sudut (derajat)", -180, 180, 45))
    elif jenis == "Skala":
        A = tf.skala(st.slider("Skala x", -3.0, 3.0, 2.0, 0.1),
                     st.slider("Skala y", -3.0, 3.0, 1.0, 0.1))
    elif jenis == "Geser (Shear)":
        A = tf.geser(st.slider("Geser x", -3.0, 3.0, 1.0, 0.1),
                     st.slider("Geser y", -3.0, 3.0, 0.0, 0.1))
    elif jenis == "Refleksi":
        A = tf.refleksi(st.selectbox(
            "Terhadap", ["Sumbu X", "Sumbu Y", "Garis y = x", "Garis y = -x"]))
    elif jenis == "Proyeksi":
        A = tf.proyeksi(st.slider("Sudut garis (derajat)", 0, 180, 30))
    else:
        k1, k2 = st.columns(2)
        a = k1.number_input("a", value=2.0, step=0.5)
        b = k2.number_input("b", value=1.0, step=0.5)
        c = k1.number_input("c", value=1.0, step=0.5)
        d = k2.number_input("d", value=2.0, step=0.5)
        A = np.array([[a, b], [c, d]])

    st.header("3. Vektor uji")
    k1, k2 = st.columns(2)
    v = np.array([k1.number_input("vx", value=1.0, step=0.5),
                  k2.number_input("vy", value=1.0, step=0.5)])

    st.header("4. Tampilan")
    t = st.slider("Progres animasi (t)", 0.0, 1.0, 1.0, 0.05)
    tampil_basis = st.checkbox("Vektor basis î dan ĵ", True)
    tampil_eigen = st.checkbox("Garis eigen", True)

M = tf.interpolasi(A, t)
Q = M @ P  # transformasi semua titik sekaligus
jenis_eigen, nilai, vektor = tf.analisis_eigen(A)
det_M = tf.determinan(M)


def panah(ax, vec, warna, label):
    ax.annotate("", xy=vec, xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=warna, lw=2.2))
    ax.plot([], [], color=warna, label=label)  # untuk legenda


def gambar():
    fig, ax = plt.subplots(figsize=(7, 7))
    semua = np.hstack([P, Q, v.reshape(2, 1), (M @ v).reshape(2, 1), np.eye(2), M])
    batas = max(3.0, float(np.abs(semua).max()) * 1.2)

    for pts, warna, gaya, label in [(P, "gray", "--", "Asli"),
                                    (Q, "tab:blue", "-", "Hasil")]:
        tutup = np.hstack([pts, pts[:, :1]])
        ax.plot(tutup[0], tutup[1], gaya, color=warna, label=label)
        ax.fill(pts[0], pts[1], color=warna, alpha=0.15)
        ax.scatter(pts[0], pts[1], color=warna, s=20)

    if tampil_basis:
        panah(ax, M[:, 0], "tab:red", "M î")
        panah(ax, M[:, 1], "tab:green", "M ĵ")
    panah(ax, v, "black", "v")
    panah(ax, M @ v, "tab:orange", "M v")

    # Garis eigen milik A: arahnya tidak berubah oleh transformasi
    if tampil_eigen and jenis_eigen in ("dua", "satu"):
        for i, (lam, u) in enumerate(zip(nilai, vektor)):
            ax.axline((0, 0), tuple(u), ls=":", lw=2,
                      color=["tab:purple", "tab:brown"][i],
                      label=f"Eigen λ = {lam:.3g}")

    ax.set_xlim(-batas, batas)
    ax.set_ylim(-batas, batas)
    ax.set_aspect("equal")
    ax.axhline(0, color="black", lw=0.6)
    ax.axvline(0, color="black", lw=0.6)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    return fig


def latex_matriks(X):
    X = np.round(X, 10) + 0.0  # hilangkan sisa pembulatan seperti 1e-16
    return (r"\begin{bmatrix}"
            f"{X[0, 0]:.3g} & {X[0, 1]:.3g}" r"\\"
            f"{X[1, 0]:.3g} & {X[1, 1]:.3g}"
            r"\end{bmatrix}")


# ---------- Tampilan utama ----------
kiri, kanan = st.columns([3, 2])

with kiri:
    fig = gambar()
    st.pyplot(fig)
    plt.close(fig)

with kanan:
    st.subheader("Matriks transformasi")
    st.latex("A = " + latex_matriks(A))
    if t < 1:
        st.latex(f"M({t:.2f}) = (1-t)I + tA = " + latex_matriks(M))
    Mv = np.round(M @ v, 10) + 0.0
    st.latex(r"Mv = \begin{bmatrix}" f"{Mv[0]:.3g}" r"\\" f"{Mv[1]:.3g}"
             r"\end{bmatrix}")

    st.subheader("Determinan dan orientasi")
    luas_awal = tf.luas_bertanda(P)
    luas_akhir = tf.luas_bertanda(Q)
    k1, k2, k3 = st.columns(3)
    k1.metric("det(M)", f"{det_M:.3f}")
    k2.metric("Luas asli", f"{abs(luas_awal):.3f}")
    k3.metric("Luas hasil", f"{abs(luas_akhir):.3f}")
    st.info(tf.orientasi(det_M))
    st.caption("Luas hasil = |det(M)| × luas asli")

    st.subheader("Nilai dan vektor eigen dari A")
    if jenis_eigen == "kompleks":
        z = nilai[0]
        st.write(f"λ = {z.real:.3f} ± {z.imag:.3f}i (kompleks)")
        st.write("Tidak ada vektor real yang arahnya tetap atau sekadar berbalik.")
    elif jenis_eigen == "semua":
        st.write(f"λ = {nilai[0]:.3f} (kembar). Semua vektor tak nol adalah vektor eigen.")
    else:
        for lam, u in zip(nilai, vektor):
            st.write(f"λ = {lam:.3f}, vektor eigen = ({u[0]:.3f}, {u[1]:.3f})")
        if jenis_eigen == "satu":
            st.write("Nilai eigen kembar dengan hanya satu arah eigen (defektif).")

st.subheader("Tabel koordinat")
st.dataframe(pd.DataFrame(
    {"x": P[0], "y": P[1], "x'": Q[0], "y'": Q[1]},
    index=[f"P{i + 1}" for i in range(P.shape[1])],
).round(3))
