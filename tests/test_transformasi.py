import numpy as np
import pytest

import transformasi as tf


def test_rotasi_90():
    np.testing.assert_allclose(tf.rotasi(90) @ [1, 0], [0, 1], atol=1e-12)


def test_determinan_refleksi_negatif():
    assert tf.determinan(tf.refleksi("Sumbu X")) == -1


@pytest.mark.parametrize("A, jenis", [
    (np.array([[2, 1], [1, 2]]), "dua"),
    (tf.geser(1, 0), "satu"),
    (tf.rotasi(45), "kompleks"),
    (tf.rotasi(180), "semua"),
    (np.eye(2), "semua"),
])
def test_jenis_eigen(A, jenis):
    assert tf.analisis_eigen(A)[0] == jenis


@pytest.mark.parametrize("A", [
    np.array([[2, 1], [1, 2]]), tf.geser(0, 2), tf.proyeksi(30), tf.skala(2, -3),
])
def test_persamaan_eigen(A):
    _, nilai, vektor = tf.analisis_eigen(A)
    for lam, u in zip(nilai, vektor):
        np.testing.assert_allclose(A @ u, lam * u, atol=1e-9)


def test_luas_mengikuti_determinan():
    P = np.array(tf.BANGUN["Huruf F"], dtype=float).T
    A = np.array([[2, 1], [0, -3]])
    assert tf.luas_bertanda(A @ P) == pytest.approx(tf.determinan(A) * tf.luas_bertanda(P))


def test_input_salah():
    with pytest.raises(ValueError):
        tf.baca_titik("1, 2\n3")
