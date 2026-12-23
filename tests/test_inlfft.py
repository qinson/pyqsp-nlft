# -*- coding: utf-8 -*-
"""
Unit tests for Weiss FFT complementary polynomials, fast forward NLFT,
complex INLFFT (arXiv:2505.12615v2), Symmetric QSP, and GQSP.

Run with ``python -m pytest tests/test_inlfft.py -v`` or standalone:
``python tests/test_inlfft.py``.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from scipy.special import erf

# allow running as a plain script without installing the package
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import qspnlft
from qspnlft import (
    find_phases,
    nlft_forward,
    inverse_nlft,
    nlft_forward_fast,
    inverse_nlft_fast,
    weiss_complementary,
    qsp_response_ying,
    qsp_response_fast,
    qsp_phases_inlfft,
    gqsp_phases_inlfft,
    gqsp_response,
    gqsp_hamiltonian_phases,
    verify_phases,
)
from qspnlft.prony import cheb_eval


def _cheb_fit_odd(fn, degree):
    n_pts = max(16 * degree, 1024)
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    vals = fn(np.cos(theta))
    c = 2.0 * (np.fft.fft(vals).real / n_pts)
    c[0] *= 0.5
    c = c[: degree + 1].copy()
    c[0::2] = 0.0
    return c


def _cos_target_cheb(tau, degree, parity):
    n_pts = max(16 * degree, 512)
    theta = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    ft = np.cos(tau * np.cos(theta)) if parity == "even" else np.sin(tau * np.cos(theta))
    c = 2.0 * (np.fft.fft(ft).real / n_pts)
    c[0] *= 0.5
    c = c[: degree + 1].copy()
    if parity == "even":
        c[1::2] = 0.0
    else:
        c[0::2] = 0.0
    return c


# ----------------------------------------------------------------------
# Fast forward & inverse NLFT
# ----------------------------------------------------------------------
def test_nlft_forward_fast_matches_reference():
    a0, b0 = nlft_forward_fast([])
    assert len(a0) == 0 and len(b0) == 0

    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 5, 16, 64, 256):
        g_real = rng.normal(0, 0.15, n)
        a1, b1 = nlft_forward(g_real)
        a2, b2 = nlft_forward_fast(g_real)
        assert np.max(np.abs(a1 - a2)) < 1e-14
        assert np.max(np.abs(b1 - b2)) < 1e-14

        g_cplx = rng.normal(0, 0.15, n) + 1j * rng.normal(0, 0.15, n)
        a1, b1 = nlft_forward(g_cplx)
        a2, b2 = nlft_forward_fast(g_cplx)
        assert np.max(np.abs(a1 - a2)) < 1e-14
        assert np.max(np.abs(b1 - b2)) < 1e-14


def test_nlft_forward_fast_explicit_n_and_errors():
    g = np.array([0.2 + 0.1j, -0.1 + 0.2j, 0.05 - 0.1j])
    a_short, b_short = nlft_forward_fast(g, n=2)
    a_ref, b_ref = nlft_forward(g, n=2)
    assert np.max(np.abs(a_short - a_ref)) < 1e-15
    assert np.max(np.abs(b_short - b_ref)) < 1e-15

    a_long, b_long = nlft_forward_fast(g, n=6)
    a_ref_l, b_ref_l = nlft_forward(g, n=6)
    assert np.max(np.abs(a_long - a_ref_l)) < 1e-15
    assert np.max(np.abs(b_long - b_ref_l)) < 1e-15

    try:
        nlft_forward_fast(g, n=-1)
        raise AssertionError("expected ValueError for negative n")
    except ValueError:
        pass


def test_inverse_nlft_fast_matches_reference_and_true():
    assert len(inverse_nlft_fast([], [])) == 0

    rng = np.random.default_rng(42)
    for n in (1, 2, 3, 5, 16, 64, 256):
        g_real = rng.normal(0, 0.08, n)
        a_s, b = nlft_forward_fast(g_real)
        g_ls = inverse_nlft(a_s, b)
        g_fast = inverse_nlft_fast(a_s, b)
        assert np.max(np.abs(g_real - g_fast)) < 1e-13
        assert np.max(np.abs(g_ls - g_fast)) < 1e-13

        g_cplx = rng.normal(0, 0.08, n) + 1j * rng.normal(0, 0.08, n)
        a_s, b = nlft_forward_fast(g_cplx)
        g_ls = inverse_nlft(a_s, b)
        g_fast = inverse_nlft_fast(a_s, b)
        assert np.max(np.abs(g_cplx - g_fast)) < 1e-13
        assert np.max(np.abs(g_ls - g_fast)) < 1e-13

    # n = 1024 roundtrip via fast forward + INLFFT
    g_big = rng.normal(0, 0.03, 1024) + 1j * rng.normal(0, 0.03, 1024)
    a_s, b = nlft_forward_fast(g_big)
    g_fast = inverse_nlft_fast(a_s, b)
    assert np.max(np.abs(g_big - g_fast)) < 1e-13

    # Padding / truncation and leading-zero b
    g_lz = np.array([0.0 + 0.0j, 0.0 + 0.0j, 0.2 - 0.1j, -0.15 + 0.05j])
    a_lz, b_lz = nlft_forward_fast(g_lz)
    assert np.max(np.abs(g_lz - inverse_nlft_fast(a_lz, b_lz))) < 1e-14
    assert np.max(np.abs(g_lz[:2] - inverse_nlft_fast(a_lz, b_lz, n=2))) < 1e-14
    rec_pad = inverse_nlft_fast(a_lz, b_lz, n=7)
    assert len(rec_pad) == 7
    assert np.max(np.abs(np.pad(g_lz, (0, 3)) - rec_pad)) < 1e-14


# ----------------------------------------------------------------------
# Weiss FFT complementary polynomial
# ----------------------------------------------------------------------
def test_weiss_complementary_properties_and_edges():
    # n = 0 and n = 1
    a0, info0 = weiss_complementary([], return_info=True)
    assert len(a0) == 0 and info0["n_fft"] == 0
    a1 = weiss_complementary([0.6 + 0.0j])
    assert np.allclose(a1, [0.8 + 0.0j], atol=1e-15)

    # Zero polynomial
    az = weiss_complementary(np.zeros(8, dtype=complex))
    assert np.allclose(az, np.eye(1, 8, 0, dtype=complex).ravel(), atol=1e-15)

    # Complex polynomial: unitarity and outerness (a*(0) > 0, roots outside unit disk)
    b = np.array([0.15 + 0.05j, -0.2 + 0.1j, 0.1 - 0.15j, 0.08 + 0.04j, -0.05 + 0.02j])
    a_star, info = weiss_complementary(b, tol=1e-13, return_info=True)
    assert a_star.shape == b.shape
    assert a_star[0].real > 0 and abs(a_star[0].imag) < 1e-14
    z = np.exp(1j * np.linspace(0, 2 * np.pi, 1024, endpoint=False))
    a_vals = np.polyval(a_star[::-1], z)
    b_vals = np.polyval(b[::-1], z)
    assert np.max(np.abs(np.abs(a_vals) ** 2 + np.abs(b_vals) ** 2 - 1.0)) < 1e-13
    roots = np.roots(a_star[::-1])
    assert np.min(np.abs(roots)) > 1.0
    assert info["tail_norm"] < 1e-13

    # Near-coherent regime: eta = 1e-3, 1e-4
    ca = _cos_target_cheb(5.0, 64, "even")
    for scale in (0.999, 0.9999):
        coef = -(ca * scale)[0::2].copy()
        coef[0] *= 2.0
        bc = coef / 2.0
        b_full = np.concatenate([bc[:0:-1], bc])
        a_s, w_info = weiss_complementary(b_full, tol=1e-13, return_info=True)
        a_v = np.polyval(a_s[::-1], z)
        b_v = np.polyval(b_full[::-1], z)
        assert np.max(np.abs(np.abs(a_v) ** 2 + np.abs(b_v) ** 2 - 1.0)) < 1e-12
        assert w_info["tail_norm"] < 1e-12

    # sup |b| >= 1 raises ValueError
    for bad in ([1.0], [0.6, 0.5]):
        try:
            weiss_complementary(bad)
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass


# ----------------------------------------------------------------------
# Fast QSP response
# ----------------------------------------------------------------------
def test_qsp_response_fast_matches_ying():
    rng = np.random.default_rng(19)
    phi = rng.uniform(-np.pi, np.pi, 33)
    t = np.linspace(-np.pi, np.pi, 257)
    r_ref = qsp_response_ying(phi, t)
    r_fast = qsp_response_fast(phi, t)
    assert np.max(np.abs(r_ref - r_fast)) < 1e-14


# ----------------------------------------------------------------------
# Symmetric QSP via Weiss + INLFFT
# ----------------------------------------------------------------------
def test_qsp_phases_inlfft_edges_and_errors():
    t = np.linspace(-np.pi, np.pi, 400)
    for c in (
        np.array([0.6]),
        np.array([0.0, 0.8]),
        np.array([0.2, 0.0, -0.5]),
        np.array([0.0, 0.3, 0.0, -0.4]),
        np.array([0.0, 0.0, 0.0]),  # zero poly
        np.array([0.2, 0.0, -0.3, 0.0, 0.0]),  # leading zero high-degree coeff
    ):
        phi = qsp_phases_inlfft(c)
        assert len(phi) == len(c)
        assert np.max(np.abs(phi - phi[::-1])) < 1e-13
        err = np.max(np.abs(qsp_response_fast(phi, t).real - cheb_eval(c, np.cos(t))))
        assert err < 1e-13, f"c={c}: err={err:.2e}"

    # Parity mismatch
    try:
        qsp_phases_inlfft([0.2, 0.0, 0.3], parity="odd")
        raise AssertionError("expected ValueError for parity mismatch")
    except ValueError:
        pass

    # Opposite parity nonzero
    try:
        qsp_phases_inlfft([0.2, 0.1, 0.3], parity="even")
        raise AssertionError("expected ValueError for mixed parity")
    except ValueError:
        pass

    # Norm >= 1
    try:
        qsp_phases_inlfft([0.6, 0.0, 0.6], parity="even")
        raise AssertionError("expected ValueError for norm >= 1")
    except ValueError:
        pass


def test_qsp_phases_inlfft_hamiltonian_and_high_degree():
    t = np.linspace(-np.pi, np.pi, 400)
    for tau, d, parity in [
        (0.5, 8, "even"),
        (0.5, 9, "odd"),
        (1.0, 96, "even"),
        (1.0, 97, "odd"),
        (10.0, 256, "even"),
        (50.0, 513, "odd"),
        (200.0, 1024, "even"),
    ]:
        ca = _cos_target_cheb(tau, d, parity) / (1.0 / 0.99)
        phi, info = qsp_phases_inlfft(ca, parity=parity, return_info=True)
        assert len(phi) == d + 1
        assert info["parity"] == parity
        assert np.max(np.abs(phi - phi[::-1])) < 1e-13
        resp = qsp_response_fast(phi, t).real
        poly_vals = cheb_eval(ca, np.cos(t))
        err = np.max(np.abs(resp - poly_vals))
        assert err < 1e-12, f"tau={tau}, d={d}, {parity}: err={err:.2e}"


def test_qsp_phases_inlfft_non_hamiltonian_qsvt_targets():
    t = np.linspace(-np.pi, np.pi, 400)
    x = np.cos(t)
    # 1. Odd erf filter: 0.8 * erf(4x)
    c_erf = _cheb_fit_odd(lambda u: 0.8 * erf(4.0 * u), 65)
    phi_erf = qsp_phases_inlfft(c_erf, parity="odd")
    err_erf = np.max(np.abs(qsp_response_fast(phi_erf, t).real - cheb_eval(c_erf, x)))
    assert err_erf < 1e-12, f"erf QSVT target err={err_erf:.2e}"

    # 2. Regularized matrix inversion: 0.2 * x / (x^2 + 0.04) (max <= 0.5)
    c_inv = _cheb_fit_odd(lambda u: 0.2 * u / (u * u + 0.04), 129)
    phi_inv = qsp_phases_inlfft(c_inv, parity="odd")
    err_inv = np.max(np.abs(qsp_response_fast(phi_inv, t).real - cheb_eval(c_inv, x)))
    assert err_inv < 1e-12, f"inversion QSVT target err={err_inv:.2e}"


# ----------------------------------------------------------------------
# GQSP (arbitrary complex polynomials & direct e^{-i tau cos t})
# ----------------------------------------------------------------------
def test_gqsp_mixed_parity_both_conventions():
    poly = np.array(
        [0.12 + 0.08j, -0.15 + 0.05j, 0.20 - 0.12j, -0.09 - 0.11j, 0.07 + 0.04j]
    )
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    z = np.exp(1j * t)
    target = np.polyval(poly[::-1], z)

    for conv, entry in [("nlft", (0, 1)), ("motlagh_wiebe", (0, 0))]:
        psi, phi, info = gqsp_phases_inlfft(poly, convention=conv, return_info=True)
        assert len(psi) == len(poly) and len(phi) == len(poly)
        assert info["convention"] == conv
        resp = gqsp_response(psi, phi, z, convention=conv)
        assert np.max(np.abs(resp - target)) < 1e-14
        U = gqsp_response(psi, phi, z, convention=conv, return_matrix=True)
        assert np.max(np.abs(U[:, entry[0], entry[1]] - target)) < 1e-14
        # Full 2x2 unitarity: U @ U^\dagger = I
        prod = np.einsum("nij,nkj->nik", U, np.conj(U))
        assert np.max(np.abs(prod - np.eye(2))) < 1e-13

    # Edge case: degree 0
    psi0, phi0 = gqsp_phases_inlfft([0.4 - 0.3j])
    assert np.max(np.abs(gqsp_response(psi0, phi0, z) - (0.4 - 0.3j))) < 1e-15

    # Invalid convention raises ValueError
    try:
        gqsp_phases_inlfft(poly, convention="invalid")
        raise AssertionError("expected ValueError for invalid convention")
    except ValueError:
        pass
    try:
        gqsp_response(psi0, phi0, z, convention="invalid")
        raise AssertionError("expected ValueError for invalid convention")
    except ValueError:
        pass


def test_gqsp_hamiltonian_simulation():
    from scipy.special import jv

    t = np.linspace(0, 2 * np.pi, 128, endpoint=False)
    z = np.exp(1j * t)
    for tau, d, exp_tol in [
        (0.5, 16, 5e-11),  # |J_9(0.5)| ~ 2.07e-11 truncation error
        (10.0, 64, 1e-12),
        (200.0, 512, 1e-12),
        (500.0, 1200, 1e-12),
    ]:
        psi, phi, info = gqsp_hamiltonian_phases(tau, d, return_info=True)
        assert len(psi) == d + 1 and len(phi) == d + 1
        K = info["shift_k"]
        eff_scale = info["effective_scale"]
        resp = gqsp_response(psi, phi, z, convention="nlft")
        ks = np.arange(-K, K + 1)
        poly_coeffs = eff_scale * ((-1j) ** ks) * jv(ks, tau)
        poly_err = np.max(np.abs(resp - np.polyval(poly_coeffs[::-1], z)))
        assert poly_err < 1e-12, f"GQSP factor tau={tau}, d={d}: err={poly_err:.2e}"
        target = eff_scale * (z ** K) * np.exp(-1j * tau * np.cos(t))
        err = np.max(np.abs(resp - target))
        assert err < exp_tol, f"GQSP tau={tau}, d={d}: err={err:.2e}"


# ----------------------------------------------------------------------
# Unified find_phases(..., method="inlfft")
# ----------------------------------------------------------------------
def test_find_phases_inlfft_unified_api():
    t = np.linspace(-np.pi, np.pi, 400)
    for tau, d, parity in [
        (0.5, 8, "even"),
        (0.5, 9, "odd"),
        (1.0, 96, "even"),
        (1.0, 97, "odd"),
        (10.0, 256, "even"),
        (50.0, 513, "odd"),
    ]:
        phi, info = find_phases(
            "hamiltonian", degree=d, method="inlfft", tau=tau,
            parity=parity, return_info=True,
        )
        assert len(phi) == d + 1
        assert info["parity"] == parity
        assert info["scale"] >= 1.0
        if d <= 97:
            err, _, _ = verify_phases(phi, tau, d, parity, n_pts=400, scale=info["scale"])
        else:
            tgt = (np.cos(tau * np.cos(t)) if parity == "even" else np.sin(tau * np.cos(t))) / info["scale"]
            err = np.max(np.abs(qsp_response_fast(phi, t).real - tgt))
        assert err < 1e-11, f"find_phases(inlfft) tau={tau} d={d} {parity}: err={err:.2e}"

    # Parity mismatch raises ValueError
    try:
        qspnlft.find_phases("hamiltonian", degree=8, method="inlfft", tau=0.5, parity="odd")
        raise AssertionError("expected ValueError for parity mismatch")
    except ValueError:
        pass


# ----------------------------------------------------------------------
# Plain-script runner
# ----------------------------------------------------------------------
def _run_all():
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    n_pass = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests)} tests, {n_pass} passed, {len(tests) - n_pass} failed")
    return n_pass == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
