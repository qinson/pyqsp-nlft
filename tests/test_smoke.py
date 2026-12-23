# -*- coding: utf-8 -*-
"""
Smoke tests for pyqsp-nlft.

Covers:
  1. P1 NLFT roundtrip (machine precision ~1e-16)
  2. P2 Bessel init sanity (finite, in range, deterministic)
  3. P3 L-BFGS refinement runs and converges from Bessel init
  4. P4 Prony direct factorization (even/odd parity, verified vs target)
  5. Unified API ``find_phases`` (both methods, tau=0.5, degree=8)

Run with ``python -m pytest tests/ -q`` or ``python tests/test_smoke.py``.
No external data files are required; all checks are self-contained.
"""
import sys
import os

import numpy as np

# allow running as a plain script without installing the package
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

import qspnlft
from qspnlft import (
    find_phases,
    nlft_forward,
    inverse_nlft,
    verify_roundtrip,
    nlft_init,
    nlft_init_normalized,
    optimize_phases,
    target_cheb,
    ying2022_phases,
    verify_phases,
)


# ----------------------------------------------------------------------
# P1: NLFT roundtrip
# ----------------------------------------------------------------------
def test_nlft_roundtrip_real():
    gamma = np.array([0.5, 0.3, 0.2, -0.4, 0.1])
    err, gamma_rec = verify_roundtrip(gamma)
    assert err < 1e-14, f"roundtrip error too large: {err:.2e}"


def test_nlft_roundtrip_complex():
    """General complex gamma now roundtrips at machine precision after
    fixing the complex-conjugation mismatch in ``nlft_forward`` (which
    previously returned ``(conj(a*), b)`` and produced ``8.443e-02``
    roundtrip error here).
    """
    import warnings

    gamma = np.array([0.5 + 0.1j, 0.3 - 0.2j, -0.2 + 0.4j, 0.1 - 0.3j])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec = verify_roundtrip(gamma)
    assert len(w) == 0, f"unexpected warning for well-conditioned complex gamma: {w}"
    assert len(gamma_rec) == len(gamma)
    assert err < 1e-14, f"complex roundtrip error too large: {err:.2e}"

    a_star, b = nlft_forward(gamma)
    z = np.exp(1j * np.linspace(0, 2 * np.pi, 512, endpoint=False))
    a_vals = np.polyval(a_star[::-1], z)
    b_vals = np.polyval(b[::-1], z)
    uni_err = np.max(np.abs(np.abs(a_vals) ** 2 + np.abs(b_vals) ** 2 - 1.0))
    assert uni_err < 1e-14, f"unit-circle unitarity error too large: {uni_err:.2e}"


def test_nlft_roundtrip_small():
    gamma = np.array([0.01, -0.02, 0.03])
    err, _ = verify_roundtrip(gamma)
    assert err < 1e-15


def test_nlft_forward_inverse_consistency():
    rng = np.random.default_rng(7)
    for n in (2, 5, 10):
        gamma = rng.uniform(-0.8, 0.8, n)
        a, b = nlft_forward(gamma)
        gamma_rec = inverse_nlft(a, b)
        assert np.max(np.abs(gamma - gamma_rec)) < 1e-12


# ----------------------------------------------------------------------
# P2: Bessel initialization
# ----------------------------------------------------------------------
def test_bessel_init_shape_and_range():
    for n in (4, 8, 16):
        phi = nlft_init(0.5, n)
        assert phi.shape == (n,)
        assert np.all(np.isfinite(phi))
        assert np.all(np.abs(phi) <= np.pi + 1e-12)


def test_bessel_init_normalized():
    phi = nlft_init_normalized(8.0, 16)
    assert phi.shape == (16,)
    assert np.all(np.isfinite(phi))
    # normalization keeps phases well inside (-pi, pi)
    assert np.max(np.abs(phi)) < np.pi


def test_bessel_init_deterministic():
    phi1 = nlft_init(0.5, 8)
    phi2 = nlft_init(0.5, 8)
    assert np.array_equal(phi1, phi2)


# ----------------------------------------------------------------------
# P3: L-BFGS refinement
# ----------------------------------------------------------------------
def test_lbfgs_refines_bessel_init():
    tau, n = 0.5, 8
    phi0 = nlft_init(tau, n)
    res = optimize_phases(phi0, tau, maxiter=2000)
    assert res["success"] is True or res["nit"] > 0
    assert res["phi"].shape == (n,)
    assert np.all(np.isfinite(res["phi"]))
    assert res["loss"] < 1e-3, f"L-BFGS loss too large: {res['loss']:.3e}"


# ----------------------------------------------------------------------
# P4: Prony direct factorization
# ----------------------------------------------------------------------
def test_prony_even_machine_precision():
    tau, d = 0.5, 8
    ca = target_cheb(tau, d, "even")
    t_eval = np.linspace(0, 2 * np.pi, 2000)
    a_norm = np.max(np.abs(qspnlft.prony.eval_target(ca, t_eval, "even")))
    scale = max(1.0, a_norm / 0.30)
    phi, info = ying2022_phases(ca / scale, d, seed=42, parity="even")
    assert phi.shape == (d + 1,)
    err, P, T = verify_phases(phi, tau, d, "even", n_pts=400, scale=scale)
    assert err < 1e-8, f"Prony even d={d} error too large: {err:.2e}"


def test_prony_odd_parity():
    tau, d = 0.5, 9  # odd degree for odd parity
    ca = target_cheb(tau, d, "odd")
    t_eval = np.linspace(0, 2 * np.pi, 2000)
    a_norm = np.max(np.abs(qspnlft.prony.eval_target(ca, t_eval, "odd")))
    scale = max(1.0, a_norm / 0.30)
    phi, info = ying2022_phases(ca / scale, d, seed=42, parity="odd")
    assert phi.shape == (d + 1,)
    err, P, T = verify_phases(phi, tau, d, "odd", n_pts=400, scale=scale)
    assert err < 1e-8, f"Prony odd d={d} error too large: {err:.2e}"


# ----------------------------------------------------------------------
# Unified API
# ----------------------------------------------------------------------
def test_find_phases_prony():
    phi, info = find_phases(
        "hamiltonian", degree=8, method="prony", tau=0.5, return_info=True
    )
    assert phi.shape == (9,)
    assert np.all(np.isfinite(phi))
    # Prony phases reproduce the SCALED target a(x)/scale (Ying 2022
    # stability condition ||a||_inf <= 1/3), scale reported via info
    scale = info["scale"]
    err, _, _ = verify_phases(phi, 0.5, 8, "even", n_pts=400, scale=scale)
    assert err < 1e-8, f"find_phases(prony) error too large: {err:.2e}"


def test_find_phases_bessel_lbfgs():
    phi = find_phases("hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5)
    assert phi.shape == (8,)
    assert np.all(np.isfinite(phi))


def test_find_phases_requires_tau():
    import pytest

    with pytest.raises(ValueError):
        find_phases("hamiltonian", degree=8, method="prony")


def test_find_phases_parity_mismatch():
    import pytest

    with pytest.raises(ValueError):
        find_phases("hamiltonian", degree=9, method="prony", tau=0.5)  # even default


def test_find_phases_unknown_method():
    import pytest

    with pytest.raises(ValueError):
        find_phases("hamiltonian", degree=8, method="nope", tau=0.5)


# ----------------------------------------------------------------------
# Plain-script runner (when pytest is unavailable)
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
