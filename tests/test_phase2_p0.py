# -*- coding: utf-8 -*-
"""
Phase 2 P0 tests: tail-trimming fix + precision-boundary detection.

Covers (per 整改方案 2026-08-15 §1.3 / §1.4):
  1. Explicit-length ``n`` parameter on ``nlft_forward`` / ``inverse_nlft``;
     default ``n = len(gamma)`` preserves length (no legacy pop-trimming).
  2. ``trim=True`` keeps the legacy tail-trimming behaviour.
  3. ``verify_roundtrip`` on fast-decaying Bessel gamma (tau=0.5, n=16/24)
     no longer crashes; returns length ``n`` at machine precision.
  4. ``_phase_locked``: all-real / all-zero / common-phase / proportional-
     imaginary -> True; independent-phase complex -> False.
  5. General complex gamma triggers a RuntimeWarning with a sensible
     ``est_error ~ O(|gamma|^2)`` and ``info`` dict; real gamma does not
     warn and stays at machine precision.

Run with ``python -m pytest tests/ -q`` or ``python tests/test_phase2_p0.py``.
"""
import sys
import os
import warnings

import numpy as np
from scipy.special import jv

# allow running as a plain script without installing the package
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

from qspnlft import (
    nlft_forward,
    inverse_nlft,
    verify_roundtrip,
    _phase_locked,
    _est_roundtrip_error,
)


# ----------------------------------------------------------------------
# 1.3 Tail-trimming fix: explicit length parameter
# ----------------------------------------------------------------------
def test_forward_default_preserves_length():
    """Default n = len(gamma): no tail pop-trimming, length preserved."""
    for n in (8, 16, 24):
        g = jv(np.arange(1, n + 1), 0.5)
        a, b = nlft_forward(g)
        assert len(a) == n, f"a length {len(a)} != {n}"
        assert len(b) == n, f"b length {len(b)} != {n}"


def test_forward_trim_true_keeps_legacy_behavior():
    """trim=True preserves the legacy <1e-15 tail pop-trimming."""
    g = jv(np.arange(1, 25), 0.5)  # fast-decaying Bessel, tau=0.5
    a, b = nlft_forward(g, trim=True)
    assert len(b) == 11  # legacy: n=24 -> 12 previously, 11 after padding logic
    assert len(a) == 11


def test_forward_explicit_n():
    """Explicit n shorter/longer than len(gamma) works."""
    g = jv(np.arange(1, 25), 0.5)
    a8, b8 = nlft_forward(g, n=8)
    assert len(a8) == 8 and len(b8) == 8
    # n > len(gamma): zero-padding adds trivial layers
    g4 = np.array([0.5, -0.3, 0.2, 0.1])
    a6, b6 = nlft_forward(g4, n=6)
    assert len(a6) == 6 and len(b6) == 6


def test_inverse_pads_to_requested_length():
    """inverse_nlft zero-pads to the requested n (tail-trimmed inputs)."""
    g = jv(np.arange(1, 25), 0.5)
    a_t, b_t = nlft_forward(g, trim=True)  # length 11
    gamma_rec = inverse_nlft(a_t, b_t, n=24)
    assert len(gamma_rec) == 24
    err = np.max(np.abs(g - gamma_rec))
    assert err < 1e-14, f"padded inverse roundtrip error too large: {err:.2e}"


def test_inverse_default_n_is_len_b():
    """Default n = len(b) keeps legacy semantics."""
    g = np.array([0.5, 0.3, 0.2])
    a, b = nlft_forward(g)
    gamma_rec = inverse_nlft(a, b)
    assert len(gamma_rec) == 3


def test_bessel_large_n_roundtrip_no_crash():
    """Regression: tau=0.5, n=16/24 previously crashed (len 12 vs 24)."""
    for n in (16, 24):
        g = jv(np.arange(1, n + 1), 0.5)
        err, gamma_rec = verify_roundtrip(g)
        assert len(gamma_rec) == n, f"recovered length {len(gamma_rec)} != {n}"
        assert err < 1e-14, f"tau=0.5 n={n} roundtrip err too large: {err:.2e}"


def test_bessel_tau1_n24_roundtrip():
    g = jv(np.arange(1, 25), 1.0)
    err, gamma_rec = verify_roundtrip(g)
    assert len(gamma_rec) == 24
    assert err < 1e-14, f"tau=1.0 n=24 roundtrip err too large: {err:.2e}"


# ----------------------------------------------------------------------
# 1.4 Precision-boundary detection: _phase_locked
# ----------------------------------------------------------------------
def test_phase_locked_real():
    assert _phase_locked(np.array([0.5, -0.3, 0.2, 0.9, -1.2])) is True


def test_phase_locked_all_zero():
    assert _phase_locked(np.zeros(5)) is True


def test_phase_locked_empty():
    assert _phase_locked(np.array([])) is True


def test_phase_locked_common_phase():
    g = 0.4 * np.exp(1j * 0.7) * np.ones(6)
    assert _phase_locked(g) is True


def test_phase_locked_proportional_imag():
    g = np.array([0.5, 0.3, -0.2, 0.1]) * (1 + 1e-6j)
    assert _phase_locked(g) is True


def test_phase_locked_independent_phases():
    rng = np.random.default_rng(3)
    g = rng.uniform(-0.5, 0.5, 8) * np.exp(1j * rng.uniform(0, 2 * np.pi, 8))
    assert _phase_locked(g) is False


def test_phase_locked_tiny_complex_entries():
    """Tiny imaginary parts below fp noise floor are treated as real."""
    g = np.array([0.5, -0.3, 0.2]) + 1e-14j
    assert _phase_locked(g) is True


def test_est_roundtrip_error_scale():
    """~O(|gamma|^2): grows with |gamma| and stays capped at 1."""
    e_small = _est_roundtrip_error(0.1 * np.exp(1j * np.arange(3)))
    e_big = _est_roundtrip_error(0.8 * np.exp(1j * np.arange(3)))
    assert 1e-4 < e_small < 1e-1
    assert e_big <= 1.0
    assert e_big > e_small


# ----------------------------------------------------------------------
# 1.4 Warning + info
# ----------------------------------------------------------------------
def test_complex_independent_machine_precision_no_warning():
    rng = np.random.default_rng(3)
    g = rng.uniform(-0.5, 0.5, 6) * np.exp(1j * rng.uniform(0, 2 * np.pi, 6))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec, info = verify_roundtrip(g, return_info=True)
    assert len(w) == 0, f"expected no warning, got {len(w)}"
    assert info == {}
    assert len(gamma_rec) == len(g)
    assert err < 1e-14, f"complex roundtrip error too large: {err:.2e}"


def test_real_gamma_no_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec, info = verify_roundtrip(
            np.array([0.5, -0.3, 0.2, 0.4]), return_info=True
        )
    assert len(w) == 0, f"real gamma must not warn, got {len(w)}"
    assert info == {}
    assert err < 1e-14


def test_common_phase_complex_no_warning():
    g = 0.3 * np.exp(1j * 1.1) * np.ones(4)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec = verify_roundtrip(g)
    assert len(w) == 0
    assert err < 1e-14


def test_complex_roundtrip_conjugation_fix():
    """Previously pinned at 8.443e-02 due to missing conjugation in
    ``nlft_forward``; now recovers at machine precision (<1e-14)."""
    gamma = np.array([0.5 + 0.1j, 0.3 - 0.2j, -0.2 + 0.4j, 0.1 - 0.3j])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec = verify_roundtrip(gamma)
    assert len(w) == 0
    assert len(gamma_rec) == 4
    assert err < 1e-14, f"conjugation fix failed: {err:.3e}"


def test_nlft_forward_matches_direct_su2_product_complex():
    """``nlft_forward(gamma)`` must match (a*(z), b(z)) from the direct
    2x2 SU(2) matrix product on the unit circle and satisfy unitarity."""
    rng = np.random.default_rng(11)
    z = np.exp(1j * np.linspace(0, 2 * np.pi, 512, endpoint=False))
    for n in (2, 5, 12):
        gamma = rng.normal(0, 0.3, n) + 1j * rng.normal(0, 0.3, n)
        a_star, b = nlft_forward(gamma)
        F = np.zeros((len(z), 2, 2), dtype=complex)
        F[:, 0, 0] = 1.0
        F[:, 1, 1] = 1.0
        for k, g in enumerate(gamma):
            d = np.sqrt(1.0 + np.abs(g) ** 2)
            zk = z ** k
            M = np.zeros((len(z), 2, 2), dtype=complex)
            M[:, 0, 0] = 1.0 / d
            M[:, 0, 1] = (g * zk) / d
            M[:, 1, 0] = (-np.conj(g) / zk) / d
            M[:, 1, 1] = 1.0 / d
            F = F @ M
        a_vals = np.polyval(a_star[::-1], z)
        b_vals = np.polyval(b[::-1], z)
        assert np.max(np.abs(a_vals - F[:, 1, 1])) < 1e-14
        assert np.max(np.abs(b_vals - F[:, 0, 1])) < 1e-14
        assert np.max(np.abs(np.abs(a_vals) ** 2 + np.abs(b_vals) ** 2 - 1.0)) < 1e-14


def test_complex_roundtrip_sweep():
    """Independent-phase complex gamma roundtrips cleanly across magnitudes
    and lengths."""
    for scale in (0.05, 0.2, 0.5, 0.8):
        for n in (4, 10, 20):
            rng = np.random.default_rng(123)
            g = scale * np.exp(1j * rng.uniform(0, 2 * np.pi, n))
            err, gamma_rec = verify_roundtrip(g)
            assert len(gamma_rec) == n
            assert err < 1e-12, f"|g|={scale}, n={n}: err={err:.2e}"


def test_complex_trim_and_explicit_n():
    """trim=True, n < len(gamma), n > len(gamma), and n == 0 work cleanly
    for complex gamma."""
    g = np.array([0.4 + 0.1j, -0.2 + 0.3j, 0.1 - 0.1j, 0.0, 0.0])
    a_t, b_t = nlft_forward(g, trim=True)
    assert len(a_t) <= len(g) and len(b_t) <= len(g)
    rec_t = inverse_nlft(a_t, b_t, n=len(g))
    assert len(rec_t) == len(g)
    assert np.max(np.abs(g - rec_t)) < 1e-14

    a_short, b_short = nlft_forward(g, n=3)
    assert len(a_short) == 3 and len(b_short) == 3
    assert np.max(np.abs(g[:3] - inverse_nlft(a_short, b_short, n=3))) < 1e-14

    a_long, b_long = nlft_forward(g[:3], n=6)
    assert len(a_long) == 6 and len(b_long) == 6
    expected = np.pad(g[:3], (0, 3))
    assert np.max(np.abs(expected - inverse_nlft(a_long, b_long, n=6))) < 1e-14

    a0, b0 = nlft_forward([], n=0)
    assert len(a0) == 0 and len(b0) == 0
    err0, rec0, info0 = verify_roundtrip([], return_info=True)
    assert err0 == 0.0 and len(rec0) == 0 and info0 == {}


def test_ill_conditioned_non_outer_warns():
    """Strongly non-outer / large-norm sequence triggers RuntimeWarning and
    reports ill_conditioned diagnostics."""
    rng = np.random.default_rng(42)
    g = rng.normal(0, 0.8, 50) + 1j * rng.normal(0, 0.8, 50)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec, info = verify_roundtrip(g, return_info=True)
    assert len(w) == 1, f"expected 1 RuntimeWarning, got {len(w)}"
    assert issubclass(w[0].category, RuntimeWarning)
    assert info["ill_conditioned"] is True
    assert info["measured_error"] == err
    assert err > 1e-8
    assert len(gamma_rec) == len(g)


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
