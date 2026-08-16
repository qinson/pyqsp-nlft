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
def test_complex_independent_warns_with_info():
    rng = np.random.default_rng(3)
    g = rng.uniform(-0.5, 0.5, 6) * np.exp(1j * rng.uniform(0, 2 * np.pi, 6))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        err, gamma_rec, info = verify_roundtrip(g, return_info=True)
    assert len(w) == 1, f"expected exactly 1 warning, got {len(w)}"
    assert issubclass(w[0].category, RuntimeWarning)
    assert info["complex_unstable"] is True
    # est_error ~ O(|gamma|^2) must be a sane order-of-magnitude bound:
    # same decade as (or above) the measured error
    assert info["est_error"] >= err * 0.1, (
        f"est_error {info['est_error']:.2e} not a safe bound for measured {err:.2e}"
    )
    assert len(gamma_rec) == len(g)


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


def test_legacy_complex_roundtrip_value_unchanged():
    """v0.1.0 pinned value: general complex gamma roundtrip is lossy at
    8.443e-02; the fix must not silently change the numerics."""
    gamma = np.array([0.5 + 0.1j, 0.3 - 0.2j, -0.2 + 0.4j, 0.1 - 0.3j])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        err, gamma_rec = verify_roundtrip(gamma)
    assert len(gamma_rec) == 4
    assert abs(err - 8.443e-02) < 1e-4, f"behavior drift: {err:.3e}"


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
