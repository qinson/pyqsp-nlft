# -*- coding: utf-8 -*-
"""
SU(2) nonlinear Fourier transform (NLFT) for QSP phase factors — P1.

Converged single implementation of the corrected forward/inverse NLFT,
previously living in ``phase3i/nlft_clean.py`` (and its ancestors
``nlft_v3.py`` / ``nlft_final.py`` / ``test_nlft_final.py``).  The inverse
uses layer stripping; the pair achieves machine-precision roundtrips
(max error ~1e-16 for moderate lengths).

Forward transform
-----------------
Given a sequence ``gamma = (gamma_0, ..., gamma_{n-1})`` of NLFT coefficients
(the Schur parameters of a Schur-stable function), build the Blaschke
product

    F(z) = prod_{k=0}^{n-1} Theta_k(z),

    Theta_k(z) = [[1, gamma_k z^k], [-conj(gamma_k) z^{-k}, 1]] / sqrt(1+|gamma_k|^2)

The first column of F(z) gives ``(a(z), b(z))``:

    a(z) = a_0 + a_1 z + ...   (degree <= n-1)
    b(z) = b_0 + b_1 z + ...   (degree <= n-1)

Inverse transform
-----------------
Layer stripping: at each layer ``k`` recover ``gamma_k = b_0 / a_0``
(the corrected formula, *not* ``b_0 / conj(a_0)`` — see notes below),
apply the inverse Blaschke factor, and continue.  This follows
Tsai et al., Algorithm 3.8 (NLFT layer stripping), and matches
Ni et al. (arXiv:2505.12615) for stable inverse NLFT.

Historical correction note
--------------------------
Early versions used ``gk = b[0] / conj(a[0])`` which breaks the
forward/inverse consistency.  The corrected, roundtrip-exact version
uses ``gk = b[0] / a[0]``.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = [
    "nlft_forward",
    "inverse_nlft",
    "verify_roundtrip",
    "_phase_locked",
    "_est_roundtrip_error",
]


def nlft_forward(gamma, n=None, trim=False):
    """Forward NLFT: ``gamma -> (a(z), b(z))``.

    Parameters
    ----------
    gamma : array_like, shape (m,)
        NLFT coefficients (complex).  Any finite complex values are
        allowed; the transform normalizes each Blaschke factor.
    n : int or None, default None
        Requested output length.  ``None`` -> ``len(gamma)`` (no tail
        trimming; the returned ``a, b`` are truncated to exactly ``n``
        coefficients, which is the length the inverse transform needs).
        If ``n > len(gamma)`` the input is zero-padded first (trivial
        Blaschke layers); if ``n < len(gamma)`` only the first ``n``
        coefficients are transformed.
    trim : bool, default False
        Preserve the legacy tail-trimming behaviour: coefficients with
        magnitude ``< 1e-15`` are popped from the end, so the returned
        arrays may be *shorter* than ``n``.  Default ``False`` keeps the
        requested length (behaviour change vs ``v0.1.0``, see changelog).

    Returns
    -------
    a, b : ndarray (complex)
        Laurent/polynomial coefficients of the first column of the
        product ``F(z) = prod_k Theta_k(z)``, length ``n`` unless
        ``trim=True`` (then possibly shorter).
    """
    gamma = np.asarray(gamma, dtype=complex)
    if n is None:
        n = len(gamma)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n > len(gamma):
        gamma = np.pad(gamma, (0, n - len(gamma)))  # trivial layers
    elif n < len(gamma):
        gamma = gamma[:n]

    a = [1.0 + 0j]
    b = [0j]

    for k in range(n):
        g = gamma[k]
        d = np.sqrt(1 + np.abs(g) ** 2)

        new_a_len = max(len(a), len(b) + k)
        new_b_len = max(len(b), len(a) + k)

        a_new = [0j] * new_a_len
        b_new = [0j] * new_b_len

        for j in range(len(a)):
            a_new[j] = a[j]
        for j in range(len(b)):
            m = k - j
            if 0 <= m < new_a_len:
                a_new[m] -= np.conj(g) * b[j]

        for j in range(len(b)):
            b_new[j] = b[j]
        for j in range(len(a)):
            m = k - j
            if 0 <= m < new_b_len:
                b_new[m] += g * a[j]

        a = [c / d for c in a_new]
        b = [c / d for c in b_new]

        if trim:
            while len(a) > 1 and np.abs(a[-1]) < 1e-15:
                a.pop()
            while len(b) > 1 and np.abs(b[-1]) < 1e-15:
                b.pop()

    a = np.array(a)
    b = np.array(b)
    if not trim:
        # the raw (un-trimmed) coefficient arrays grow to O(n^2) length;
        # the inverse transform only consumes the first n coefficients
        # (b is degree <= n-1), so truncate to the requested length.
        a = a[:n]
        b = b[:n]
    return a, b


def inverse_nlft(a, b, n=None):
    """Inverse NLFT via layer stripping: ``(a(z), b(z)) -> gamma``.

    Parameters
    ----------
    a, b : array_like (complex)
        Coefficients of the first column of the NLFT product
        ``(a(z), b(z))`` as returned by :func:`nlft_forward`.
    n : int or None, default None
        Number of layers to recover.  ``None`` -> ``len(b)`` (legacy
        behaviour).  The inputs are zero-padded / truncated to length
        ``n`` first, so the result has exactly ``n`` entries even when
        ``b`` was tail-trimmed by ``nlft_forward(..., trim=True)``.

    Returns
    -------
    gamma : ndarray (complex), shape (n,)
        Recovered NLFT coefficients.  Entries beyond the true support of
        the signal are numerically ~0 (roundoff-level noise) — this is
        exactly what makes fast-decaying Bessel gamma roundtrip at
        machine precision for large ``n``.
    """
    a = list(a)
    b = list(b)
    if n is None:
        n = len(b)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    # align both coefficient sequences to the requested length
    if len(b) < n:
        b = b + [0j] * (n - len(b))
    else:
        b = b[:n]
    if len(a) < n:
        a = a + [0j] * (n - len(a))
    else:
        a = a[:n]

    gamma = []

    for k in range(n):
        if np.abs(a[0]) < 1e-15:
            gamma.extend([0j] * (n - k))
            break

        # CORRECT: gk = b[0] / a[0] (NOT conj(a[0]))
        gk = b[0] / a[0]
        gamma.append(gk)

        if k == n - 1:
            break

        d = np.sqrt(1 + np.abs(gk) ** 2)
        new_len = max(len(a), len(b)) - 1

        a_new = []
        for j in range(new_len):
            a_j = a[j] if j < len(a) else 0j
            b_j = b[j] if j < len(b) else 0j
            a_new.append((a_j + np.conj(gk) * b_j) / d)

        b_new = []
        for j in range(new_len):
            b_j1 = b[j + 1] if j + 1 < len(b) else 0j
            a_j1 = a[j + 1] if j + 1 < len(a) else 0j
            b_new.append((b_j1 - gk * a_j1) / d)

        a, b = a_new, b_new

    return np.array(gamma)


def _phase_locked(gamma, tol=1e-10):
    """True if all ``gamma_k`` share a common phase w.r.t. the real axis.

    The layer-stripping inverse is the *exact algebraic inverse* of the
    forward transform precisely under this condition (SU(2) recursion
    with a fixed real-axis phase reference).  When it fails — general
    complex gamma with layer-independent phases — the roundtrip is lossy
    at ``O(|gamma|^2)`` even in arbitrary-precision arithmetic
    (see ``docs/complex_gamma_diagnosis.md``).

    Checks, in order (each is O(n)):

    1. All-zero input -> ``True`` (trivially phase-locked).
    2. All-real input (imaginary parts at the floating-point noise
       floor) -> ``True`` (standard QSP / Bessel gamma; angles on the
       real axis, mixed signs included).
    3. Common phase line: all ``gamma_k`` lie on a single line through
       the origin (``angle(gamma_k) == phi + m*pi`` for fixed ``phi``)
       -> ``True``.  Implemented via the doubled angle (``angle(gamma^2)``)
       so that opposite signs (a ``pi`` jump) coincide; this covers
       common-phase complex ``r*e^{i*theta}`` *and* proportional-
       imaginary ``real*(1 + i*eps)`` gamma (mixed signs included), both
       of which roundtrip at machine precision.

    Parameters
    ----------
    gamma : array_like (complex)
    tol : float, default 1e-10
        Phase-spread threshold in radians.

    Returns
    -------
    bool
    """
    gamma = np.asarray(gamma, dtype=complex)
    if gamma.size == 0:
        return True
    gmax = float(np.max(np.abs(gamma)))
    if not np.isfinite(gmax):
        return False
    if gmax < 1e-300:
        return True  # all zero
    # all-real (up to fp noise): angles lie on the real axis -> locked
    if np.max(np.abs(gamma.imag)) <= 1e-12 * max(1.0, gmax):
        return True
    # common phase line: angles mod pi coincide (doubled angle)
    ang = np.angle(gamma)
    spread = np.max(np.abs(np.angle(np.exp(1j * (2 * (ang - ang[0]))))))
    return bool(spread < tol)


def _est_roundtrip_error(gamma):
    """Conservative expected roundtrip-error magnitude for non-locked
    complex gamma: ``~O(|gamma|^2)``, i.e. ``min(1, 2*max|gamma|^2)``.

    Measured data (see docs/complex_gamma_diagnosis.md): |gamma| 0.05 ->
    7.3e-4, 0.1 -> 2.3e-3, 0.2 -> 9.0e-3, 0.3 -> 4.1e-2, 0.5 -> 0.48,
    0.8 -> 0.71.  ``2*max|gamma|^2`` stays at or above all measured
    values, so it is a safe order-of-magnitude upper estimate.
    """
    gmax = float(np.max(np.abs(np.asarray(gamma, dtype=complex))))
    return min(1.0, 2.0 * gmax * gmax)


_WARN_MSG = (
    "{fn}: complex gamma with independent phases is lossy for the "
    "layer-stripping inverse (est. error ~ O(|gamma|^2), est. ~{est:.1e}, "
    "measured up to ~1e-1). Machine precision is guaranteed only for real "
    "gamma / Bessel (standard QSP). Stable inverse NLFT for general "
    "complex gamma is tracked as milestone M3 (Ni et al. 2025, "
    "arXiv:2505.12615)."
)


def verify_roundtrip(gamma, verbose=False, return_info=False):
    """Verify forward-inverse roundtrip of NLFT coefficients.

    Parameters
    ----------
    gamma : array_like (complex)
    verbose : bool, default False
        Print original / recovered / error.
    return_info : bool, default False
        Also return a diagnostics dict.  For general complex gamma
        (phase-independent) it contains ``{'complex_unstable': True,
        'est_error': <float>}`` and a :class:`RuntimeWarning` is issued.

    Returns
    -------
    (max_err, gamma_rec) : (float, ndarray)
        ``gamma_rec`` has exactly ``len(gamma)`` entries (tail-trimming
        fix, v0.2.0).
    (max_err, gamma_rec, info) : tuple
        When ``return_info=True``.
    """
    gamma = np.asarray(gamma, dtype=complex)
    n = len(gamma)
    a, b = nlft_forward(gamma, n=n, trim=False)
    gamma_rec = inverse_nlft(a, b, n=n)
    err = np.max(np.abs(gamma - gamma_rec))
    info = {}
    if not _phase_locked(gamma):
        est = _est_roundtrip_error(gamma)
        info = {"complex_unstable": True, "est_error": est}
        warnings.warn(
            _WARN_MSG.format(fn="verify_roundtrip", est=est),
            RuntimeWarning,
            stacklevel=2,
        )
    if verbose:
        print(f"Original:  {gamma}")
        print(f"Recovered: {gamma_rec}")
        print(f"Error:     {err:.2e}")
    if return_info:
        return err, gamma_rec, info
    return err, gamma_rec
