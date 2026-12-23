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

The second column / conjugate first-column pair ``(a*(z), b(z))`` of
``F(z)`` are both polynomials in non-negative powers of ``z``:

    a*(z) = a*_0 + a*_1 z + ...   (degree <= n-1)
    b(z)  = b_0  + b_1  z + ...   (degree <= n-1)

and satisfy the recursion

    a*_{k+1}(z) = (a*_k(z) - gamma_k z^k b*_k(z)) / sqrt(1+|gamma_k|^2)
    b_{k+1}(z)  = (b_k(z)  + gamma_k z^k a_k(z))  / sqrt(1+|gamma_k|^2)

where ``f*(z) = conj(f(1/conj(z)))`` reverses and conjugates the polynomial
coefficients (matching Ni et al., arXiv:2505.12615v2, and arXiv:2612.03446).

Inverse transform
-----------------
Layer stripping: at each layer ``k`` recover ``gamma_k = b_0 / a*_0``
(the corrected formula, *not* ``b_0 / conj(a*_0)`` — see notes below),
apply the inverse Blaschke factor ``R_{gamma_k}(a*, b)``, and continue.
This follows Tsai et al., Algorithm 3.8 (NLFT layer stripping), and
matches Ni et al. (arXiv:2505.12615v2) for stable inverse NLFT.

Historical correction notes
---------------------------
1. Early versions used ``gk = b[0] / conj(a[0])`` which breaks the
   forward/inverse consistency.  The corrected formula uses
   ``gk = b[0] / a[0]``.
2. Through v0.2.1, ``nlft_forward`` omitted the complex conjugation when
   updating reversed coefficients (``a_new[m] -= conj(g) * b[j]`` and
   ``b_new[m] += g * a[j]``), returning ``(a(1/z), b(z)) = (conj(a*), b)``
   instead of ``(a*(z), b(z))``.  That coincided with ``(a*, b)`` for real
   or phase-locked ``gamma`` but caused ``O(|gamma|^2)`` roundtrip error on
   general complex ``gamma`` with independent phases.  Fixing both updates
   to ``- g * conj(b_prev[::-1])`` and ``+ g * conj(a_prev[::-1])`` restores
   machine-precision roundtrips for general complex ``gamma`` whenever
   ``a*(z)`` is well-conditioned (outer).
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
    """Forward NLFT: ``gamma -> (a*(z), b(z))``.

    Parameters
    ----------
    gamma : array_like, shape (m,)
        NLFT coefficients (complex).  Any finite complex values are
        allowed; the transform normalizes each Blaschke factor.
    n : int or None, default None
        Requested output length.  ``None`` -> ``len(gamma)`` (no tail
        trimming; the returned ``a, b`` have exactly ``n`` coefficients
        in non-negative powers of ``z``).
        If ``n > len(gamma)`` the input is zero-padded first (trivial
        Blaschke layers); if ``n < len(gamma)`` only the first ``n``
        coefficients are transformed.
    trim : bool, default False
        Preserve the legacy tail-trimming behaviour: trailing coefficients
        with magnitude ``< 1e-15`` are trimmed (down to a minimum length
        of 1), so the returned arrays may be *shorter* than ``n``.
        Default ``False`` keeps the requested length.

    Returns
    -------
    a, b : ndarray (complex)
        Polynomial coefficients of ``(a*(z), b(z))`` from
        ``F(z) = prod_k Theta_k(z) = [[a(z), b(z)], [-b*(z), a*(z)]]``,
        ordered by non-negative powers ``z^0, ..., z^{n-1}``, length ``n``
        unless ``trim=True`` (then possibly shorter).
    """
    gamma = np.asarray(gamma, dtype=complex)
    if n is None:
        n = len(gamma)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return np.array([], dtype=complex), np.array([], dtype=complex)
    if n > len(gamma):
        gamma = np.pad(gamma, (0, n - len(gamma)))  # trivial layers
    elif n < len(gamma):
        gamma = gamma[:n]

    a = np.zeros(n, dtype=complex)
    b = np.zeros(n, dtype=complex)
    a[0] = 1.0 + 0j

    for k in range(n):
        g = gamma[k]
        d = np.sqrt(1.0 + np.abs(g) ** 2)
        a_prev = a[: k + 1].copy()
        b_prev = b[: k + 1].copy()
        # m = k - j for j = 0..k corresponds to reversed slice [k::-1].
        a[: k + 1] = (a_prev - g * np.conj(b_prev[::-1])) / d
        b[: k + 1] = (b_prev + g * np.conj(a_prev[::-1])) / d

    if trim:
        end_a = n
        while end_a > 1 and np.abs(a[end_a - 1]) < 1e-15:
            end_a -= 1
        end_b = n
        while end_b > 1 and np.abs(b[end_b - 1]) < 1e-15:
            end_b -= 1
        return a[:end_a], b[:end_b]

    return a, b


def inverse_nlft(a, b, n=None):
    """Inverse NLFT via layer stripping: ``(a*(z), b(z)) -> gamma``.

    Parameters
    ----------
    a, b : array_like (complex)
        Polynomial coefficients of ``(a*(z), b(z))`` ordered by
        non-negative powers ``z^0, ..., z^{n-1}``, as returned by
        :func:`nlft_forward`.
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

    Retained for backward compatibility and phase-lock inspection.  Prior
    to the ``nlft_forward`` complex-conjugation fix, ``nlft_forward``
    omitted conjugation on reversed updates so only phase-locked ``gamma``
    roundtripped accurately.  After the fix, ``inverse_nlft(a*, b)`` is
    the exact algebraic inverse for general complex ``gamma`` as well;
    numerical instability in floating point occurs only when ``a*(z)``
    violates the outer condition (zeros inside or near the unit disk,
    see Ni et al., arXiv:2505.12615v2, Theorem 5.5).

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
       imaginary ``real*(1 + i*eps)`` gamma (mixed signs included).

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
    """Legacy conservative ``O(|gamma|^2)`` estimate: ``min(1, 2*max|gamma|^2)``.

    Retained for backward compatibility.  This heuristic estimated the
    pre-fix ``nlft_forward`` conjugation mismatch for non-phase-locked
    complex ``gamma``; after the conjugation fix, layer stripping is
    exact in exact arithmetic and actual floating-point error depends on
    the outer margin of ``a*(z)`` rather than ``_phase_locked(gamma)``.
    """
    gmax = float(np.max(np.abs(np.asarray(gamma, dtype=complex))))
    return min(1.0, 2.0 * gmax * gmax)


_WARN_MSG = (
    "{fn}: roundtrip error {err:.2e} indicates numerical ill-conditioning "
    "in layer stripping (likely non-outer a*(z) with zeros inside/near the "
    "unit disk or large ||gamma||). Per Ni et al. (arXiv:2505.12615v2, "
    "Theorem 5.5), layer stripping is provably stable when a*(z) has no "
    "zeros in the closed unit disk."
)


def verify_roundtrip(gamma, verbose=False, return_info=False):
    """Verify forward-inverse roundtrip of NLFT coefficients.

    Parameters
    ----------
    gamma : array_like (complex)
    verbose : bool, default False
        Print original / recovered / error.
    return_info : bool, default False
        Also return a diagnostics dict.  When the measured roundtrip error
        exceeds ``1e-8`` (indicating floating-point ill-conditioning such
        as non-outer ``a*(z)``), it contains ``{'ill_conditioned': True,
        'measured_error': <float>}`` and a :class:`RuntimeWarning` is
        issued; otherwise ``info`` is ``{}``.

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
    if n == 0:
        gamma_rec = np.array([], dtype=complex)
        err = 0.0
        info = {}
        if verbose:
            print(f"Original:  {gamma}")
            print(f"Recovered: {gamma_rec}")
            print(f"Error:     {err:.2e}")
        if return_info:
            return err, gamma_rec, info
        return err, gamma_rec

    a, b = nlft_forward(gamma, n=n, trim=False)
    gamma_rec = inverse_nlft(a, b, n=n)
    err = float(np.max(np.abs(gamma - gamma_rec)))
    info = {}
    if not np.isfinite(err) or err > 1e-8:
        info = {"ill_conditioned": True, "measured_error": err}
        warnings.warn(
            _WARN_MSG.format(fn="verify_roundtrip", err=err),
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
