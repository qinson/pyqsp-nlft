# -*- coding: utf-8 -*-
"""
Prony direct factorization of QSP phases — P4 (Ying 2022).

Converged from ``phase3i/phase3c_ying2022.py`` (v3, the most complete
module, 14887 B) plus the regularized-SVD fallback from
``phase5_regsvd.py``.

Pipeline (Ying 2022, "Stable factorization for phase factors of quantum
signal processing", Quantum 6, 842 (2022); arXiv:2202.02671, Section 3):

  1. Choose complement ``b(t) = b_d sin(dt) + b_{d-2} sin((d-2)t) + ...``
     (leading coefficient dominant, rest random)  [Eq. (6)]
  2. Fourier coefficients of ``g(t) = 1 / (1 - a^2(t) - b^2(t))``
  3. Prony: null space of the Hankel matrix of ``{ghat_{-k}}`` ->
     characteristic polynomial ``m(z) = prod_{|xi|<1} (z - xi)`` [3.1.1]
  4. ``e(z) = z^{-d} m(z)``; ``alpha = (1-a^2-b^2) / (e(z) e(1/z))``
  5. ``c = sqrt(alpha) (e + e(1/z))/2``, ``d = sqrt(alpha) (e - e(1/z))/(2i)``
  6. ``p = a + i c``, ``r = b + i d``
  7. Layer stripping (paper 3.1.2): ``e^{2i phi_n} = p_n / r_n`` (leading
     coefficients) -> phases ``phi_0..phi_d``

Parity handling (KEY):
  ``a(t) = a(x = cos t)`` is always EVEN in t.  The parity refers to
  ``a(x)``:
    even a(x): ``a(t) = sum_{k even} c_k cos(kt)``  -> standard path
    odd  a(x): ``a(t) = sum_{k odd}  c_k cos(kt)``
               -> ``1 - a^2 - b^2`` has ONLY even frequencies (roots come
                  in +/- pairs)
               -> Prony must run on the downsampled even grid
                  (``w = z^2``), giving ``n(w) = prod_{|xi|<1}(w - xi^2)``,
                  degree d
               -> ``e(z) = z^{-d} n(z^2)`` has odd freqs for odd d
               -> after layer stripping, ``Re(U11) = -a(t)``:
                  fix by ``phi_0 += pi``

QSP convention (paper Eq. 3):
  ``U(t, Phi) = e^{i phi0 Z} e^{itX} e^{i phi1 Z} ... e^{itX} e^{i phi_d Z}``
  ``a(t) = Re(U_11(t))``

Stability boundary (measured, see phase5_regsvd_results.json):
  - d <= 96-97 : machine precision, ~1e-13..1e-15
  - d ~ 128    : degrades to ~1e-8..1e-10
  - d ~ 144    : ~1e-5..1e-7
  - d >= 176   : plain SVD Prony collapses; the regularized normal-equation
                 variant (``eps*I + H^T H``) restores partial accuracy and
                 is exposed as ``prony_charpoly_reg`` / ``eps`` argument.

Declared support boundary (v0.2.1):
  - Supported domain:  d <= 160  (``ying2022_phases`` warns for d > 160).
  - Machine precision guaranteed only for d <= 96.
  - d > 160: single-shot SVD/regularized Prony is out of the declared
    support envelope; a true iterative solver (Ying 2022 Sec. 3.3) is on
    the v0.3 roadmap.
"""

from __future__ import annotations

import warnings

import numpy as np

__all__ = [
    "qsp_response_ying",
    "target_cheb",
    "cheb_eval",
    "make_b_coeffs",
    "eval_trig",
    "eval_target",
    "fourier_coeffs_g",
    "prony_charpoly",
    "prony_charpoly_reg",
    "build_pr",
    "layer_stripping_ying",
    "ying2022_phases",
    "check_unitarity",
    "verify_phases",
]


# ----------------------------------------------------------------------
# QSP response, paper convention (Eq. 3)
# ----------------------------------------------------------------------
def qsp_response_ying(phi, t):
    """``U_11(t)`` with ``U = RZ(phi0) W(t) RZ(phi1) ... W(t) RZ(phid)``."""
    t = np.atleast_1d(t)
    # U is a 2x2 matrix-valued function of t
    U = np.zeros((2, 2, len(t)), dtype=complex)
    U[0, 0] = np.exp(1j * phi[0])
    U[1, 1] = np.exp(-1j * phi[0])
    for k in range(1, len(phi)):
        # W(t)
        W = np.zeros((2, 2, len(t)), dtype=complex)
        W[0, 0] = np.cos(t)
        W[1, 1] = np.cos(t)
        W[0, 1] = 1j * np.sin(t)
        W[1, 0] = 1j * np.sin(t)
        U = np.einsum("ab...,bc...->ac...", U, W)
        # RZ(phi[k])
        R = np.zeros((2, 2, len(t)), dtype=complex)
        R[0, 0] = np.exp(1j * phi[k])
        R[1, 1] = np.exp(-1j * phi[k])
        U = np.einsum("ab...,bc...->ac...", U, R)
    return U[0, 0]


# ----------------------------------------------------------------------
# Target polynomial a(t) for Hamiltonian simulation
# ----------------------------------------------------------------------
def target_cheb(tau, d, parity):
    """
    Target ``a(t) = a(x=cos t)`` coefficients in the cos basis:
    ``a(t) = sum_k c[k] cos(kt)``.
      even parity: ``a(x)`` even -> even cos frequencies (``c[1::2]=0``),
                   e.g. ``cos(tau cos t)``
      odd parity:  ``a(x)`` odd  -> odd cos frequencies (``c[0::2]=0``),
                   e.g. ``sin(tau cos t)``
    """
    n_pts = max(16 * d, 512)
    theta = np.linspace(-np.pi, np.pi, n_pts + 1)[:-1]
    if parity == "even":
        ft = np.cos(tau * np.cos(theta))
    else:
        ft = np.sin(tau * np.cos(theta))
    c = np.fft.fft(ft).real / n_pts
    c = 2 * c
    c[0] *= 0.5
    c = c[: d + 1]
    if parity == "even":
        c[1::2] = 0
    else:
        c[0::2] = 0
    return c


def cheb_eval(c, x):
    """Evaluate ``a(x) = sum_k c[k] T_k(x)`` in the Chebyshev basis."""
    x = np.atleast_1d(x)
    T_prev = np.ones_like(x)
    T_cur = x.copy()
    val = c[0] * T_prev + (c[1] * T_cur if len(c) > 1 else 0)
    for k in range(2, len(c)):
        T_next = 2 * x * T_cur - T_prev
        val += c[k] * T_next
        T_prev, T_cur = T_cur, T_next
    return val


# ----------------------------------------------------------------------
# b(t) complement
# ----------------------------------------------------------------------
def make_b_coeffs(d, seed=42, parity="even"):
    """
    ``b(t)`` complement with the SAME parity as ``a(x)`` (paper Eq. (6)):
      even a: ``b(t) = b_d sin(dt) + b_{d-2} sin((d-2)t) + ...`` (d even)
      odd  a: ``b(t) = b_d sin(dt) + b_{d-2} sin((d-2)t) + ...`` (d odd)
    Leading coefficient dominant (0.4), rest random in [-0.05, 0.05].
    Returns a dict ``{frequency: coefficient}``.
    """
    rng = np.random.default_rng(seed)
    freqs = np.arange(d % 2, d + 1, 2)     # d, d-2, d-4, ...
    coeffs = {}
    for f in freqs:
        coeffs[f] = 0.4 if f == d else 0.05 * rng.uniform(-1, 1)
    return coeffs


def eval_trig(coeffs, t, parity="even"):
    """Evaluate ``b(t) = sum_f c_f sin(f t)`` from a freq->coeff dict."""
    t = np.atleast_1d(t)
    val = np.zeros_like(t, dtype=float)
    for f, c in coeffs.items():
        val += c * np.sin(f * t)
    return val


# ----------------------------------------------------------------------
# Evaluate target a(t) from its coefficients (always cos basis)
# ----------------------------------------------------------------------
def eval_target(ca, t, parity="even"):
    """``a(t) = sum_k c[k] cos(kt)``; ``parity`` kept for API compat."""
    t = np.atleast_1d(t)
    val = np.zeros_like(t, dtype=float)
    for j, cj in enumerate(ca):
        if abs(cj) < 1e-15:
            continue
        val += cj * np.cos(j * t)
    return val


# ----------------------------------------------------------------------
# Fourier coeffs of g(t) = 1/(1-a^2-b^2)
# ----------------------------------------------------------------------
def fourier_coeffs_g(ca, b_coeffs, n_coeffs, parity="even"):
    """Fourier coefficients of ``g(t) = 1/(1-a^2-b^2)``.

    ``n_coeffs`` is kept for API compatibility (the paper uses
    ``N_s ~ 40*d`` points for exponential trapezoidal convergence).
    """
    d = len(ca) - 1
    n_pts = max(40 * d, 512)
    t = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    a_t = eval_target(ca, t, parity)
    b_t = eval_trig(b_coeffs, t, parity)
    g_t = 1.0 / (1.0 - a_t**2 - b_t**2)
    return np.fft.fft(g_t) / n_pts


# ----------------------------------------------------------------------
# Prony: characteristic polynomial from Hankel null space
# ----------------------------------------------------------------------
def prony_charpoly(ghat, d, parity="even"):
    """
    ``m(z) = prod_{|xi|<1} (z - xi)``, monic.
      even a: degree 2d, coefficients ``m_0..m_{2d}``,
              Hankel ``(2d+2) x (2d+1)``, ``H[i,j] = ghat[-(i+j+1)]``
      odd  a: ``1-a^2-b^2`` has only even freqs -> roots in +/- pairs.
              Work on the ``w = z^2`` grid: ``n(w) = prod(w - xi^2)``,
              degree d, Hankel ``(d+2) x (d+1)``,
              ``H[i,j] = ghat[-(2(i+j+1))]``
              Returns ``n``; the caller builds ``m(z) = n(z^2)``.
    """
    if parity == "even":
        l = 2 * d + 2      # rows
        nc = 2 * d + 1     # cols = degree 2d + 1 coefficients
        s = np.array([ghat[-(k + 1)] for k in range(l + nc - 1)])
        H = np.array([[s[i + j] for j in range(nc)] for i in range(l)])
        _, _, vh = np.linalg.svd(H)
        m = vh.conj()[-1]
        return m / m[-1]
    else:
        l = d + 2
        nc = d + 1
        # even negative freqs only: s_k = ghat[-(2(k+1))]
        s = np.array([ghat[-(2 * (k + 1))] for k in range(l + nc - 1)])
        H = np.array([[s[i + j] for j in range(nc)] for i in range(l)])
        _, _, vh = np.linalg.svd(H)
        n = vh.conj()[-1]
        return n / n[-1]


def prony_charpoly_reg(ghat, d, parity, eps):
    """
    Regularized Prony characteristic polynomial: smallest eigenvector of
    ``(eps*I + H^T H)`` (single-shot version of Ying 2022's iterative
    solver).  Same Hankel layout as :func:`prony_charpoly`, with
    regularization on the tall/rectangular H.  This is the fallback for
    large ``d`` (>= ~176) where plain SVD collapses.

    Parameters
    ----------
    ghat : ndarray
        Fourier coefficients of ``g`` (as in :func:`prony_charpoly`).
    d : int
        Degree.
    parity : {'even', 'odd'}
    eps : float
        Regularization strength (e.g. 1e-12 .. 1e-8).
    """
    if parity == "even":
        l, nc = 2 * d + 2, 2 * d + 1
        s = np.array([ghat[-(k + 1)] for k in range(l + nc - 1)])
    else:
        l, nc = d + 2, d + 1
        s = np.array([ghat[-(2 * (k + 1))] for k in range(l + nc - 1)])
    H = np.array([[s[i + j] for j in range(nc)] for i in range(l)])
    # regularized normal matrix (smallest eigenvector of eps*I + H^T H)
    A = eps * np.eye(nc) + H.conj().T @ H
    w, V = np.linalg.eigh(A)
    v = V[:, 0]
    # same normalization convention as prony_charpoly (monic, last coeff = 1)
    return v / v[-1]


# ----------------------------------------------------------------------
# Build p, r Laurent coeffs (degrees -d..d)
# ----------------------------------------------------------------------
def build_pr(ca, b_coeffs, m, d, n_alpha_pts=4096, parity="even"):
    """
    Returns ``(p, r)`` as complex arrays of length ``2d+1``,
    index ``k = -d..d -> [k+d]``.  ``alpha`` is computed by averaging
    ``(1-a^2-b^2)/|e|^2`` on the unit circle.

    ``m``: even -> coeffs ``m_0..m_{2d}`` of ``m(z)`` (degree 2d)
           odd  -> coeffs ``n_0..n_d`` of ``n(w)`` (degree d);
                   ``e(z) = z^{-d} n(z^2)``
    """
    if parity == "even":
        e = np.zeros(2 * d + 1, dtype=complex)     # index k+d
        for k in range(-d, d + 1):
            e[k + d] = m[k + d]
    else:
        # e(z) = z^{-d} n(z^2) = sum_j n_j z^{2j-d}
        e = np.zeros(2 * d + 1, dtype=complex)
        for j, nj in enumerate(m):
            k = 2 * j - d
            if -d <= k <= d:
                e[k + d] = nj

    # e(1/z) on unit circle = conj(e(z));  coeff at k = conj(e[-k])
    e_inv = np.zeros(2 * d + 1, dtype=complex)
    for k in range(-d, d + 1):
        e_inv[k + d] = np.conj(e[-k + d])

    # alpha: average on unit circle of (1-a^2-b^2) / (e(z) e(1/z)) = /|e(z)|^2
    t = np.linspace(0, 2 * np.pi, n_alpha_pts, endpoint=False)
    z = np.exp(1j * t)
    a_t = eval_target(ca, t, parity)
    b_t = eval_trig(b_coeffs, t, parity)
    num = 1.0 - a_t**2 - b_t**2
    e_t = sum(e[k + d] * z**k for k in range(-d, d + 1))
    den = np.abs(e_t) ** 2
    alpha = np.mean(num / den)
    sqrt_alpha = np.sqrt(max(alpha.real, 1e-12))

    # c[k] = sqrt(alpha) (e[k] + e[-k])/2 ; d[k] = sqrt(alpha) (e[k]-e[-k])/(2i)
    c = np.zeros(2 * d + 1, dtype=complex)
    dd = np.zeros(2 * d + 1, dtype=complex)
    for k in range(-d, d + 1):
        c[k + d] = sqrt_alpha * (e[k + d] + e[-k + d]) / 2
        dd[k + d] = sqrt_alpha * (e[k + d] - e[-k + d]) / (2j)

    # a(z) Laurent: a(t) = sum_j c_j cos(jt) -> cos(jt) = (z^j + z^{-j})/2
    a_laur = np.zeros(2 * d + 1, dtype=complex)
    for j, cj in enumerate(ca):
        if abs(cj) < 1e-15:
            continue
        if j == 0:
            a_laur[d] += cj
        else:
            a_laur[j + d] += cj / 2
            a_laur[-j + d] += cj / 2

    # b(z) Laurent: b(t) sin basis -> sin(ft) = (z^f - z^{-f})/(2i)
    b_laur = np.zeros(2 * d + 1, dtype=complex)
    for f, cf in b_coeffs.items():
        b_laur[f + d] += cf / (2j)
        b_laur[-f + d] -= cf / (2j)

    p = a_laur + 1j * c
    r = b_laur + 1j * dd
    return p, r, alpha


# ----------------------------------------------------------------------
# Layer stripping (paper 3.1.2, Eq. pr)
# ----------------------------------------------------------------------
def layer_stripping_ying(p, r, d):
    """
    Layer stripping: ``p, r`` are Laurent coefficient arrays of length
    ``2d+1`` (index ``k+d``, ``k = -d..d``).  Returns ``phi[0..d]``
    (``phi_d`` is peeled first, reversed at the end).
    """
    phi = np.zeros(d + 1)
    # work on copies with current degree n
    for n in range(d, -1, -1):
        # leading coeffs: degree n
        p_n = p[n + d]      # index (n)+d
        r_n = r[n + d]
        # e^{2i phi_n} = p_n / r_n
        if abs(r_n) > 1e-12:
            phi_n = 0.5 * np.angle(p_n / r_n)
        else:
            # r_n = 0 (e.g. n=0: r(t) is odd -> r_0 = 0)
            # At the last step only RZ(phi_0) remains: p = e^{i phi_0}
            phi_n = np.angle(p_n)
        phi[n] = phi_n

        if n == 0:
            break

        # transformation (paper Eq. pr):
        # p_new = e^{-i phi} p cos t + e^{i phi} r (-i sin t)
        # r_new = e^{-i phi} p (-i sin t) + e^{i phi} r cos t
        # cos t = (z+z^{-1})/2 ; -i sin t = (z^{-1}-z)/2
        em = np.exp(-1j * phi_n)
        ep = np.exp(1j * phi_n)
        p_new = np.zeros_like(p)
        r_new = np.zeros_like(r)
        for k in range(-n, n + 1):
            idx = k + d
            # contributions to p_new[k]
            # p cos t: em * p * (z+z^-1)/2  -> p[k-1]/2 + p[k+1]/2
            # r (-i sin t): ep * r * (z^-1 - z)/2 -> r[k+1]/2 - r[k-1]/2
            p_km1 = p[idx - 1] if (k - 1) >= -d else 0.0
            p_kp1 = p[idx + 1] if (k + 1) <= d else 0.0
            r_km1 = r[idx - 1] if (k - 1) >= -d else 0.0
            r_kp1 = r[idx + 1] if (k + 1) <= d else 0.0
            p_new[idx] = em * (p_km1 + p_kp1) / 2 + ep * (r_kp1 - r_km1) / 2
            # r_new[k] = em * p * (-i sin t) + ep * r cos t
            #          = em*(p[k+1]-p[k-1])/2 + ep*(r[k-1]+r[k+1])/2
            r_new[idx] = em * (p_kp1 - p_km1) / 2 + ep * (r_km1 + r_kp1) / 2
        p, r = p_new, r_new

    return phi


# ----------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------
def ying2022_phases(ca, d, seed=42, parity="even", verbose=False, eps=None):
    """
    Full Ying2022 Prony pipeline for a target coefficient vector.

    .. note:: Declared support boundary: ``d <= 160`` (machine precision
        only for ``d <= 96``).  A ``UserWarning`` is issued for ``d > 160``;
        in that regime even the ``eps`` regularization only partially
        restores accuracy (see PHASE3_REPORT.md, Appendix regsvd — single
        Tikhonov does not recover precision).  An iterative solver for
        ``d >= 170`` (Ying 2022 Sec. 3.3) is planned for v0.3.

    Parameters
    ----------
    ca : array_like
        Cos-basis target coefficients ``a(t) = sum_k ca[k] cos(kt)``
        (length ``d+1``).
    d : int
        Degree.
    seed : int, default 42
        Seed for the random complement ``b(t)``.
    parity : {'even', 'odd'}, default 'even'
        Parity of ``a(x)``.
    verbose : bool, default False
    eps : float or None, default None
        If given, use the regularized Prony characteristic polynomial
        (``eps*I + H^T H``) instead of plain SVD — the large-``d``
        fallback.

    Returns
    -------
    phi : ndarray (float), shape (d+1,)
    info : dict
        ``{'m': ..., 'alpha': ..., 'b': ...}``
    """
    if d > 160:
        warnings.warn(
            f"ying2022_phases: d={d} exceeds the declared support boundary "
            "(d <= 160; machine precision only for d <= 96). Plain SVD/"
            "single-shot regularized Prony degrades beyond d~160 and does "
            "not recover accuracy at d>=176 (see PHASE3_REPORT.md Appendix "
            "regsvd). An iterative solver for d>=170 is on the v0.3 roadmap.",
            UserWarning,
            stacklevel=2,
        )
    b_coeffs = make_b_coeffs(d, seed, parity)
    n_coeffs = 4 * d + 3
    ghat = fourier_coeffs_g(ca, b_coeffs, n_coeffs, parity)
    if eps is None:
        m = prony_charpoly(ghat, d, parity)
    else:
        m = prony_charpoly_reg(ghat, d, parity, eps)
    p, r, alpha = build_pr(ca, b_coeffs, m, d, parity=parity)
    phi = layer_stripping_ying(p, r, d)
    if parity == "odd":
        # Re(U11) = -a(t) for odd targets: flip global sign via phi_0 += pi
        phi[0] = (phi[0] + np.pi) % (2 * np.pi)
        if phi[0] > np.pi:
            phi[0] -= 2 * np.pi
    return phi, {"m": m, "alpha": alpha, "b": b_coeffs}


# ----------------------------------------------------------------------
# Verification helpers
# ----------------------------------------------------------------------
def check_unitarity(p, r, d, n_pts=1024):
    """``|p(t)|^2 + |r(t)|^2`` should be 1 on the unit circle."""
    t = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    z = np.exp(1j * t)
    p_t = sum(p[k + d] * z**k for k in range(-d, d + 1))
    r_t = sum(r[k + d] * z**k for k in range(-d, d + 1))
    return np.max(np.abs(np.abs(p_t) ** 2 + np.abs(r_t) ** 2 - 1))


def verify_phases(phi, tau, d, parity, n_pts=400, scale=1.0):
    """Max-abs error of the QSP response vs the Hamiltonian target."""
    t = np.linspace(-np.pi, np.pi, n_pts)
    P = qsp_response_ying(phi, t)
    if parity == "even":
        target = np.cos(tau * np.cos(t))
    else:
        target = np.sin(tau * np.cos(t))
    err = np.max(np.abs(np.real(P) - target / scale))
    return err, np.real(P), target / scale
