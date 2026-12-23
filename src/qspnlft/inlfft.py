# -*- coding: utf-8 -*-
"""
Weiss FFT complementary polynomial + Inverse Nonlinear Fast Fourier
Transform (INLFFT) on SU(2) — QSP and GQSP unified solver.

Implements the divide-and-conquer ``O(n log^2 n)`` inverse NLFT algorithm
(Algorithm 1) and the unified QSP / GQSP correspondence from:

    H. Ni, R. Sarkar, L. Ying, and L. Lin,
    "Stable inverse nonlinear fast Fourier transform on SU(2) with
    applications to quantum signal processing",
    arXiv:2505.12615v2 (Dec 2026)

along with the adaptive Weiss FFT algorithm for computing the unique
outer complementary polynomial ``a*(z)`` (Alexis et al., arXiv:2407.05634;
Berntson & Sünderhauf, arXiv:2406.04246).

Conventions
-----------
All polynomial coefficient arrays are ordered by non-negative powers
``z^0, z^1, ..., z^{n-1}``, matching :func:`qspnlft.nlft.nlft_forward`
and :func:`qspnlft.nlft.inverse_nlft`:

    F(z) = prod_{k=0}^{n-1} (1 / sqrt(1 + |gamma_k|^2))
           * [[1, gamma_k z^k], [-conj(gamma_k) z^{-k}, 1]]
         = [[a(z), b(z)], [-b*(z), a*(z)]],

where ``f*(z) = conj(f(1 / conj(z)))``.  Notice that the divide-and-conquer
recursion explicitly conjugates reversed polynomials (``np.conj(p[::-1])``),
making it exact for general complex ``gamma`` (including GQSP), not just
real symmetric QSP.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv

__all__ = [
    "nlft_forward_fast",
    "inverse_nlft_fast",
    "weiss_complementary",
    "qsp_response_fast",
    "qsp_phases_inlfft",
    "gqsp_phases_inlfft",
    "gqsp_response",
    "gqsp_hamiltonian_phases",
]


def _conv_fft(x, y, truncate_start=None, truncate_end=None):
    """Linear convolution via direct sum (small) or power-of-2 FFT."""
    lx, ly = len(x), len(y)
    if lx == 0 or ly == 0:
        return np.array([], dtype=complex)
    if min(lx, ly) < 128:
        z = np.convolve(x, y)
    else:
        n_full = lx + ly - 1
        n_fft = 1 << (n_full - 1).bit_length()
        z = np.fft.ifft(np.fft.fft(x, n_fft) * np.fft.fft(y, n_fft))[:n_full]
    if truncate_start is not None:
        return z[truncate_start:truncate_end]
    return z


def _nlft_fwd_rec(gamma):
    """Divide-and-conquer forward SU(2) NLFT returning ``(xi, eta)``.

    Here ``eta[:-1]`` are the coefficients of ``a*(z)`` and ``xi[:-1]``
    are the coefficients of ``b(z)`` for ``z^0, ..., z^{n-1}``.
    """
    n = len(gamma)
    if n == 1:
        g = gamma[0]
        inv_rho = 1.0 / np.sqrt(1.0 + np.abs(g) ** 2)
        xi = np.array([g * inv_rho, 0.0 + 0.0j], dtype=complex)
        eta = np.array([inv_rho + 0.0j, 0.0 + 0.0j], dtype=complex)
        return xi, eta

    m = (n + 1) // 2
    xi1, eta1 = _nlft_fwd_rec(gamma[:m])
    xi2, eta2 = _nlft_fwd_rec(gamma[m:])
    eta1_star = np.conj(eta1[::-1])
    xi1_star = np.conj(xi1[::-1])
    xi = _conv_fft(xi1, eta2) + _conv_fft(eta1_star, xi2)
    eta = _conv_fft(eta1, eta2) - _conv_fft(xi1_star, xi2)
    return xi, eta


def nlft_forward_fast(gamma, n=None):
    """Fast ``O(n log^2 n)`` forward SU(2) NLFT: ``gamma -> (a*(z), b(z))``.

    Matches :func:`qspnlft.nlft.nlft_forward` (with ``trim=False``) for
    real and general complex ``gamma``.

    Parameters
    ----------
    gamma : array_like (complex)
        NLFT coefficients.
    n : int or None, default None
        Output length (defaults to ``len(gamma)``).  Zero-pads if
        ``n > len(gamma)`` and truncates if ``n < len(gamma)``.

    Returns
    -------
    a_star, b : ndarray (complex), shape (n,)
        Polynomial coefficients of ``(a*(z), b(z))`` ordered by
        non-negative powers ``z^0, ..., z^{n-1}``.
    """
    gamma = np.asarray(gamma, dtype=complex)
    if n is None:
        n = len(gamma)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return np.array([], dtype=complex), np.array([], dtype=complex)
    if n > len(gamma):
        gamma = np.pad(gamma, (0, n - len(gamma)))
    elif n < len(gamma):
        gamma = gamma[:n]
    xi, eta = _nlft_fwd_rec(gamma)
    return eta[:-1], xi[:-1]


def _inlfft_rec(ac, bc):
    """Recursive divide-and-conquer INLFFT (arXiv:2505.12615v2, Alg. 1)."""
    n = len(ac)
    if n == 1:
        if np.abs(ac[0]) < 1e-15:
            g = 0.0 + 0.0j
        else:
            g = bc[0] / ac[0]
        inv_rho = 1.0 / np.sqrt(1.0 + np.abs(g) ** 2)
        xi = np.array([g * inv_rho, 0.0 + 0.0j], dtype=complex)
        eta = np.array([inv_rho + 0.0j, 0.0 + 0.0j], dtype=complex)
        return np.array([g], dtype=complex), xi, eta

    m = (n + 1) // 2
    g1, xi1, eta1 = _inlfft_rec(ac[:m], bc[:m])
    eta1_star = np.conj(eta1[::-1])
    xi1_star = np.conj(xi1[::-1])
    am = _conv_fft(eta1_star, ac, m, n) + _conv_fft(xi1_star, bc, m, n)
    bm = -_conv_fft(xi1, ac, m, n) + _conv_fft(eta1, bc, m, n)
    g2, xi2, eta2 = _inlfft_rec(am, bm)
    gamma = np.concatenate([g1, g2])
    xi = _conv_fft(xi1, eta2) + _conv_fft(eta1_star, xi2)
    eta = _conv_fft(eta1, eta2) - _conv_fft(xi1_star, xi2)
    return gamma, xi, eta


def inverse_nlft_fast(a_star, b, n=None):
    """Fast ``O(n log^2 n)`` inverse SU(2) NLFT (INLFFT).

    Computes the same layer-stripping sequence as
    :func:`qspnlft.nlft.inverse_nlft` via divide-and-conquer and FFT
    polynomial multiplication, exact for both real and general complex
    ``gamma`` when ``a*(z)`` is outer (no zeros in the closed unit disk).

    Parameters
    ----------
    a_star, b : array_like (complex)
        Polynomial coefficients of ``(a*(z), b(z))`` ordered by
        non-negative powers ``z^0, ..., z^{n-1}``.
    n : int or None, default None
        Number of layers to recover (defaults to ``len(b)``).

    Returns
    -------
    gamma : ndarray (complex), shape (n,)
        Recovered NLFT coefficients.
    """
    a_star = np.asarray(a_star, dtype=complex)
    b = np.asarray(b, dtype=complex)
    if n is None:
        n = len(b)
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    if n == 0:
        return np.array([], dtype=complex)

    ac = np.zeros(n, dtype=complex)
    bc = np.zeros(n, dtype=complex)
    ac[: min(len(a_star), n)] = a_star[:n]
    bc[: min(len(b), n)] = b[:n]
    gamma, _, _ = _inlfft_rec(ac, bc)
    return gamma


def weiss_complementary(b_coeffs, tol=1e-13, max_N=1 << 22, return_info=False):
    """Compute the unique outer complementary polynomial ``a*(z)`` via Weiss FFT.

    Given ``b(z) = sum_{k=0}^{d} b_k z^k`` with ``sup_{|z|=1} |b(z)| < 1``,
    computes the unique outer polynomial ``a*(z)`` (no zeros in the closed
    unit disk, ``a*(0) > 0``) satisfying ``|a*(z)|^2 + |b(z)|^2 = 1`` on
    the unit circle.

    Uses an adaptive FFT grid starting at ``2^ceil(log2(max(8*n, 64)))``
    and doubling until the relative tail norm outside ``[0..d]`` drops
    below ``tol`` (or ``N >= max_N``).

    Parameters
    ----------
    b_coeffs : array_like (complex), shape (d+1,)
        Coefficients of ``b(z)`` ordered from ``z^0`` to ``z^d``.
    tol : float, default 1e-13
        Target relative tail-norm tolerance for the outer polynomial.
    max_N : int, default 2**22
        Maximum FFT grid size.
    return_info : bool, default False
        If True, return ``(a_star, info)`` with diagnostics dict
        ``{'n_fft': int, 'tail_norm': float, 'max_b': float}``.

    Returns
    -------
    a_star : ndarray (complex), shape (d+1,)
        Coefficients of the outer complementary polynomial ``a*(z)``.
    (a_star, info) : tuple
        When ``return_info=True``.

    Raises
    ------
    ValueError
        If ``sup_{|z|=1} |b(z)| >= 1``.
    """
    b_coeffs = np.asarray(b_coeffs, dtype=complex)
    if b_coeffs.ndim != 1:
        raise ValueError("b_coeffs must be a 1-D array.")
    n = len(b_coeffs)
    if n == 0:
        out = np.array([], dtype=complex)
        info = {"n_fft": 0, "tail_norm": 0.0, "max_b": 0.0}
        return (out, info) if return_info else out
    if n == 1:
        mag = float(np.abs(b_coeffs[0]))
        if mag >= 1.0:
            raise ValueError(
                f"sup |b(z)| = {mag:.6f} >= 1; polynomial must be strictly bounded by 1."
            )
        out = np.array([np.sqrt(1.0 - mag * mag) + 0.0j], dtype=complex)
        info = {"n_fft": 1, "tail_norm": 0.0, "max_b": mag}
        return (out, info) if return_info else out

    N = 1 << (max(8 * n, 64) - 1).bit_length()
    max_N = max(N, int(max_N))
    while True:
        # b(e^{i 2pi j / N}) = N * IFFT(b_coeffs, N)
        bz = np.fft.ifft(b_coeffs, n=N) * N
        max_b = float(np.max(np.abs(bz)))
        if max_b >= 1.0:
            raise ValueError(
                f"sup |b(z)| = {max_b:.6f} >= 1; polynomial must be strictly bounded by 1."
            )
        R = 0.5 * np.log(1.0 - np.abs(bz) ** 2)
        r = np.fft.fft(R) / N
        g = np.zeros(N, dtype=complex)
        g[0] = r[0]
        g[1 : N // 2] = 2.0 * r[1 : N // 2]
        g[N // 2] = r[N // 2]
        a_star_z = np.exp(np.fft.ifft(g) * N)
        a_all = np.fft.fft(a_star_z) / N
        norm_all = float(np.linalg.norm(a_all))
        tail_norm = float(np.linalg.norm(a_all[n:]) / norm_all) if norm_all > 0.0 else 0.0
        if tail_norm < tol or N >= max_N:
            out = a_all[:n]
            info = {"n_fft": int(N), "tail_norm": tail_norm, "max_b": max_b}
            return (out, info) if return_info else out
        N *= 2


def qsp_response_fast(phi, t):
    """Vectorized ``U_11(t)`` matching :func:`qspnlft.prony.qsp_response_ying`.

    Evaluates ``U(t) = RZ(phi_0) W(t) RZ(phi_1) ... W(t) RZ(phi_d)`` with
    ``W(t) = exp(i t X)`` via scalar 2x2 recurrence instead of repeated
    ``np.einsum`` allocations.
    """
    phi = np.asarray(phi, dtype=float)
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    ct = np.cos(t_arr)
    ist = 1j * np.sin(t_arr)
    u00 = np.full(t_arr.shape, np.exp(1j * phi[0]), dtype=complex)
    u01 = np.zeros(t_arr.shape, dtype=complex)
    for k in range(1, len(phi)):
        w00 = u00 * ct + u01 * ist
        w01 = u00 * ist + u01 * ct
        ep = np.exp(1j * phi[k])
        u00 = w00 * ep
        u01 = w01 * np.conj(ep)
    return u00


def qsp_phases_inlfft(cheb_coeffs, parity=None, tol=1e-13, return_info=False):
    """Compute symmetric QSP phases via Weiss FFT + INLFFT.

    Given a real degree-``d`` Chebyshev polynomial
    ``f(x) = sum_{k=0}^{d} c_k T_k(x)`` with fixed parity and
    ``max_{x in [-1, 1]} |f(x)| < 1``, returns symmetric phase factors
    ``phi[0..d]`` such that ``Re(qsp_response_ying(phi, t)) == f(cos t)``.

    Exploits symmetry to run INLFFT on only the first ``d // 2 + 1``
    coefficients.

    Parameters
    ----------
    cheb_coeffs : array_like (float), shape (d+1,)
        Chebyshev coefficients ``c_0, ..., c_d`` (opposite-parity entries
        must be zero within ``1e-12``).
    parity : {'even', 'odd'} or None, default None
        Expected parity of ``f``; inferred from ``d % 2`` if None.
    tol : float, default 1e-13
        Tail-norm tolerance passed to :func:`weiss_complementary`.
    return_info : bool, default False
        If True, return ``(phi, info)``.

    Returns
    -------
    phi : ndarray (float), shape (d+1,)
        Symmetric QSP phase sequence in the ``W_t`` convention.
    (phi, info) : tuple
        When ``return_info=True``.
    """
    c = np.asarray(cheb_coeffs, dtype=float)
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("cheb_coeffs must be a non-empty 1-D real array.")
    d = len(c) - 1
    p = d % 2
    inferred_parity = "even" if p == 0 else "odd"
    if parity is not None:
        if parity not in ("even", "odd"):
            raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
        if parity != inferred_parity:
            raise ValueError(
                f"parity={parity!r} does not match degree={d} "
                f"(expected {inferred_parity!r})."
            )
    else:
        parity = inferred_parity

    opp = c[1 - p :: 2]
    if opp.size > 0 and float(np.max(np.abs(opp))) > 1e-12:
        raise ValueError(
            f"Opposite-parity Chebyshev coefficients exceed 1e-12 "
            f"(max={float(np.max(np.abs(opp))):.2e}) for parity={parity!r}."
        )

    coef = -c[p::2].copy()
    if p == 0:
        coef[0] *= 2.0
    bc_half = coef / 2.0
    if p == 0:
        b_full = np.concatenate([bc_half[:0:-1], bc_half])
    else:
        b_full = np.concatenate([bc_half[::-1], bc_half])

    a_star, w_info = weiss_complementary(b_full, tol=tol, return_info=True)
    m_red = d // 2 + 1
    g_half = inverse_nlft_fast(a_star[:m_red], b_full[:m_red], n=m_red).real
    psi_half = np.arctan(g_half)

    if d == 0:
        phi = np.array([psi_half[0] + np.pi / 2], dtype=float)
    else:
        if p == 0:
            psi = np.concatenate([psi_half, psi_half[-2::-1]])
        else:
            psi = np.concatenate([psi_half, psi_half[::-1]])
        phi = psi.copy()
        phi[0] += np.pi / 4
        phi[-1] += np.pi / 4

    info = {"parity": parity, "degree": d, **w_info}
    return (phi, info) if return_info else phi


def _validate_gqsp_convention(convention):
    if convention not in ("nlft", "motlagh_wiebe"):
        raise ValueError(
            f"Unknown GQSP convention {convention!r}; "
            "choose 'nlft' or 'motlagh_wiebe'."
        )


def gqsp_phases_inlfft(poly_coeffs, tol=1e-13, convention="nlft", return_info=False):
    """Compute GQSP rotation angles for an arbitrary complex polynomial.

    Given ``P(z) = sum_{k=0}^{d} c_k z^k`` (no parity constraint, complex
    coefficients allowed) with ``sup_{|z|=1} |P(z)| < 1``, uses Weiss FFT
    plus complex INLFFT (arXiv:2505.12615v2, Theorem 3.3) to compute
    ``(psi, phi)`` of length ``d + 1`` parameterizing ``SU(2)`` rotations:

        R(psi, phi) = [[cos(psi), e^{i phi} sin(psi)],
                       [-e^{-i phi} sin(psi), cos(psi)]].

    In ``convention='nlft'``, ``[U_GQSP(z)]_{0,1} == P(z)`` where
    ``U_GQSP(z) = R(psi_0, phi_0) prod_{k=1}^{d} (diag(z, 1) R(psi_k, phi_k))``.
    In ``convention='motlagh_wiebe'``, right-multiplying by the fixed gate
    ``S = [[0, -1], [1, 0]]`` yields ``[U_MW(z)]_{0,0} == P(z)``.

    Parameters
    ----------
    poly_coeffs : array_like (complex), shape (d+1,)
        Coefficients ordered from ``z^0`` to ``z^d``.
    tol : float, default 1e-13
        Tail-norm tolerance passed to :func:`weiss_complementary`.
    convention : {'nlft', 'motlagh_wiebe'}, default 'nlft'
        Target matrix entry convention (the angles ``(psi, phi)`` are
        identical; ``'motlagh_wiebe'`` documents the trailing ``S`` gate).
    return_info : bool, default False
        If True, return ``(psi, phi, info)``.

    Returns
    -------
    psi, phi : ndarray (float), shape (d+1,)
        GQSP angle sequences.
    (psi, phi, info) : tuple
        When ``return_info=True``.
    """
    _validate_gqsp_convention(convention)
    c = np.asarray(poly_coeffs, dtype=complex)
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("poly_coeffs must be a non-empty 1-D array.")

    a_star, w_info = weiss_complementary(c, tol=tol, return_info=True)
    gamma = inverse_nlft_fast(a_star, c, n=len(c))
    psi = np.arctan(np.abs(gamma))
    phi = np.angle(gamma)

    info = {"degree": len(c) - 1, "convention": convention, **w_info}
    return (psi, phi, info) if return_info else (psi, phi)


def gqsp_response(psi, phi, z, convention="nlft", return_matrix=False):
    """Evaluate a GQSP circuit on complex signal values ``z`` (on ``|z|=1``).

    Parameters
    ----------
    psi, phi : array_like (float), shape (d+1,)
        GQSP rotation angles from :func:`gqsp_phases_inlfft`.
    z : array_like (complex)
        Evaluation points (typically on the unit circle ``e^{i t}``).
    convention : {'nlft', 'motlagh_wiebe'}, default 'nlft'
        If ``'nlft'``, target polynomial is ``U[0, 1]``; if
        ``'motlagh_wiebe'``, applies the trailing ``[[0, -1], [1, 0]]``
        gate so the target polynomial is ``U[0, 0]``.
    return_matrix : bool, default False
        If True, return full ``(len(z), 2, 2)`` unitary array instead of
        just the target polynomial entry.
    """
    _validate_gqsp_convention(convention)
    psi = np.asarray(psi, dtype=float)
    phi = np.asarray(phi, dtype=float)
    if len(psi) != len(phi) or len(psi) == 0:
        raise ValueError("psi and phi must be non-empty arrays of equal length.")
    z_arr = np.atleast_1d(np.asarray(z, dtype=complex))

    c0, s0 = np.cos(psi[0]), np.sin(psi[0])
    e0 = np.exp(1j * phi[0])
    u00 = np.full(z_arr.shape, c0, dtype=complex)
    u01 = np.full(z_arr.shape, e0 * s0, dtype=complex)
    u10 = np.full(z_arr.shape, -np.conj(e0) * s0, dtype=complex)
    u11 = np.full(z_arr.shape, c0, dtype=complex)

    for k in range(1, len(psi)):
        u00 = u00 * z_arr
        u10 = u10 * z_arr
        ck, sk = np.cos(psi[k]), np.sin(psi[k])
        ek = np.exp(1j * phi[k])
        cek = np.conj(ek)
        n00 = u00 * ck - u01 * (cek * sk)
        n01 = u00 * (ek * sk) + u01 * ck
        n10 = u10 * ck - u11 * (cek * sk)
        n11 = u10 * (ek * sk) + u11 * ck
        u00, u01, u10, u11 = n00, n01, n10, n11

    if convention == "motlagh_wiebe":
        # Right-multiply by S = [[0, -1], [1, 0]]
        u00, u01 = u01, -u00
        u10, u11 = u11, -u10

    if return_matrix:
        U = np.empty(z_arr.shape + (2, 2), dtype=complex)
        U[..., 0, 0] = u00
        U[..., 0, 1] = u01
        U[..., 1, 0] = u10
        U[..., 1, 1] = u11
        return U
    return u00 if convention == "motlagh_wiebe" else u01


def gqsp_hamiltonian_phases(
    tau, degree, scale=0.99, tol=1e-13, convention="nlft", return_info=False
):
    """Compute GQSP angles for direct complex evolution ``e^{-i tau cos(t)}``.

    Uses the Jacobi–Anger expansion truncated to harmonics ``k = -K..K``
    (``K = degree // 2``), shifted by ``z^K`` to form a degree-``degree``
    polynomial ``P(z) = effective_scale * z^K * exp(-i tau cos(t))``
    with ``z = e^{i t}``.

    Parameters
    ----------
    tau : float
        Hamiltonian simulation time.
    degree : int
        Even polynomial degree ``d = 2K`` (``degree >= 0``).
    scale : float, default 0.99
        Requested subnormalization factor in ``(0, 1)``.  Automatically
        lowered if truncation/Gibbs overshoot pushes ``scale * max|P| >= 0.999``.
    tol : float, default 1e-13
        Tail-norm tolerance passed to :func:`weiss_complementary`.
    convention : {'nlft', 'motlagh_wiebe'}, default 'nlft'
        GQSP entry convention.
    return_info : bool, default False
        If True, return ``(psi, phi, info)``.

    Returns
    -------
    psi, phi : ndarray (float), shape (degree+1,)
        GQSP angle sequences.
    (psi, phi, info) : tuple
        When ``return_info=True``.
    """
    if degree < 0 or degree % 2 != 0:
        raise ValueError(f"degree must be a non-negative even integer, got {degree}.")
    if not (0.0 < scale < 1.0):
        raise ValueError(f"scale must lie in (0, 1), got {scale}.")

    K = degree // 2
    ks = np.arange(-K, K + 1)
    raw_coeffs = ((-1j) ** ks) * jv(ks, tau)

    n_probe = 1 << (max(16 * (degree + 1), 256) - 1).bit_length()
    vals = np.fft.ifft(raw_coeffs, n=n_probe) * n_probe
    max_norm = float(np.max(np.abs(vals)))
    if max_norm == 0.0:
        eff_scale = float(scale)
    elif scale * max_norm >= 0.999:
        eff_scale = 0.99 / max_norm
    else:
        eff_scale = float(scale)

    poly_coeffs = eff_scale * raw_coeffs
    psi, phi, g_info = gqsp_phases_inlfft(
        poly_coeffs, tol=tol, convention=convention, return_info=True
    )
    info = {
        "effective_scale": eff_scale,
        "shift_k": K,
        "tau": float(tau),
        **g_info,
    }
    return (psi, phi, info) if return_info else (psi, phi)
