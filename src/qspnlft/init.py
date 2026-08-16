# -*- coding: utf-8 -*-
"""
Bessel-guided initialization of QSP phase sequences — P2.

Converged from ``phase4_large_tau.py`` (functions ``nlft_init`` and
``nlft_init_normalized``), which implement the paper's key idea:
for Hamiltonian simulation ``exp(-i tau sin theta)`` the NLFT
coefficients are asymptotically ``gamma_k ~ J_k(tau)``, so

    phi_k = 2 arctan(gamma_k),   gamma_k = J_k(tau)

provides a deterministic, high-quality starting point for L-BFGS
refinement — replacing 5 random restarts by a single deterministic
initialization (measured 2.7–15.4x wall-clock speedup in the paper).

Reference: QSP_NLFT_v2 paper, Section on NLFT-guided initialization.
"""

from __future__ import annotations

import numpy as np
from scipy.special import jv

__all__ = ["nlft_init", "nlft_init_normalized", "random_init"]


def nlft_init(tau, n):
    """Bessel (naive) initialization: ``phi_k = 2 arctan(J_k(tau))``.

    Parameters
    ----------
    tau : float
        Simulation time parameter of ``exp(-i tau sin theta)``.
    n : int
        Number of phases (QSP queries).  **This is ``d`` — the polynomial
        degree — NOT ``N = d + 1``.**  The phase sequence returned has
        length ``n = d``, i.e. ``phi_0..phi_{d-1}`` (paper Table II/III
        and ``experiment_B`` use the same ``n = d`` convention; the
        paper's ``N`` in ``N = d+1`` counts circuit layers, which differs
        by 1).  Do not confuse with ``find_phases(degree=...)``, where
        ``degree`` is the Prony polynomial degree and the returned Prony
        sequence has length ``degree + 1`` (``degree`` itself is the
        number of phases for ``method='bessel_lbfgs'`` — see the API
        notes in ``qspnlft/__init__.py``).

    Returns
    -------
    phi : ndarray (float), shape (n,)
        Phase sequence ``phi_0..phi_{n-1}``.
    """
    k = np.arange(1, n + 1)
    return 2 * np.arctan(jv(k, tau))


def nlft_init_normalized(tau, n, scale=3.0):
    """Bessel normalized initialization: rescale ``J_k(tau)`` to fit the
    unit-disk requirement of the NLFT coefficients before arctan mapping.

    ``gamma_k = J_k(tau) / (scale * max_k |J_k(tau)|)``, then
    ``phi_k = 2 arctan(gamma_k)``.  The normalization repairs the naive
    variant for large ``tau`` (tau >= 5) where raw Bessel magnitudes can
    exceed 1 and degrade small-``n`` performance.

    Parameters
    ----------
    tau : float
        Simulation time parameter.
    n : int
        Number of phases.
    scale : float, default 3.0
        Safety factor: keep ``|gamma_k| <= 1/scale`` so the arctan mapping
        stays well inside the unit disk.

    Returns
    -------
    phi : ndarray (float), shape (n,)
    """
    k = np.arange(1, n + 1)
    gamma = jv(k, tau)
    max_g = np.max(np.abs(gamma))
    if max_g > 1e-10:
        gamma = gamma / (scale * max_g)
    return 2 * np.arctan(gamma)


def random_init(n, seed=42):
    """Uniform random phases in ``[-pi, pi]`` (baseline for benchmarks)."""
    return np.random.default_rng(seed).uniform(-np.pi, np.pi, n)
