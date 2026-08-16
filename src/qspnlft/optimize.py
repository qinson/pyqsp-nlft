# -*- coding: utf-8 -*-
"""
L-BFGS second-order refinement of QSP phases — P3.

Converged from ``phase4_large_tau.py`` (loss pipeline) and
``qsp_nlft_optimization.py`` (optimization driver).  The loss is the
paper's MSE over Chebyshev nodes of the first kind

    x_j = cos((j+1/2) pi / N_x),  N_x = 100,

so the numbers are directly comparable to Tables I/II/III of
QSP_NLFT_v2.  Refinement from a Bessel/NLFT-guided start typically
converges in 4-5 L-BFGS iterations (vs 53-115 for first-order
methods from random starts).

QSP response convention (Ying 2022, Eq. 3):
    U(t, Phi) = e^{i phi0 Z} e^{itX} e^{i phi1 Z} ... e^{itX} e^{i phi_d Z}
    a(t) = Re(U_11(t))
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from .prony import qsp_response_ying

__all__ = [
    "cheb_nodes_first_kind",
    "target_hamiltonian",
    "qsp_response",
    "loss_function",
    "run_optimization",
    "optimize_phases",
]


def cheb_nodes_first_kind(nx):
    """Chebyshev nodes of the first kind: ``x_j = cos((j+0.5) pi / nx)``."""
    j = np.arange(nx)
    return np.cos((j + 0.5) * np.pi / nx)


def target_hamiltonian(tau, x):
    """Target ``a(x) = cos(tau sin(theta))``, ``theta = arccos(x)``."""
    theta = np.arccos(np.clip(x, -1, 1))
    return np.cos(tau * np.sin(theta))


def qsp_response(phi, x):
    """Real part of the QSP response ``Re(U_11(x))``."""
    return np.real(qsp_response_ying(phi, x))


def loss_function(phi, tau, x_pts):
    """MSE of the QSP response vs the Hamiltonian-simulation target."""
    return np.mean((qsp_response(phi, x_pts) - target_hamiltonian(tau, x_pts)) ** 2)


def run_optimization(tau, n, init_fn, n_trials=5, max_time=30.0, **kwargs):
    """Run L-BFGS refinement from an initialization function.

    Parameters
    ----------
    tau : float
        Simulation time parameter.
    n : int
        Number of phases.
    init_fn : callable or ndarray
        Either ``init_fn(n, trial) -> phi0`` (callable; called once per
        trial with the trial index) or a fixed phase array used directly.
    n_trials : int, default 5
        Number of independent trials; best loss is kept.
    max_time : float, default 30.0
        Wall-clock budget in seconds for the whole run.
    **kwargs
        Extra options passed to ``scipy.optimize.minimize`` (method
        ``L-BFGS-B``, ``maxiter=4000``, ``ftol=1e-15`` by default).

    Returns
    -------
    best_loss, best_phi, total_time : (float, ndarray, float)
    """
    x_pts = cheb_nodes_first_kind(100)
    best_loss, best_phi, total_time = float("inf"), None, 0.0
    for trial in range(n_trials):
        t0 = time.time()
        phi0 = init_fn(n, trial) if callable(init_fn) else init_fn
        res = minimize(
            loss_function,
            phi0,
            args=(tau, x_pts),
            method="L-BFGS-B",
            options={"maxiter": kwargs.get("maxiter", 4000),
                     "ftol": kwargs.get("ftol", 1e-15)},
        )
        total_time += time.time() - t0
        if res.fun < best_loss:
            best_loss, best_phi = res.fun, res.x
        if total_time > max_time:
            break
    return best_loss, best_phi, total_time


def optimize_phases(phi0, tau, maxiter=4000, ftol=1e-15, n_pts=100):
    """Single-run L-BFGS refinement with iteration/time statistics.

    Parameters
    ----------
    phi0 : array_like
        Initial phase sequence (e.g. from ``qspnlft.init.nlft_init``).
    tau : float
        Simulation time parameter.
    maxiter : int, default 4000
    ftol : float, default 1e-15
    n_pts : int, default 100
        Number of Chebyshev nodes for the loss.

    Returns
    -------
    result : dict
        ``{'phi': ndarray, 'loss': float, 'nit': int,
          'time_s': float, 'success': bool}``
    """
    x_pts = cheb_nodes_first_kind(n_pts)
    t0 = time.time()
    res = minimize(
        loss_function,
        np.asarray(phi0, dtype=float),
        args=(tau, x_pts),
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": ftol},
    )
    return {
        "phi": np.asarray(res.x),
        "loss": float(res.fun),
        "nit": int(getattr(res, "nit", 0)),
        "time_s": time.time() - t0,
        "success": bool(res.success),
    }
