# -*- coding: utf-8 -*-
"""
pyqsp-nlft — QSP phase solving engine.

Unified public API::

    from qspnlft import find_phases

    phi = find_phases("hamiltonian", degree=8, method="prony", tau=0.5)
    phi = find_phases("hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5)

Four pipelines (per the QSP_NLFT_v2 paper):

  P1  ``qspnlft.nlft``     — SU(2) NLFT forward/inverse transform
  P2  ``qspnlft.init``     — Bessel-guided initialization (naive + normalized)
  P3  ``qspnlft.optimize`` — L-BFGS second-order refinement (+ stats)
  P4  ``qspnlft.prony``    — Prony direct factorization (Ying 2022, + regsvd fallback)
"""

from __future__ import annotations

import numpy as np

from . import nlft, init, optimize, prony, targets, verify  # noqa: F401
from .nlft import (
    nlft_forward,
    inverse_nlft,
    verify_roundtrip,
    _phase_locked,
    _est_roundtrip_error,
)
from .init import nlft_init, nlft_init_normalized, random_init
from .optimize import (
    cheb_nodes_first_kind,
    target_hamiltonian,
    qsp_response,
    loss_function,
    run_optimization,
    optimize_phases,
)
from .prony import (
    qsp_response_ying,
    target_cheb,
    make_b_coeffs,
    fourier_coeffs_g,
    prony_charpoly,
    prony_charpoly_reg,
    build_pr,
    layer_stripping_ying,
    ying2022_phases,
    check_unitarity as _check_unitarity_laurent,
    verify_phases,
)
from .verify import verify_qsp_phases

__version__ = "0.2.1"

__all__ = [
    "find_phases",
    # P1
    "nlft_forward",
    "inverse_nlft",
    "verify_roundtrip",
    "_phase_locked",
    "_est_roundtrip_error",
    # P2
    "nlft_init",
    "nlft_init_normalized",
    "random_init",
    # P3
    "cheb_nodes_first_kind",
    "target_hamiltonian",
    "qsp_response",
    "loss_function",
    "run_optimization",
    "optimize_phases",
    # P4
    "qsp_response_ying",
    "target_cheb",
    "make_b_coeffs",
    "fourier_coeffs_g",
    "prony_charpoly",
    "prony_charpoly_reg",
    "build_pr",
    "layer_stripping_ying",
    "ying2022_phases",
    "verify_phases",
    "verify_qsp_phases",
    "__version__",
]


def find_phases(target="hamiltonian", degree=8, method="prony", tau=None, **kwargs):
    """Find QSP phases approximating the target function.

    Parameters
    ----------
    target : str, default 'hamiltonian'
        Target family.  Currently only ``'hamiltonian'`` is implemented
        (``a(x) = cos(tau sin theta)``, the QSP_NLFT_v2 paper family).
    degree : int, default 8
        Polynomial degree ``d``.  For Prony, ``degree`` must satisfy the
        parity constraint (``d % 2 == 0`` for even parity, ``d % 2 == 1``
        for odd parity) and be within the numerically stable regime
        (``d <= 96`` machine precision; ``d >= 176`` collapses without
        regularization).

        .. note:: Length semantics — do not confuse with ``nlft_init``.
           ``degree`` is the *degree* ``d``; the returned phase sequence
           has length ``degree + 1`` (``phi_0..phi_d``, ``d + 1`` circuit
           layers).  ``qspnlft.init.nlft_init(tau, n)`` instead takes
           ``n = d`` (the number of phases) and returns length ``n``
           (paper Table II/III convention ``n = d``, i.e. ``N = d + 1``
           layers in the paper's notation).  So
           ``find_phases(degree=8, method='prony')`` returns 9 phases,
           while ``nlft_init(tau, 8)`` returns 8; for
           ``method='bessel_lbfgs'`` the degree is used directly as the
           number of phases and the result has length ``degree``.
    method : {'prony', 'bessel_lbfgs'}, default 'prony'
        ``'prony'``        — Ying2022 direct factorization (P4), with
                             optional ``eps`` regularization fallback.
        ``'bessel_lbfgs'`` — Bessel/NLFT-guided init (P2) + L-BFGS
                             refinement (P3).
    tau : float or None, default None
        Hamiltonian simulation time.  Required (a ``ValueError`` is
        raised if omitted).  ``tau = t * ||H||`` for simulating
        ``e^{-iHt}`` with normalized ``H``.
    **kwargs
        Prony:   ``parity`` ('even'|'odd', default 'even'), ``seed``
                 (default 42), ``scale`` (manual target scale; default
                 None -> auto ``max(1, ||a||_inf/0.30)`` so the Prony
                 denominator ``1-a^2-b^2`` stays bounded — see Notes),
                 ``eps`` (regularization for large d).
        Bessel:  ``normalized`` (bool, default False — use
                 ``nlft_init_normalized``), ``maxiter``, ``ftol``.
    return_info : bool, default False
        If True, return ``(phi, info)`` where ``info`` contains the
        ``'scale'`` (for Prony), ``'parity'`` and any extra diagnostics.

    Returns
    -------
    phi : ndarray (float)
        Phase sequence ``{phi_0..phi_d}`` (length ``degree+1``), suitable
        for the QSP circuit ``RZ(phi0) W RZ(phi1) ... W RZ(phid)``.
    (phi, info) : tuple
        When ``return_info=True``.

    Notes
    -----
    For ``method='prony'``, the returned phases approximate the *scaled*
    target ``a(x)/scale`` with ``scale = max(1, ||a||_inf / 0.30)``
    (Ying 2022 stability condition ``||a||_inf <= 1/3``).  Use
    ``return_info=True`` to retrieve the scale.  For
    ``method='bessel_lbfgs'`` the phases approximate the full target
    ``cos(tau sin theta)`` directly (no scaling).

    Raises
    ------
    ValueError
        On unknown target/method, missing ``tau``, or parity mismatch.
    """
    if target != "hamiltonian":
        raise ValueError(
            f"Unknown target {target!r}; only 'hamiltonian' is implemented "
            "in this release."
        )
    if tau is None:
        raise ValueError("tau is required for the 'hamiltonian' target.")
    if degree < 1:
        raise ValueError("degree must be >= 1.")

    return_info = kwargs.pop("return_info", False)
    if method == "prony":
        phi, info = _find_phases_prony(tau, degree, **kwargs)
    elif method == "bessel_lbfgs":
        phi, info = _find_phases_bessel_lbfgs(tau, degree, **kwargs)
    else:
        raise ValueError(
            f"Unknown method {method!r}; choose 'prony' or 'bessel_lbfgs'."
        )
    if return_info:
        return phi, info
    return phi


def _find_phases_prony(tau, degree, parity="even", seed=42, scale=None, eps=None):
    d = degree
    if (parity == "odd") != (d % 2 == 1):
        raise ValueError(
            f"parity={parity} requires degree {'odd' if parity == 'odd' else 'even'} "
            f"(got d={d})."
        )
    ca = target_cheb(tau, d, parity)
    if scale is None:
        # paper: ||a||_inf, ||b||_inf <= 1/3 for stability of 1-a^2-b^2
        t_eval = np.linspace(0, 2 * np.pi, 2000)
        a_norm = np.max(np.abs(prony.eval_target(ca, t_eval, parity)))
        scale = max(1.0, a_norm / 0.30)
    ca_scaled = ca / scale
    phi, info = ying2022_phases(ca_scaled, d, seed=seed, parity=parity, eps=eps)
    return np.asarray(phi, dtype=float), {"scale": float(scale), "parity": parity}


def _find_phases_bessel_lbfgs(tau, degree, normalized=False, maxiter=4000, ftol=1e-15):
    if normalized:
        phi0 = nlft_init_normalized(tau, degree)
    else:
        phi0 = nlft_init(tau, degree)
    res = optimize_phases(phi0, tau, maxiter=maxiter, ftol=ftol)
    return np.asarray(res["phi"], dtype=float), {"loss": res["loss"], "nit": res["nit"]}
