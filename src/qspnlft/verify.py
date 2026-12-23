# -*- coding: utf-8 -*-
"""
Verification utilities: unitarity and QSP/GQSP response error checks.

These wrap the raw checks in :mod:`qspnlft.prony`, :mod:`qspnlft.nlft`,
and :mod:`qspnlft.inlfft` into convenience functions used by the test
suite and by end users who want to sanity-check a returned phase
sequence.
"""

from __future__ import annotations

import numpy as np

from .inlfft import gqsp_response, qsp_response_fast
from .nlft import verify_roundtrip
from .prony import (
    cheb_eval,
    check_unitarity as _check_unitarity_laurent,  # noqa: F401
    qsp_response_ying,  # noqa: F401
    verify_phases as _verify_phases_prony,
)

__all__ = [
    "verify_roundtrip",
    "check_unitarity",
    "verify_qsp_phases",
    "verify_qsp_response",
    "verify_gqsp_response",
]


def check_unitarity(phi, n_pts=1024, tau=None, d=None, parity="even", scale=1.0):
    """Unitarity check of a QSP phase sequence.

    Computes ``max_t | |U_00(t)|^2 + |U_01(t)|^2 - 1 |`` over a fine grid,
    i.e. how unitary the implemented QSP circuit is for the given phases.
    (Also available in :mod:`qspnlft.prony` is the Laurent-coefficient
    unitarity check; this function operates directly on phases.)
    """
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 1 or len(phi) == 0:
        raise ValueError("phi must be a non-empty 1-D array.")
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    ct = np.cos(t)
    ist = 1j * np.sin(t)
    u00 = np.full(n_pts, np.exp(1j * phi[0]), dtype=complex)
    u01 = np.zeros(n_pts, dtype=complex)
    for k in range(1, len(phi)):
        w00 = u00 * ct + u01 * ist
        w01 = u00 * ist + u01 * ct
        ep = np.exp(1j * phi[k])
        u00 = w00 * ep
        u01 = w01 * np.conj(ep)
    return float(np.max(np.abs(np.abs(u00) ** 2 + np.abs(u01) ** 2 - 1.0)))


def verify_qsp_phases(phi, tau, d, parity="even", n_pts=400, scale=1.0):
    """Max-abs error of ``Re(U_11)`` vs the Hamiltonian-simulation target.

    Returns ``(err, response, target)``.
    """
    return _verify_phases_prony(phi, tau, d, parity, n_pts=n_pts, scale=scale)


def verify_qsp_response(phi, target, n_pts=400, scale=1.0, domain=None):
    """Max-abs error of ``Re(U_11(arccos x))`` vs a general QSP/QSVT target.

    Parameters
    ----------
    phi : array_like (float)
        QSP phase sequence in the ``W_t`` convention.
    target : callable or 1-D array_like
        Either a real callable ``f(x)`` or real Chebyshev coefficients
        ``c_0..c_d``.
    n_pts : int, default 400
        Number of evaluation points.
    scale : float, default 1.0
        Subnormalization divisor (compares against ``target / scale``).
    domain : tuple(float, float) or None, default None
        If None, evaluates on ``t in [-pi, pi]`` (``x = cos(t)``).
        If ``(x_min, x_max)`` with ``-1 <= x_min < x_max <= 1``,
        evaluates on ``np.linspace(x_min, x_max, n_pts)``.

    Returns
    -------
    err : float
    response : ndarray (float)
    target_vals : ndarray (float)
    """
    if domain is None:
        t = np.linspace(-np.pi, np.pi, n_pts)
        x = np.cos(t)
    else:
        x_min, x_max = domain
        if not (-1.0 <= x_min < x_max <= 1.0):
            raise ValueError(
                f"domain must satisfy -1 <= x_min < x_max <= 1, got {domain!r}."
            )
        x = np.linspace(x_min, x_max, n_pts)
        t = np.arccos(np.clip(x, -1.0, 1.0))

    resp = qsp_response_fast(phi, t).real
    if callable(target):
        target_vals = np.broadcast_to(
            np.asarray(target(x), dtype=float), x.shape
        ) / float(scale)
    else:
        c = np.asarray(target, dtype=float)
        target_vals = cheb_eval(c, x) / float(scale)
    err = float(np.max(np.abs(resp - target_vals)))
    return err, resp, target_vals


def verify_gqsp_response(
    psi,
    phi,
    target,
    n_pts=400,
    scale=1.0,
    shift_k=0,
    convention="nlft",
    domain="interval",
):
    """Max-abs error of a GQSP circuit response vs a target on ``|z|=1``.

    Parameters
    ----------
    psi, phi : array_like (float)
        GQSP rotation angles.
    target : callable or 1-D array_like
        Either a callable (``f(x)`` for ``domain='interval'``, ``f(z)`` for
        ``domain='unit_circle'``) or polynomial coefficients ``c_0..c_d``.
    n_pts : int, default 400
        Number of evaluation points on ``[0, 2*pi)``.
    scale : float, default 1.0
        Subnormalization divisor (compares against ``target / scale``).
    shift_k : int, default 0
        Phase shift exponent ``z^shift_k`` applied to callable targets.
    convention : {'nlft', 'motlagh_wiebe'}, default 'nlft'
        GQSP entry convention.
    domain : {'interval', 'unit_circle'}, default 'interval'
        Domain for callable targets.

    Returns
    -------
    err : float
    response : ndarray (complex)
    target_vals : ndarray (complex)
    """
    if domain not in ("interval", "unit_circle"):
        raise ValueError(
            f"domain must be 'interval' or 'unit_circle', got {domain!r}."
        )
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    z = np.exp(1j * t)
    resp = gqsp_response(psi, phi, z, convention=convention)
    if callable(target):
        if domain == "interval":
            raw = np.broadcast_to(
                np.asarray(target(np.cos(t)), dtype=complex), z.shape
            )
        else:
            raw = np.broadcast_to(np.asarray(target(z), dtype=complex), z.shape)
        target_vals = (z ** int(shift_k)) * raw / float(scale)
    else:
        c = np.asarray(target, dtype=complex)
        target_vals = np.polyval(c[::-1], z) / float(scale)
    err = float(np.max(np.abs(resp - target_vals)))
    return err, resp, target_vals
