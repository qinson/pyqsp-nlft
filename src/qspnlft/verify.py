# -*- coding: utf-8 -*-
"""
Verification utilities: unitarity and QSP-response error checks.

These wrap the raw checks in :mod:`qspnlft.prony` and :mod:`qspnlft.nlft`
into small convenience functions used by the test suite and by end users
who want to sanity-check a returned phase sequence.
"""

from __future__ import annotations

import numpy as np

from .nlft import verify_roundtrip
from .prony import (
    check_unitarity as _check_unitarity_laurent,
    qsp_response_ying,
    verify_phases as _verify_phases_prony,
)

__all__ = [
    "verify_roundtrip",
    "check_unitarity",
    "verify_qsp_phases",
]


def check_unitarity(phi, n_pts=1024, tau=None, d=None, parity="even", scale=1.0):
    """Unitarity check of a QSP phase sequence.

    Computes ``max_t | |U_00(t)|^2 + |U_01(t)|^2 - 1 |`` over a fine grid,
    i.e. how unitary the implemented QSP circuit is for the given phases.
    (Also exported is the Laurent-coefficient unitarity check from the
    Prony pipeline; this function operates directly on phases.)
    """
    t = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
    U00 = np.zeros(n_pts, dtype=complex)
    U01 = np.zeros(n_pts, dtype=complex)
    # Build the QSP unitary as in qsp_response_ying but keep both columns
    U = np.zeros((2, 2, n_pts), dtype=complex)
    U[0, 0] = np.exp(1j * phi[0])
    U[1, 1] = np.exp(-1j * phi[0])
    for k in range(1, len(phi)):
        W = np.zeros((2, 2, n_pts), dtype=complex)
        W[0, 0] = np.cos(t)
        W[1, 1] = np.cos(t)
        W[0, 1] = 1j * np.sin(t)
        W[1, 0] = 1j * np.sin(t)
        U = np.einsum("ab...,bc...->ac...", U, W)
        R = np.zeros((2, 2, n_pts), dtype=complex)
        R[0, 0] = np.exp(1j * phi[k])
        R[1, 1] = np.exp(-1j * phi[k])
        U = np.einsum("ab...,bc...->ac...", U, R)
    # U is unitary iff |U00|^2+|U01|^2 == 1 (column norm) for all t
    return np.max(np.abs(np.abs(U[0, 0]) ** 2 + np.abs(U[0, 1]) ** 2 - 1))


def verify_qsp_phases(phi, tau, d, parity="even", n_pts=400, scale=1.0):
    """Max-abs error of ``Re(U_11)`` vs the Hamiltonian-simulation target.

    Returns ``(err, response, target)``.
    """
    return _verify_phases_prony(phi, tau, d, parity, n_pts=n_pts, scale=scale)
