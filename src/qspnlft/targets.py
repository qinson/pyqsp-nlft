# -*- coding: utf-8 -*-
"""
Target function library for QSP phase finding.

The current release ships the Hamiltonian-simulation family
``exp(-i tau sin theta)`` (equivalently ``cos(tau sin theta)`` /
``sin(tau sin theta)`` in the QSP response), which is the target family
covered by the QSP_NLFT_v2 paper:

  - ``target_hamiltonian(tau, x)``: ``cos(tau sin theta)``,
    ``theta = arccos(x)``  (used by the L-BFGS loss)
  - ``target_cheb(tau, d, parity)``: cos-basis Chebyshev coefficients
    of ``cos(tau cos theta)`` (even parity) / ``sin(tau cos theta)``
    (odd parity)  (used by the Prony pipeline)

General QSP / QSVT / arbitrary real-polynomial targets are planned for a
later stage (the generic coefficient-input layer); the module structure
is designed so new families plug in as ``(coeffs, evaluator)`` pairs.
"""

from __future__ import annotations

import numpy as np

from .optimize import cheb_nodes_first_kind, target_hamiltonian
from .prony import target_cheb

__all__ = [
    "target_hamiltonian",
    "target_cheb",
    "cheb_nodes_first_kind",
    "TARGETS",
]

TARGETS = {
    "hamiltonian": {
        "description": "cos(tau*sin(theta)) — Hamiltonian simulation response",
        "evaluate": target_hamiltonian,
    },
    "hamiltonian_cheb": {
        "description": "cos-basis coefficients of cos(tau*cos(t)) [even] / sin(tau*cos(t)) [odd]",
        "coeffs": target_cheb,
    },
}
