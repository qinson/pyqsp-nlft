# -*- coding: utf-8 -*-
"""
Benchmark: Prony (Ying 2022) vs Weiss FFT + INLFFT (QSP) vs GQSP.

Run from the repository root:
    python3 benchmarks/bench_inlfft_vs_prony.py
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

from qspnlft import (
    find_phases,
    gqsp_hamiltonian_phases,
    gqsp_response,
    qsp_response_fast,
)


def _tau_for_degree(d: int) -> float:
    mapping = {
        16: 1.0,
        64: 10.0,
        96: 15.0,
        128: 25.0,
        176: 40.0,
        256: 60.0,
        512: 150.0,
        1024: 350.0,
        2048: 750.0,
        4096: 1500.0,
    }
    return mapping.get(d, max(1.0, 0.35 * d))


def main():
    degrees = [16, 64, 96, 128, 176, 256, 512, 1024, 2048, 4096]
    t_qsp = np.linspace(-np.pi, np.pi, 400)
    t_gqsp = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    z_gqsp = np.exp(1j * t_gqsp)

    print("| d | tau | Prony scale | Prony ms | Prony err | INLFFT scale | INLFFT ms | INLFFT err | GQSP scale | GQSP ms | GQSP err |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for d in degrees:
        tau = _tau_for_degree(d)

        # Prony (plain SVD collapses at d >= 176 and scales O(d^3))
        if d <= 256:
            t0 = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                phi_p, info_p = find_phases(
                    "hamiltonian", degree=d, method="prony", tau=tau,
                    parity="even", return_info=True,
                )
            p_ms = (time.perf_counter() - t0) * 1000.0
            p_scale = info_p["scale"]
            p_err = float(
                np.max(
                    np.abs(
                        qsp_response_fast(phi_p, t_qsp).real
                        - np.cos(tau * np.cos(t_qsp)) / p_scale
                    )
                )
            )
            p_cells = f"{p_scale:.2f} | {p_ms:.2f} | {p_err:.2e}"
        else:
            p_cells = "— | — | skipped (O(d³)/collapses)"

        # Symmetric QSP via Weiss FFT + INLFFT
        t0 = time.perf_counter()
        phi_i, info_i = find_phases(
            "hamiltonian", degree=d, method="inlfft", tau=tau,
            parity="even", return_info=True,
        )
        i_ms = (time.perf_counter() - t0) * 1000.0
        i_scale = info_i["scale"]
        i_err = float(
            np.max(
                np.abs(
                    qsp_response_fast(phi_i, t_qsp).real
                    - np.cos(tau * np.cos(t_qsp)) / i_scale
                )
            )
        )

        # GQSP direct complex e^{-i tau cos(t)} via Weiss FFT + complex INLFFT
        t0 = time.perf_counter()
        psi_g, phi_g, info_g = gqsp_hamiltonian_phases(
            tau, d, scale=0.99, return_info=True
        )
        g_ms = (time.perf_counter() - t0) * 1000.0
        g_scale = info_g["effective_scale"]
        K = info_g["shift_k"]
        g_err = float(
            np.max(
                np.abs(
                    gqsp_response(psi_g, phi_g, z_gqsp, convention="nlft")
                    - g_scale * (z_gqsp ** K) * np.exp(-1j * tau * np.cos(t_gqsp))
                )
            )
        )

        print(
            f"| {d} | {tau:.1f} | {p_cells} | "
            f"{i_scale:.2f} | {i_ms:.2f} | {i_err:.2e} | "
            f"{g_scale:.2f} | {g_ms:.2f} | {g_err:.2e} |"
        )


if __name__ == "__main__":
    main()
