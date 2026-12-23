# -*- coding: utf-8 -*-
"""
Benchmark: finite-difference vs exact adjoint L-BFGS-B in ``qspnlft.optimize``,
and reduced-dimension symmetric QSP optimization (``optimize_symmetric_phases``).

Run from the repository root:
    python3 benchmarks/bench_optimize_adjoint.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

from qspnlft import (
    nlft_init,
    optimize_phases,
    optimize_symmetric_phases,
    target_hamiltonian_cos,
    verify_qsp_response,
)


def main():
    print("## 1. optimize_phases: Finite-Diff vs Exact Adjoint L-BFGS-B\n")
    print("| tau | n | FD ms | FD nit | FD loss | Adjoint ms | Adjoint nit | Adjoint loss | Speedup |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tau, n in [(0.5, 8), (5.0, 20), (8.0, 32), (10.0, 48)]:
        phi0 = nlft_init(tau, n)
        r_fd = optimize_phases(phi0, tau, use_grad=False)
        r_ad = optimize_phases(phi0, tau, use_grad=True)
        fd_ms = r_fd["time_s"] * 1000.0
        ad_ms = r_ad["time_s"] * 1000.0
        speedup = fd_ms / ad_ms if ad_ms > 0 else float("inf")
        print(
            f"| {tau:.1f} | {n} | {fd_ms:.2f} | {r_fd['nit']} | {r_fd['loss']:.3e} | "
            f"{ad_ms:.2f} | {r_ad['nit']} | {r_ad['loss']:.3e} | {speedup:.1f}x |"
        )

    print("\n## 2. optimize_symmetric_phases (half parameters + linearized NLFT init)\n")
    print("| Target | d | params | ms | nit | max_err |")
    print("|---|---:|---:|---:|---:|---:|")
    for label, tau, d in [
        ("cos(4x)", 4.0, 24),
        ("cos(10x)", 10.0, 40),
        ("cos(20x)", 20.0, 64),
        ("cos(40x)", 40.0, 128),
    ]:
        res = optimize_symmetric_phases("hamiltonian", degree=d, tau=tau)
        err, _, _ = verify_qsp_response(
            res["phi"],
            lambda x, t=tau: target_hamiltonian_cos(t, x, "even"),
            n_pts=400,
            scale=res["scale"],
        )
        print(
            f"| {label} | {d} | {d // 2 + 1} | {res['time_s'] * 1000.0:.2f} | "
            f"{res['nit']} | {err:.2e} |"
        )


if __name__ == "__main__":
    main()
