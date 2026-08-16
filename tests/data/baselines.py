# -*- coding: utf-8 -*-
"""
Paper baseline registry for pyqsp-nlft regression tests.

Each entry encodes: which paper table/figure, which module/function
produces the number, and the tolerance to use when comparing.

Tolerance design philosophy:
  TOL_MACHINE  = 1e-12   # real gamma / Bessel NLFT roundtrip, Prony d≤96
  TOL_ROUNDTRIP= 1e-14   # NLFT forward-inverse pair (tight machine precision)
  TOL_PAPER    = 1e-8    # Prony accuracy at d≤12 (paper Table III)
  TOL_SPEEDUP  = 0.30    # wall-clock speedup: environment-sensitive, ±30%
  TOL_LOSS     = 0.10    # relative loss: optimization-specific, ±10%
  TOL_LARGE_D  = 0.50    # Prony d≥128 degradation: allow ±50% of reported error
  TOL_DEGEN    = 0.50    # large-d regime (d≥176): expect O(1) error, check sign
  TOL_GD_ITER  = 20      # absolute: iterations to converge, ±20
  TOL_TIME     = 0.30    # wall-clock time, ±30% (environment-sensitive)

Each baseline record:
{
  "id":         str,   # unique test identifier
  "paper_ref":  str,   # e.g. "Table III, τ=0.5, d=8, even"
  "module":     str,   # qspnlft module name (nlft/init/optimize/prony)
  "function":   str,   # function that produces this number
  "call":       dict,  # kwargs -> expected return field
  "field":      str,   # which field of the result to check
  "value":      float, # paper-reported reference value
  "tolerance":  float, # allowed absolute deviation
  "rel_tol":    bool,  # if True, tolerance is relative (|actual-value|/value)
  "check":      str,   # comparison type: "approx"|"range"|"order"|"assert_degen"
  "note":       str,   # why this tolerance was chosen
}
"""

from __future__ import annotations

import json
import os
import warnings

DATA_DIR = os.path.join(os.path.dirname(__file__))

# Load all paper JSON data
def _load(name: str):
    with open(os.path.join(DATA_DIR, name)) as f:
        return json.load(f)

PAPER_JSON = {
    "convergence":  _load("data_convergence.json"),
    "large_tau":    _load("data_large_tau.json"),
    "no_finetune":  _load("data_no_finetune.json"),
    "speedup":      _load("data_speedup.json"),
    "phase4_lt":    _load("phase4_large_tau_results.json"),
    "phase5_expt":  _load("phase5_expt_results.json"),
    "phase5_pronyd":_load("phase5_pronyd_data.json"),
    "phase5_pronyd_odd": _load("phase5_pronyd_odd.json"),
    "phase5_regsvd":_load("phase5_regsvd_results.json"),
}

# ─── Tolerance constants ────────────────────────────────────────────────────
TOL_MACHINE  = 1e-12
TOL_ROUNDTRIP= 1e-14
TOL_PAPER    = 1e-8
TOL_SPEEDUP  = 0.30
TOL_LOSS     = 0.10
TOL_LARGE_D  = 0.50
TOL_DEGEN    = 0.50
TOL_GD_ITER  = 20
TOL_TIME     = 0.30

# ─── Baseline records ───────────────────────────────────────────────────────
BASELINES: list[dict] = []

# ── P1: NLFT roundtrip (Section 3i, paper text: "4.3e-19 for τ=0.5, N=8")
# Source: phase2_p0.py already tests this; we record the paper fact here.
BASELINES.extend([
    {
        "id": "p1_tab3i_roundtrip_tau05_N8",
        "paper_ref": "paper text §3i: max_k|γ_k - γ̃_k| = 4.3×10⁻¹⁹ (τ=0.5, N=8)",
        "module": "nlft",
        "function": "verify_roundtrip",
        "call": {"gamma": None, "return_info": True},  # gamma filled per test
        "field": "err",
        "value": 4.3e-19,
        "tolerance": 1e-18,
        "rel_tol": False,
        "check": "approx",
        "note": "Paper explicitly reports 4.3e-19 for τ=0.5, N=8. Tight tolerance since this is a single hard-coded assertion in the paper text."
    },
    {
        "id": "p1_roundtrip_bessel_tau05_n16",
        "paper_ref": "Phase 2 regression: τ=0.5, n=16 Bessel NLFT roundtrip",
        "module": "nlft",
        "function": "verify_roundtrip",
        "call": {"gamma": None, "return_info": True},
        "field": "err",
        "value": 1e-14,
        "tolerance": 1e-14,
        "rel_tol": False,
        "check": "approx",
        "note": "Phase 2 regression: τ=0.5 n=16 should be machine precision (~1e-16). Using 1e-14 as safe upper bound."
    },
    {
        "id": "p1_roundtrip_bessel_tau05_n24",
        "paper_ref": "Phase 2 regression: τ=0.5, n=24 Bessel NLFT roundtrip",
        "module": "nlft",
        "function": "verify_roundtrip",
        "call": {"gamma": None, "return_info": True},
        "field": "err",
        "value": 1e-14,
        "tolerance": 1e-14,
        "rel_tol": False,
        "check": "approx",
        "note": "Phase 2 regression: τ=0.5 n=24 should be machine precision (~1e-19). Using 1e-14 as safe upper bound."
    },
])

# ── P2: Bessel initialization — data_large_tau.json
# paper_table: Table III / Table large4 (τ=8,10 init speedup)
for row in PAPER_JSON["large_tau"]:
    tau = row["tau"]
    BASELINES.extend([
        {
            "id": f"p2_bessel_tau{tau}_loss_match",
            "paper_ref": f"data_large_tau.json: τ={tau}, N=20, nlft_loss={row['nlft_error']:.3e}",
            "module": "init",
            "function": "nlft_init",
            "call": {"tau": tau, "n": 20},
            "field": "phi",
            "value": None,  # check indirectly via optimization
            "tolerance": TOL_LOSS,
            "rel_tol": True,
            "check": "loss_match",
            "note": f"nlft_loss from data_large_tau.json: {row['nlft_error']:.3e}. Relative tolerance {TOL_LOSS*100}%"
        },
    ])

# ── P2: data_no_finetune.json — pure Bessel error vs optimized error
# Note: error_pure in data_no_finetune is inflated by qsp_simulation.py BUG
# (A_tgt used twice in line 119:  np.mean((A_qsp-A_tgt)**2) + np.mean((C_qsp-A_tgt)**2))
# error_optimized is correct (compute_error uses both A and C properly).
# See test_paper_baselines.py audit notes for full analysis.
for tau_str, tau_data in PAPER_JSON["no_finetune"].items():
    for i, N in enumerate(tau_data["N"]):
        opt_err = tau_data["error_optimized"][i]
        BASELINES.append({
            "id": f"p2_notune_optimized_tau{tau_str}_N{N}",
            "paper_ref": f"data_no_finetune.json τ={tau_str}, N={N}, optimized error={opt_err:.3e}",
            "module": "init",
            "function": "nlft_init",
            "call": {"tau": float(tau_str), "n": N},
            "field": "phi",
            "value": None,
            "tolerance": TOL_LOSS,
            "rel_tol": True,
            "check": "loss_match",
            "note": f"error_optimized from data_no_finetune.json: {opt_err:.3e}. BUG: error_pure is inflated by qsp_simulation.py A_tgt copy-paste bug — NOT used in tests."
        })

# ── P2: data_speedup.json — speedup values (single-seed, environment-specific)
for row in PAPER_JSON["speedup"]:
    N = row["N"]
    sp = row["speedup"]
    BASELINES.append({
        "id": f"p2_speedup_tau05_N{N}",
        "paper_ref": f"data_speedup.json τ=0.5, N={N}, speedup={sp:.2f}×",
        "module": "init",
        "function": "nlft_init",
        "call": {"tau": 0.5, "n": N},
        "field": "phi",
        "value": sp,
        "tolerance": TOL_SPEEDUP,
        "rel_tol": True,
        "check": "speedup_range",
        "note": f"Speedup from data_speedup.json: {sp:.2f}×. ±{TOL_SPEEDUP*100}% tolerance for environment sensitivity."
    })

# ── P3: Table III (paper) — GD vs L-BFGS iterations
# Paper Table III: τ=0.5, N=4→115/5 iter; N=6→74/4; N=8→53/5
BASELINES.extend([
    {
        "id": "p3_tab3b_gd_iter_tau05_N4",
        "paper_ref": "Table III: τ=0.5, N=4, GD iter=115",
        "module": "optimize",
        "function": "run_optimization",
        "call": {"tau": 0.5, "n": 4, "init_fn": "random"},
        "field": "nit",
        "value": 115,
        "tolerance": TOL_GD_ITER,
        "rel_tol": False,
        "check": "approx",
        "note": "Table III GD iterations. ±20 absolute tolerance (environment-sensitive)."
    },
    {
        "id": "p3_tab3b_gd_iter_tau05_N6",
        "paper_ref": "Table III: τ=0.5, N=6, GD iter=74",
        "module": "optimize",
        "function": "run_optimization",
        "call": {"tau": 0.5, "n": 6, "init_fn": "random"},
        "field": "nit",
        "value": 74,
        "tolerance": TOL_GD_ITER,
        "rel_tol": False,
        "check": "approx",
        "note": "Table III GD iterations. ±20 absolute tolerance."
    },
    {
        "id": "p3_tab3b_gd_iter_tau05_N8",
        "paper_ref": "Table III: τ=0.5, N=8, GD iter=53",
        "module": "optimize",
        "function": "run_optimization",
        "call": {"tau": 0.5, "n": 8, "init_fn": "random"},
        "field": "nit",
        "value": 53,
        "tolerance": TOL_GD_ITER,
        "rel_tol": False,
        "check": "approx",
        "note": "Table III GD iterations. ±20 absolute tolerance."
    },
    {
        "id": "p3_tab3b_lbfgs_iter_tau05_N4",
        "paper_ref": "Table III: τ=0.5, N=4, L-BFGS iter=5",
        "module": "optimize",
        "function": "optimize_phases",
        "call": {"tau": 0.5, "n": 4, "init": "bessel"},
        "field": "nit",
        "value": 5,
        "tolerance": 10,
        "rel_tol": False,
        "check": "approx",
        "note": "Table III L-BFGS iterations. ±10 absolute tolerance (4-5 in paper)."
    },
    {
        "id": "p3_tab3b_lbfgs_iter_tau05_N6",
        "paper_ref": "Table III: τ=0.5, N=6, L-BFGS iter=4",
        "module": "optimize",
        "function": "optimize_phases",
        "call": {"tau": 0.5, "n": 6, "init": "bessel"},
        "field": "nit",
        "value": 4,
        "tolerance": 10,
        "rel_tol": False,
        "check": "approx",
        "note": "Table III L-BFGS iterations. ±10 absolute tolerance."
    },
    {
        "id": "p3_tab3b_lbfgs_iter_tau05_N8",
        "paper_ref": "Table III: τ=0.5, N=8, L-BFGS iter=5",
        "module": "optimize",
        "function": "optimize_phases",
        "call": {"tau": 0.5, "n": 8, "init": "bessel"},
        "field": "nit",
        "value": 5,
        "tolerance": 10,
        "rel_tol": False,
        "check": "approx",
        "note": "Table III L-BFGS iterations. ±10 absolute tolerance."
    },
])

# ── P4: Table V (paper) — Prony error/unitarity at specific d
# Paper Table V: τ=0.5, d=6/8/12 even; τ=0.5, d=7/9/13 odd; τ=1.0, d=12 even; τ=1.0, d=13 odd
PAPER_PRONY_TABLE = [
    # (tau, d, parity, paper_err, paper_uni)
    (0.5, 6,  "even", 2.3e-10, 2.7e-15),
    (0.5, 8,  "even", 1.6e-13, 3.0e-15),
    (0.5, 12, "even", 1.8e-15, 4.7e-15),
    (1.0, 12, "even", 1.9e-15, 4.2e-15),
    (0.5, 7,  "odd",  1.3e-11, 2.9e-15),
    (0.5, 9,  "odd",  8.3e-15, 4.9e-15),
    (0.5, 13, "odd",  3.8e-15, 5.1e-15),
    (1.0, 13, "odd",  3.9e-15, 5.3e-15),
]
for tau, d, parity, paper_err, paper_uni in PAPER_PRONY_TABLE:
    BASELINES.extend([
        {
            "id": f"p4_tabv_error_tau{tau}_d{d}_{parity}",
            "paper_ref": f"Table V: τ={tau}, d={d}, {parity}, error={paper_err:.1e}",
            "module": "prony",
            "function": "ying2022_phases",
            "call": {"tau": tau, "d": d, "parity": parity},
            "field": "err",
            "value": paper_err,
            "tolerance": max(paper_err * 10, 1e-13),
            "rel_tol": True,
            "check": "approx",
            "note": f"Table V error={paper_err:.1e}. 10× tolerance (environment-specific seed=42). d=6 is at boundary."
        },
        {
            "id": f"p4_tabv_uni_tau{tau}_d{d}_{parity}",
            "paper_ref": f"Table V: τ={tau}, d={d}, {parity}, unitarity={paper_uni:.1e}",
            "module": "prony",
            "function": "ying2022_phases",
            "call": {"tau": tau, "d": d, "parity": parity},
            "field": "unitarity",
            "value": paper_uni,
            "tolerance": max(paper_uni * 10, 1e-14),
            "rel_tol": True,
            "check": "approx",
            "note": f"Table V unitarity={paper_uni:.1e}. 10× tolerance."
        },
    ])

# ── P4: phase5_pronyd_data.json — Prony d=64..256 even
for row in PAPER_JSON["phase5_pronyd"]:
    tau, d, parity = row["tau"], row["d"], row["parity"]
    err, uni = row["error"], row["unitarity"]
    if d <= 96:
        check = "approx"
        tol = TOL_MACHINE
        note = f"Prony d={d}≤96: machine precision expected. Paper={err:.2e}"
    elif d <= 160:
        check = "approx"
        tol = max(err * 2, 1e-10)  # allow 2× variation
        note = f"Prony d={d} in degradation zone (128..160). Paper={err:.2e}"
    else:
        check = "assert_degen"  # d≥176: expect O(1) error
        tol = TOL_DEGEN
        note = f"Prony d={d}≥176 collapse zone. Paper={err:.2e}. Assert error > 0.1."
    BASELINES.append({
        "id": f"p4_pronyd_even_tau{tau}_d{d}",
        "paper_ref": f"phase5_pronyd_data.json τ={tau} d={d} even: err={err:.2e} uni={uni:.2e}",
        "module": "prony",
        "function": "ying2022_phases",
        "call": {"tau": tau, "d": d, "parity": "even"},
        "field": "err",
        "value": err,
        "tolerance": tol,
        "rel_tol": True,
        "check": check,
        "note": note,
    })

# ── P4: phase5_pronyd_odd.json — Prony d=65..257 odd
for row in PAPER_JSON["phase5_pronyd_odd"]:
    tau, d, parity = row["tau"], row["d"], row["parity"]
    err, uni = row["error"], row["unitarity"]
    if d <= 97:
        check = "approx"
        tol = TOL_MACHINE
        note = f"Prony d={d}≤97: machine precision expected. Paper={err:.2e}"
    elif d <= 161:
        check = "approx"
        tol = max(err * 2, 1e-10)
        note = f"Prony d={d} in degradation zone (129..161). Paper={err:.2e}"
    else:
        check = "assert_degen"
        tol = TOL_DEGEN
        note = f"Prony d={d}≥177 collapse zone. Paper={err:.2e}. Assert error > 0.1."
    BASELINES.append({
        "id": f"p4_pronyd_odd_tau{tau}_d{d}",
        "paper_ref": f"phase5_pronyd_odd.json τ={tau} d={d} odd: err={err:.2e} uni={uni:.2e}",
        "module": "prony",
        "function": "ying2022_phases",
        "call": {"tau": tau, "d": d, "parity": "odd"},
        "field": "err",
        "value": err,
        "tolerance": tol,
        "rel_tol": True,
        "check": check,
        "note": note,
    })

# ── P4: phase4_large_tau_results.json — Prony at τ=8,10 (even/odd)
for row in PAPER_JSON["phase4_lt"]["part2_prony"]:
    tau, d, parity = row["tau"], row["d"], row["parity"]
    err, uni = row["max_error"], row["unitarity"]
    if err < 1e-8:
        check = "approx"
        tol = max(err * 5, 1e-14)
        note = f"Prony τ={tau} d={d} {parity}: paper err={err:.2e}, 5× tolerance"
    else:
        check = "approx"
        tol = max(err * 2, 1e-7)
        note = f"Prony τ={tau} d={d} {parity}: paper err={err:.2e}, 2× tolerance"
    BASELINES.append({
        "id": f"p4_large_tau_prony_tau{tau}_d{d}_{parity}",
        "paper_ref": f"phase4_large_tau_results.json τ={tau} d={d} {parity}: err={err:.2e}",
        "module": "prony",
        "function": "ying2022_phases",
        "call": {"tau": tau, "d": d, "parity": parity},
        "field": "err",
        "value": err,
        "tolerance": tol,
        "rel_tol": True,
        "check": check,
        "note": note,
    })

# ── P4: phase5_regsvd_results.json — Regularized Prony at d=160,177,180,193
for row in PAPER_JSON["phase5_regsvd"]:
    parity, d, eps, err, uni = row["parity"], row["d"], row["eps"], row["err"], row["unitarity"]
    eps_str = str(eps) if eps is not None else "plain"
    BASELINES.append({
        "id": f"p4_regsvd_{parity}_d{d}_eps{eps_str}",
        "paper_ref": f"phase5_regsvd_results.json {parity} d={d} eps={eps_str}: err={err:.2e}",
        "module": "prony",
        "function": "ying2022_phases",
        "call": {"tau": 0.5, "d": d, "parity": parity, "eps": eps},
        "field": "err",
        "value": err,
        "tolerance": max(err * 2, 1e-3),
        "rel_tol": True,
        "check": "approx",
        "note": f"Regularized Prony {parity} d={d} eps={eps_str}: paper={err:.2e}. 2× tolerance for large-d regime."
    })

# ── P4: phase5_expt_results.json — Experiment A (DEPRECATED DATA — see PHASE3.1_REPORT.md)
# v0.2.1: experiment_A (d=128..256 all NaN) contradicts phase5_pronyd_*.json at the
# same (tau, d) points and is deprecated — NOT distributed with the release, NOT
# referenced by any test. The records below are kept purely as an archive/audit trail
# (the JSON mirror must stay byte-identical to NFT_papers/). p4_exptA_* records are
# never consumed by test_paper_baselines.py (which reads only PAPER_JSON['phase5_expt']['experiment_B']).
for row in PAPER_JSON["phase5_expt"]["experiment_A"]:
    tau, d = row["tau"], row["d"]
    BASELINES.append({
        "id": f"p4_exptA_tau{tau}_d{d}",
        "paper_ref": f"phase5_expt_results.json experiment_A τ={tau} d={d}: success={row['success']} — DEPRECATED (contradicts pronyd)",
        "module": "prony",
        "function": "ying2022_phases",
        "call": {"tau": tau, "d": d, "parity": "even"},
        "field": "success",
        "value": False,
        "tolerance": 0,
        "rel_tol": False,
        "check": "assert_degen",
        "note": "DEPRECATED: exptA NaN contradicts pronyd JSON at same (tau,d); retained for archive only. "
                 "Do NOT cite as failure evidence. Release data = pronyd + regsvd."
    })

# ── P2: phase5_expt_results.json — Experiment B (large-τ init quality)
for row in PAPER_JSON["phase5_expt"]["experiment_B"]:
    tau, n, init = row["tau"], row["n"], row["init"]
    loss = row["loss"]
    if init == "random":
        init_fn = "random"
    elif init == "bessel":
        init_fn = "bessel"
    else:  # bessel+norm
        init_fn = "bessel_normalized"
    BASELINES.append({
        "id": f"p2_exptB_tau{tau}_N{n}_{init}",
        "paper_ref": f"phase5_expt_results.json experiment_B τ={tau} N={n} {init}: loss={loss:.2e}",
        "module": "init",
        "function": "run_optimization",
        "call": {"tau": tau, "n": n, "init_name": init_fn},
        "field": "loss",
        "value": loss,
        "tolerance": TOL_LOSS,
        "rel_tol": True,
        "check": "approx",
        "note": f"Experiment B {init} τ={tau} N={n}: paper loss={loss:.2e}. ±{TOL_LOSS*100}% tolerance."
    })

# ── P2: phase4_large_tau_results.json — Init speedup at τ=8,10
for row in PAPER_JSON["phase4_lt"]["part1_init_speedup"]:
    tau, n = row["tau"], row["n"]
    sp = row["speedup_vs_random"]
    BASELINES.append({
        "id": f"p2_large_tau_speedup_tau{tau}_N{n}",
        "paper_ref": f"phase4_large_tau_results.json τ={tau} N={n}: speedup={sp:.2f}×",
        "module": "init",
        "function": "run_optimization",
        "call": {"tau": tau, "n": n, "init_name": "bessel"},
        "field": "speedup",
        "value": sp,
        "tolerance": TOL_SPEEDUP,
        "rel_tol": True,
        "check": "speedup_range",
        "note": f"Init speedup τ={tau} N={n}: paper={sp:.2f}×. ±{TOL_SPEEDUP*100}% tolerance."
    })
