# -*- coding: utf-8 -*-
"""
Unit tests for the general QSVT/GQSP target library, generalized
``find_phases`` entry point, and verification helpers.

Run with ``python3 -m pytest tests/test_targets.py -v`` or standalone:
``python3 tests/test_targets.py``.
"""
from __future__ import annotations

import os
import sys

import numpy as np

# allow running as a plain script without installing the package
sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
)

from qspnlft import (
    TARGETS,
    build_target_cheb,
    build_target_laurent,
    cheb_coefficients,
    cheb_max_norm,
    check_unitarity,
    find_phases,
    laurent_coefficients,
    list_targets,
    poly_unit_circle_max_norm,
    qsp_response_fast,
    target_filter,
    target_gaussian,
    target_gibbs,
    target_hamiltonian_cos,
    target_inversion,
    target_sign,
    verify_gqsp_response,
    verify_qsp_response,
)


def _expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


# ----------------------------------------------------------------------
# 1. Approximation & supremum-norm utilities
# ----------------------------------------------------------------------
def test_approximation_and_norm_utilities():
    # Exact Chebyshev basis recovery: T_0 + 0.5 T_2 - 0.25 T_4
    c_even = cheb_coefficients(
        lambda x: 1.0 + 0.5 * (2 * x**2 - 1) - 0.25 * (8 * x**4 - 8 * x**2 + 1),
        degree=4,
        parity="even",
    )
    assert np.allclose(c_even, [1.0, 0.0, 0.5, 0.0, -0.25], atol=1e-13)
    # Max of 1 + 0.5*u - 0.25*(2*u^2 - 1) for u=cos(2t) in [-1, 1] is 1.375 at u=0.5
    assert abs(cheb_max_norm(c_even) - 1.375) < 1e-4
    assert cheb_max_norm([]) == 0.0
    assert cheb_max_norm([0.4]) == 0.4

    # Degree 0 and general Laurent coefficients
    l0, k0 = laurent_coefficients(lambda t: 0.3 + 0.2j, degree=0)
    assert k0 == 0 and np.allclose(l0, [0.3 + 0.2j], atol=1e-14)
    l2, k2 = laurent_coefficients(lambda t: 0.2 * np.exp(-1j * t) + 0.5 + 0.3j * np.exp(1j * t), degree=2)
    assert k2 == 1 and np.allclose(l2, [0.2, 0.5, 0.3j], atol=1e-14)

    # Unit-circle max norm
    assert poly_unit_circle_max_norm([]) == 0.0
    assert abs(poly_unit_circle_max_norm([0.3 - 0.4j]) - 0.5) < 1e-15
    assert abs(poly_unit_circle_max_norm([0.2, 0.3, 0.5]) - 1.0) < 1e-12
    # Check [0.2, 0.3j, -0.5] against dense direct evaluation
    z_dense = np.exp(1j * np.linspace(0.0, 2.0 * np.pi, 4096, endpoint=False))
    ref_norm = float(np.max(np.abs(np.polyval([-0.5, 0.3j, 0.2], z_dense))))
    assert abs(poly_unit_circle_max_norm([0.2, 0.3j, -0.5]) - ref_norm) < 1e-4

    # Registry exports
    names = list_targets()
    assert names == ["hamiltonian", "inversion", "sign", "filter", "gibbs", "gaussian"]
    for name in names:
        assert name in TARGETS
    assert "hamiltonian_cheb" in TARGETS


# ----------------------------------------------------------------------
# 2. Built-in QSVT targets
# ----------------------------------------------------------------------
def test_inversion_qsp_and_taylor_guard():
    # Scalar x=0 and tiny x stability
    assert target_inversion(0.0, kappa=10.0, epsilon=1e-4) == 0.0
    tiny = target_inversion(1e-10, kappa=5.0, epsilon=1e-4)
    assert np.isfinite(tiny) and abs(tiny) > 0.0

    for kappa, degree in [(5.0, 101), (10.0, 201), (20.0, 401)]:
        eps = 1e-4
        ca, parity, _ = build_target_cheb("inversion", degree, kappa=kappa, epsilon=eps)
        assert parity == "odd"
        phi, info = find_phases(
            "inversion", degree=degree, method="inlfft", kappa=kappa, epsilon=eps, return_info=True
        )
        assert len(phi) == degree + 1
        assert info["parity"] == "odd"
        assert info["target"] == "inversion"
        poly_err, _, _ = verify_qsp_response(phi, ca, n_pts=400, scale=info["scale"])
        assert poly_err < 1e-12, f"inversion poly err kappa={kappa}: {poly_err:.2e}"
        exact_inv = lambda x, kp=kappa: 1.0 / (2.0 * kp * x)
        abs_err, resp, tgt = verify_qsp_response(
            phi, exact_inv, n_pts=400, scale=info["scale"], domain=(1.0 / kappa, 1.0)
        )
        rel_err = float(np.max(np.abs(resp - tgt) / np.abs(tgt)))
        assert abs_err < 1e-4, f"inversion abs err kappa={kappa}: {abs_err:.2e}"
        assert rel_err < 5e-4, f"inversion rel err kappa={kappa}: {rel_err:.2e}"


def test_sign_qsp_inlfft_and_prony_odd_sign():
    # INLFFT high degree
    ca_big, _, _ = build_target_cheb("sign", 121, k=10.0)
    phi_i, info_i = find_phases("sign", degree=121, method="inlfft", k=10.0, return_info=True)
    assert len(phi_i) == 122 and info_i["parity"] == "odd"
    err_poly, _, _ = verify_qsp_response(phi_i, ca_big, scale=info_i["scale"])
    err_fn, _, _ = verify_qsp_response(
        phi_i, lambda x: target_sign(x, k=10.0), scale=info_i["scale"]
    )
    assert err_poly < 1e-12 and err_fn < 1e-11

    # Prony odd parity sign compensation check (+target, not -target!)
    ca_p, _, _ = build_target_cheb("sign", 41, k=3.0)
    phi_p, info_p = find_phases("sign", degree=41, method="prony", k=3.0, return_info=True)
    assert len(phi_p) == 42 and info_p["parity"] == "odd"
    err_p, resp_p, tgt_p = verify_qsp_response(phi_p, ca_p, scale=info_p["scale"])
    assert err_p < 1e-10, f"prony sign odd err={err_p:.2e}"
    # Verify positive sign explicitly (correlation > 0)
    assert float(np.dot(resp_p, tgt_p)) > 0.0


def test_filter_qsp():
    mu, k, degree = 0.5, 10.0, 120
    ca, parity, _ = build_target_cheb("filter", degree, mu=mu, k=k)
    assert parity == "even"
    phi, info = find_phases(
        "filter", degree=degree, method="inlfft", mu=mu, k=k, return_info=True
    )
    assert len(phi) == degree + 1
    err_poly, _, _ = verify_qsp_response(phi, ca, scale=info["scale"])
    err_fn, _, _ = verify_qsp_response(
        phi, lambda x: target_filter(x, mu=mu, k=k), scale=info["scale"]
    )
    assert err_poly < 1e-12 and err_fn < 1e-11
    # Passband x=0 near +1/scale; stopband x=0.95 near 0
    pb = qsp_response_fast(phi, np.arccos([0.0])).real[0] * info["scale"]
    sb = qsp_response_fast(phi, np.arccos([0.95])).real[0] * info["scale"]
    assert abs(pb - 1.0) < 1e-6 and abs(sb) < 1e-6


def test_gibbs_qsp_and_gqsp_and_overflow():
    # Overflow safety at large beta
    x_grid = np.linspace(-1.0, 1.0, 101)
    for par in (None, "even", "odd"):
        vals = target_gibbs(x_grid, beta=500.0, parity=par)
        assert np.all(np.isfinite(vals))
        assert np.max(np.abs(vals)) <= 1.0 + 1e-15

    # Even + odd QSP sum matches exp(-beta * (x + 1))
    beta, d_e, d_o = 5.0, 64, 65
    phi_e, info_e = find_phases(
        "gibbs", degree=d_e, parity="even", beta=beta, return_info=True
    )
    phi_o, info_o = find_phases(
        "gibbs", degree=d_o, parity="odd", beta=beta, return_info=True
    )
    t = np.linspace(-np.pi, np.pi, 400)
    x = np.cos(t)
    recon = (
        qsp_response_fast(phi_e, t).real * info_e["scale"]
        + qsp_response_fast(phi_o, t).real * info_o["scale"]
    )
    err_sum = float(np.max(np.abs(recon - target_gibbs(x, beta=beta, parity=None))))
    assert err_sum < 1e-12, f"gibbs even+odd sum err={err_sum:.2e}"

    # Single-circuit GQSP directly approximates exp(-beta * (x + 1))
    (psi, phi), info_g = find_phases(
        "gibbs", degree=96, method="gqsp", beta=beta, return_info=True
    )
    err_g, _, _ = verify_gqsp_response(
        psi,
        phi,
        lambda u: target_gibbs(u, beta=beta, parity=None),
        scale=info_g["scale"],
        shift_k=info_g["shift_k"],
        domain="interval",
    )
    assert err_g < 1e-12, f"gibbs GQSP err={err_g:.2e}"


def test_gaussian_qsp_inlfft_and_prony():
    beta = 10.0
    ca, _, _ = build_target_cheb("gaussian", 64, beta=beta)
    phi_i, info_i = find_phases("gaussian", degree=64, method="inlfft", beta=beta, return_info=True)
    err_i, _, _ = verify_qsp_response(phi_i, ca, scale=info_i["scale"])
    err_if, _, _ = verify_qsp_response(
        phi_i, lambda x: target_gaussian(x, beta=beta), scale=info_i["scale"]
    )
    assert err_i < 1e-12 and err_if < 1e-11

    phi_p, info_p = find_phases("gaussian", degree=40, method="prony", beta=beta, return_info=True)
    err_p, _, _ = verify_qsp_response(
        phi_p, lambda x: target_gaussian(x, beta=beta), scale=info_p["scale"]
    )
    assert err_p < 1e-11, f"prony gaussian err={err_p:.2e}"


# ----------------------------------------------------------------------
# 3. Custom callables & coefficient arrays
# ----------------------------------------------------------------------
def test_custom_callable_targets():
    even_fn = lambda x: 0.6 * np.cos(2.0 * x)
    odd_fn = lambda x: 0.7 * np.sin(3.0 * x)

    # Definite-parity even/odd via INLFFT & Prony
    phi_e, info_e = find_phases(even_fn, degree=32, method="inlfft", return_info=True)
    err_e, _, _ = verify_qsp_response(phi_e, even_fn, scale=info_e["scale"])
    assert err_e < 1e-12

    phi_o, info_o = find_phases(odd_fn, degree=33, method="inlfft", return_info=True)
    err_o, _, _ = verify_qsp_response(phi_o, odd_fn, scale=info_o["scale"])
    assert err_o < 1e-12

    phi_op, info_op = find_phases(odd_fn, degree=33, method="prony", return_info=True)
    err_op, _, _ = verify_qsp_response(phi_op, odd_fn, scale=info_op["scale"])
    assert err_op < 1e-11

    # Mixed-parity callable: error when parity=None under INLFFT
    mixed_fn = lambda x: 0.3 * x + 0.4 * x * x
    _expect_value_error(
        lambda: find_phases(mixed_fn, degree=4, method="inlfft"),
        "mixed-parity callable with parity=None",
    )
    # Explicit parity projects onto even component (0.4 * x^2)
    phi_proj, info_proj = find_phases(
        mixed_fn, degree=4, method="inlfft", parity="even", return_info=True
    )
    err_proj, _, _ = verify_qsp_response(
        phi_proj, lambda x: 0.4 * x * x, scale=info_proj["scale"]
    )
    assert err_proj < 1e-12

    # Direct mixed-parity interval callable via GQSP
    (psi_m, phi_m), info_m = find_phases(
        mixed_fn, degree=4, method="gqsp", domain="interval", return_info=True
    )
    err_m, _, _ = verify_gqsp_response(
        psi_m, phi_m, mixed_fn, scale=info_m["scale"],
        shift_k=info_m["shift_k"], domain="interval",
    )
    assert err_m < 1e-13

    # Complex unit-circle callable via GQSP (odd degree allowed)
    uc_fn = lambda z: 0.25 + 0.3j * z - 0.15 * (z ** 2) + 0.2j * (z ** 3)
    (psi_u, phi_u), info_u = find_phases(
        uc_fn, degree=3, method="gqsp", domain="unit_circle", return_info=True
    )
    assert info_u["shift_k"] == 0
    err_u, _, _ = verify_gqsp_response(
        psi_u, phi_u, uc_fn, scale=info_u["scale"], shift_k=0, domain="unit_circle"
    )
    assert err_u < 1e-14


def test_custom_coefficient_arrays():
    # Real Chebyshev array, auto-inferred degree, scale == 1.0 when <= 0.99
    c_even = np.array([0.2, 0.0, -0.4, 0.0, 0.15])
    phi_e, info_e = find_phases(c_even, return_info=True)  # default method='inlfft'
    assert len(phi_e) == 5 and info_e["scale"] == 1.0 and info_e["parity"] == "even"
    err_e, _, _ = verify_qsp_response(phi_e, c_even, scale=info_e["scale"])
    assert err_e < 1e-13

    c_odd = np.array([0.0, 0.35, 0.0, -0.25])
    phi_o, info_o = find_phases(c_odd, method="prony", return_info=True)
    assert len(phi_o) == 4 and info_o["parity"] == "odd"
    err_o, _, _ = verify_qsp_response(phi_o, c_odd, scale=info_o["scale"])
    assert err_o < 1e-12

    # Complex polynomial array under GQSP ('nlft' and 'motlagh_wiebe')
    p_cplx = np.array([0.12 + 0.08j, -0.15 + 0.05j, 0.20 - 0.12j, -0.09 - 0.11j])
    for conv in ("nlft", "motlagh_wiebe"):
        (psi, phi), info = find_phases(
            p_cplx, method="gqsp", convention=conv, return_info=True
        )
        assert len(psi) == 4 and len(phi) == 4 and info["scale"] == 1.0
        err, _, _ = verify_gqsp_response(
            psi, phi, p_cplx, scale=info["scale"], convention=conv
        )
        assert err < 1e-14

    # Degree 0 complex array
    (psi0, phi0), info0 = find_phases([0.4 - 0.3j], method="gqsp", return_info=True)
    assert len(psi0) == 1 and info0["degree"] == 0
    err0, _, _ = verify_gqsp_response(psi0, phi0, [0.4 - 0.3j], scale=info0["scale"])
    assert err0 < 1e-15

    # Complex array rejected by real INLFFT
    _expect_value_error(
        lambda: find_phases(p_cplx, method="inlfft"),
        "complex coeff array with method='inlfft'",
    )


# ----------------------------------------------------------------------
# 4. Hamiltonian GQSP, defaults, unitarity, and error handling
# ----------------------------------------------------------------------
def test_find_phases_gqsp_hamiltonian_and_unitarity():
    tau, degree = 10.0, 64
    (psi, phi), info = find_phases(
        "hamiltonian", degree=degree, method="gqsp", tau=tau, return_info=True
    )
    assert len(psi) == degree + 1 and len(phi) == degree + 1
    assert info["scale"] >= 1.0
    assert abs(info["effective_scale"] * info["scale"] - 1.0) < 1e-15
    assert info["shift_k"] == degree // 2
    err, _, _ = verify_gqsp_response(
        psi,
        phi,
        lambda x: np.exp(-1j * tau * x),
        scale=info["scale"],
        shift_k=info["shift_k"],
        domain="interval",
    )
    assert err < 1e-12, f"hamiltonian GQSP err={err:.2e}"

    # Default method='inlfft' and vectorized check_unitarity
    phi_def, info_def = find_phases("hamiltonian", tau=0.5, return_info=True)
    assert len(phi_def) == 9 and info_def["parity"] == "even"
    assert check_unitarity(phi_def) < 1e-14
    err_def, _, _ = verify_qsp_response(
        phi_def, lambda x: target_hamiltonian_cos(0.5, x, "even"), scale=info_def["scale"]
    )
    assert err_def < 1e-12


def test_validation_and_error_handling():
    _expect_value_error(lambda: find_phases("hamiltonian"), "missing tau")
    _expect_value_error(lambda: find_phases("inversion", degree=21), "missing kappa")
    _expect_value_error(lambda: find_phases("gibbs", degree=16), "missing beta")
    _expect_value_error(lambda: find_phases("gaussian", degree=16), "missing beta")
    _expect_value_error(lambda: find_phases("nonexistent", degree=8), "unknown target")
    _expect_value_error(lambda: find_phases("hamiltonian", degree=8, method="bad", tau=0.5), "unknown method")
    _expect_value_error(lambda: find_phases("inversion", degree=21, kappa=5.0, foo=1), "unknown kwarg")
    _expect_value_error(lambda: find_phases("sign", degree=21, method="bessel_lbfgs"), "bessel on non-hamiltonian")
    _expect_value_error(lambda: find_phases("sign", degree=21, tau=0.5), "stray tau on non-hamiltonian")
    _expect_value_error(lambda: find_phases("inversion", degree=20, kappa=5.0), "even degree for inversion")
    _expect_value_error(lambda: find_phases("filter", degree=21), "odd degree for filter")
    _expect_value_error(lambda: find_phases("gaussian", degree=21, beta=2.0), "odd degree for gaussian")
    _expect_value_error(lambda: find_phases("inversion", degree=21, kappa=-1.0), "kappa <= 0")
    _expect_value_error(lambda: find_phases("inversion", degree=21, kappa=5.0, epsilon=1.0), "epsilon >= 1")
    _expect_value_error(lambda: find_phases("filter", degree=20, mu=1.2), "mu >= 1")
    _expect_value_error(lambda: find_phases("gibbs", degree=20, beta=0.0), "beta <= 0")
    _expect_value_error(lambda: find_phases("sign", degree=21, k=-2.0), "k <= 0")
    _expect_value_error(lambda: find_phases([0.2, 0.0, 0.3], degree=4), "degree mismatch with array")
    _expect_value_error(lambda: find_phases(lambda x: x, degree=5, method="gqsp", domain="interval"), "odd degree interval GQSP")
    _expect_value_error(lambda: find_phases([], method="inlfft"), "empty array")
    _expect_value_error(lambda: build_target_laurent("hamiltonian", 9, tau=1.0), "odd degree named laurent")
    _expect_value_error(lambda: verify_qsp_response([0.0], lambda x: x, domain=(0.5, 0.2)), "invalid domain")


# ----------------------------------------------------------------------
# Plain-script runner
# ----------------------------------------------------------------------
def _run_all():
    tests = [
        (name, fn)
        for name, fn in sorted(globals().items())
        if name.startswith("test_") and callable(fn)
    ]
    n_pass = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
            n_pass += 1
        except Exception as e:
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"\n{len(tests)} tests, {n_pass} passed, {len(tests) - n_pass} failed")
    return n_pass == len(tests)


if __name__ == "__main__":
    sys.exit(0 if _run_all() else 1)
