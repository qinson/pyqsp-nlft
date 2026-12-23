# -*- coding: utf-8 -*-
"""
Unit tests for exact reverse-mode adjoint gradients, Jacobians,
symmetric QSP dimensionality reduction, and ``optimize_symmetric_phases``.

Run with ``python3 -m pytest tests/test_optimize.py -v`` or standalone:
``python3 tests/test_optimize.py``.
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
    cheb_coefficients,
    cheb_nodes_first_kind,
    find_phases,
    loss_and_grad,
    loss_function,
    nlft_init,
    optimize_phases,
    optimize_symmetric_phases,
    pack_symmetric_phases,
    qsp_phases_inlfft,
    qsp_response,
    qsp_response_and_jacobian,
    random_init,
    run_optimization,
    symmetric_loss_and_grad,
    symmetric_qsp_init,
    target_filter,
    target_gaussian,
    target_hamiltonian,
    target_hamiltonian_cos,
    target_sign,
    unpack_symmetric_phases,
    verify_qsp_response,
)


def _expect_value_error(fn, label):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError(f"Expected ValueError for {label}")


# ----------------------------------------------------------------------
# 1. Exact adjoint Jacobian & loss gradient vs central finite differences
# ----------------------------------------------------------------------
def test_qsp_response_and_jacobian_vs_fd():
    rng = np.random.default_rng(7)
    t = cheb_nodes_first_kind(64)
    eps = 1e-7
    for n in (1, 2, 8, 17, 32):
        phi = rng.uniform(-np.pi, np.pi, n)
        resp, jac = qsp_response_and_jacobian(phi, t)
        assert resp.shape == (len(t),)
        assert jac.shape == (len(t), n)
        assert np.max(np.abs(resp - qsp_response(phi, t))) < 1e-14
        fd = np.empty_like(jac)
        for k in range(n):
            p1 = phi.copy()
            p2 = phi.copy()
            p1[k] += eps
            p2[k] -= eps
            fd[:, k] = (qsp_response(p1, t) - qsp_response(p2, t)) / (2.0 * eps)
        err = float(np.max(np.abs(jac - fd)))
        assert err < 1e-8, f"n={n}: max |jac - fd| = {err:.2e}"


def test_loss_and_grad_vs_loss_and_fd():
    rng = np.random.default_rng(13)
    x_pts = cheb_nodes_first_kind(100)
    tau = 3.0
    eps = 1e-7
    for n in (1, 2, 8, 17, 32):
        phi = rng.uniform(-np.pi, np.pi, n)
        loss, grad = loss_and_grad(phi, tau, x_pts)
        loss_ref = loss_function(phi, tau, x_pts)
        assert abs(loss - loss_ref) < 1e-15, f"n={n}: |loss - ref| = {abs(loss - loss_ref):.2e}"
        fd = np.empty(n, dtype=float)
        for k in range(n):
            p1 = phi.copy()
            p2 = phi.copy()
            p1[k] += eps
            p2[k] -= eps
            fd[k] = (loss_function(p1, tau, x_pts) - loss_function(p2, tau, x_pts)) / (2.0 * eps)
        err = float(np.max(np.abs(grad - fd)))
        assert err < 1e-8, f"n={n}: max |grad - fd| = {err:.2e}"


# ----------------------------------------------------------------------
# 2. Symmetric QSP pack/unpack, reduced gradient & init
# ----------------------------------------------------------------------
def test_pack_unpack_and_symmetric_grad_vs_fd():
    rng = np.random.default_rng(23)
    t = (np.arange(32) + 0.5) * (0.5 * np.pi) / 32.0
    y = 0.6 * np.cos(4.0 * np.cos(t))
    eps = 1e-7
    for n in (1, 2, 5, 8):
        raw = rng.uniform(-1.0, 1.0, n)
        p_red = pack_symmetric_phases(raw)
        assert len(p_red) == (n + 1) // 2
        unpacked = unpack_symmetric_phases(p_red, n)
        assert len(unpacked) == n
        assert np.max(np.abs(unpacked - unpacked[::-1])) < 1e-15
        assert np.allclose(unpacked, 0.5 * (raw + raw[::-1]), atol=1e-15)

        for mode in ("mse", "half_sse"):
            l0, g_red = symmetric_loss_and_grad(p_red, n, t, y, mode=mode)
            fd = np.empty_like(g_red)
            for k in range(len(p_red)):
                p1 = p_red.copy()
                p2 = p_red.copy()
                p1[k] += eps
                p2[k] -= eps
                l1, _ = symmetric_loss_and_grad(p1, n, t, y, mode=mode)
                l2, _ = symmetric_loss_and_grad(p2, n, t, y, mode=mode)
                fd[k] = (l1 - l2) / (2.0 * eps)
            assert np.isfinite(l0)
            err = float(np.max(np.abs(g_red - fd)))
            tol = 1e-8 * max(1.0, float(np.max(np.abs(g_red))))
            assert err < tol, f"n={n}, mode={mode}: max |g_red - fd| = {err:.2e} (tol={tol:.2e})"


def test_symmetric_qsp_init_fixed_and_linear():
    assert np.allclose(symmetric_qsp_init(1), [0.5 * np.pi], atol=1e-15)
    p8 = symmetric_qsp_init(8)
    assert len(p8) == 8 and abs(p8[0] - 0.25 * np.pi) < 1e-15 and abs(p8[-1] - 0.25 * np.pi) < 1e-15
    assert np.allclose(p8[1:-1], 0.0, atol=1e-15)

    c_even = cheb_coefficients(lambda x: 0.5 * np.cos(4.0 * x), 24, parity="even")
    p_lin = symmetric_qsp_init(c_even, parity="even")
    assert len(p_lin) == 25
    assert np.max(np.abs(p_lin - p_lin[::-1])) < 1e-15


# ----------------------------------------------------------------------
# 3. optimize_phases & run_optimization (adjoint vs FD, symmetric flag)
# ----------------------------------------------------------------------
def test_optimize_phases_adjoint_matches_fd_and_is_faster():
    phi0 = nlft_init(5.0, 20)
    res_fd = optimize_phases(phi0, 5.0, use_grad=False)
    res_ad = optimize_phases(phi0, 5.0, use_grad=True)
    assert "nfev" in res_ad and "nfev" in res_fd
    rel_diff = abs(res_ad["loss"] - res_fd["loss"]) / max(abs(res_fd["loss"]), 1e-15)
    assert rel_diff < 1e-5, f"adjoint vs FD loss rel_diff={rel_diff:.2e}"
    assert res_ad["time_s"] < res_fd["time_s"], (
        f"expected adjoint ({res_ad['time_s']:.4f}s) < FD ({res_fd['time_s']:.4f}s)"
    )

    res_sym = optimize_phases(phi0, 5.0, use_grad=True, symmetric=True)
    assert len(res_sym["phi"]) == 20
    assert np.max(np.abs(res_sym["phi"] - res_sym["phi"][::-1])) < 1e-15


def test_run_optimization_callable_and_fixed_symmetric():
    loss_c, phi_c, t_c = run_optimization(
        0.5, 8, lambda n, trial: random_init(n, seed=10 + trial), n_trials=2, symmetric=False
    )
    assert len(phi_c) == 8 and loss_c < 1e-3 and t_c >= 0.0

    phi0 = symmetric_qsp_init(8)
    loss_s, phi_s, t_s = run_optimization(
        0.5, 8, phi0, n_trials=1, symmetric=True
    )
    assert len(phi_s) == 8 and np.isfinite(loss_s) and t_s >= 0.0
    assert np.max(np.abs(phi_s - phi_s[::-1])) < 1e-15


# ----------------------------------------------------------------------
# 4. optimize_symmetric_phases & find_phases(..., method="sym_lbfgs")
# ----------------------------------------------------------------------
def test_optimize_symmetric_phases_targets():
    cases = [
        ("hamiltonian_d24", "hamiltonian", 24, {"tau": 4.0}, lambda x: target_hamiltonian_cos(4.0, x, "even")),
        ("hamiltonian_d25", "hamiltonian", 25, {"tau": 4.0, "parity": "odd"}, lambda x: target_hamiltonian_cos(4.0, x, "odd")),
        ("hamiltonian_d64", "hamiltonian", 64, {"tau": 20.0}, lambda x: target_hamiltonian_cos(20.0, x, "even")),
        ("sign_d41", "sign", 41, {"k": 4.0, "scale": 1.0 / 0.7}, lambda x: target_sign(x, 4.0)),
        ("gaussian_d32", "gaussian", 32, {"beta": 5.0}, lambda x: target_gaussian(x, 5.0)),
    ]
    for label, target, d, kw, fn in cases:
        res = optimize_symmetric_phases(target, degree=d, **kw)
        assert len(res["phi"]) == d + 1
        assert np.max(np.abs(res["phi"] - res["phi"][::-1])) < 1e-14
        err, _, _ = verify_qsp_response(res["phi"], fn, n_pts=400, scale=res["scale"])
        tol = 1e-11 if label == "sign_d41" else 1e-12  # erf(4x) d=41 trunc err ~8.7e-12
        assert err < tol, f"{label}: err={err:.2e}, nit={res['nit']}, loss={res['loss']:.2e}"

    # Custom callable and Chebyshev array
    fn_custom = lambda x: 0.5 * np.cos(4.0 * x)
    res_fn = optimize_symmetric_phases(fn_custom, degree=24)
    err_fn, _, _ = verify_qsp_response(res_fn["phi"], fn_custom, scale=res_fn["scale"])
    assert err_fn < 1e-12

    c_even = np.array([0.2, 0.0, -0.4, 0.0, 0.15])
    res_arr = optimize_symmetric_phases(c_even)
    assert res_arr["degree"] == 4 and res_arr["scale"] == 1.0
    err_arr, _, _ = verify_qsp_response(res_arr["phi"], c_even, scale=res_arr["scale"])
    assert err_arr < 1e-12

    # Warm-start from INLFFT polishing a near-coherent target (0.9999 * cos(5x))
    fn_nc = lambda x: 0.9999 * np.cos(5.0 * x)
    c_nc = cheb_coefficients(fn_nc, 36, parity="even")
    phi_inl = qsp_phases_inlfft(c_nc, parity="even")
    res_nc = optimize_symmetric_phases(c_nc, phi0=phi_inl, scale=1.0)
    err_nc, _, _ = verify_qsp_response(res_nc["phi"], fn_nc, scale=1.0)
    assert err_nc < 1e-12, f"near-coherent polish err={err_nc:.2e}"


def test_find_phases_sym_lbfgs_unified_api():
    phi_h, info_h = find_phases(
        "hamiltonian", degree=24, method="sym_lbfgs", tau=4.0, return_info=True
    )
    assert len(phi_h) == 25 and "phi" not in info_h and info_h["scale"] >= 1.0
    err_h, _, _ = verify_qsp_response(
        phi_h, lambda x: target_hamiltonian_cos(4.0, x, "even"), scale=info_h["scale"]
    )
    assert err_h < 1e-12

    phi_s, info_s = find_phases(
        "sign", degree=41, method="sym_lbfgs", k=4.0, scale=1.0 / 0.7, return_info=True
    )
    err_s, _, _ = verify_qsp_response(
        phi_s, lambda x: target_sign(x, 4.0), scale=info_s["scale"]
    )
    assert err_s < 1e-11

    phi_f, info_f = find_phases(
        "filter", degree=48, method="sym_lbfgs", mu=0.5, k=4.0, return_info=True
    )
    err_f, _, _ = verify_qsp_response(
        phi_f, lambda x: target_filter(x, 0.5, 4.0), scale=info_f["scale"]
    )
    assert err_f < 1e-12

    c_odd = np.array([0.0, 0.35, 0.0, -0.25])
    phi_c, info_c = find_phases(c_odd, method="sym_lbfgs", return_info=True)
    err_c, _, _ = verify_qsp_response(phi_c, c_odd, scale=info_c["scale"])
    assert err_c < 1e-12

    # bessel_lbfgs forwards use_grad and symmetric options cleanly
    phi_b, info_b = find_phases(
        "hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5,
        use_grad=True, symmetric=True, return_info=True,
    )
    assert len(phi_b) == 8 and np.max(np.abs(phi_b - phi_b[::-1])) < 1e-15
    assert info_b["loss"] < 1e-3


def test_optimize_validation_errors():
    _expect_value_error(lambda: unpack_symmetric_phases([0.1, 0.2], 0), "n=0")
    _expect_value_error(lambda: unpack_symmetric_phases([0.1, 0.2], 5), "length mismatch")
    _expect_value_error(lambda: symmetric_qsp_init(0), "init n=0")
    _expect_value_error(lambda: symmetric_qsp_init(True), "init bool")
    _expect_value_error(lambda: loss_and_grad([0.1, 0.2], 1.0, [0.1, 0.2], mode="bad"), "invalid mode")
    _expect_value_error(lambda: pack_symmetric_phases([]), "empty phi")
    _expect_value_error(lambda: qsp_response_and_jacobian([], [0.1]), "empty phi jac")
    _expect_value_error(
        lambda: optimize_symmetric_phases("hamiltonian", degree=8, tau=0.5, phi0=[0.1, 0.2]),
        "bad phi0 length",
    )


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
