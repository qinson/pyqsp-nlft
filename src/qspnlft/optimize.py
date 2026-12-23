# -*- coding: utf-8 -*-
"""
L-BFGS second-order refinement of QSP phases — P3.

Provides:
  - Fast scalar QSP response evaluation (reusing ``qspnlft.inlfft.qsp_response_fast``).
  - Exact ``O(n * N_x)`` reverse-mode adjoint analytic gradients and Jacobians
    (``loss_and_grad``, ``qsp_response_and_jacobian``).
  - Symmetric QSP dimensionality reduction (Dong et al., Phys. Rev. A 103,
    042419, 2021): ``pack_symmetric_phases``, ``unpack_symmetric_phases``,
    ``symmetric_loss_and_grad``, ``symmetric_qsp_init``, and
    ``optimize_symmetric_phases``.
  - Backward-compatible ``optimize_phases`` and ``run_optimization`` drivers
    defaulting to exact adjoint gradients (``use_grad=True``).

The default ``optimize_phases`` / ``run_optimization`` loss is the paper's
MSE over Chebyshev nodes of the first kind

    x_j = cos((j+1/2) pi / N_x),  N_x = 100,

so the numbers remain directly comparable to Tables I/II/III and Fig. 5b of
QSP_NLFT_v2.

QSP response convention (Ying 2022, Eq. 3):
    U(t, Phi) = e^{i phi0 Z} e^{itX} e^{i phi1 Z} ... e^{itX} e^{i phi_d Z}
    a(t) = Re(U_11(t))
"""

from __future__ import annotations

import time

import numpy as np
from scipy.optimize import minimize

from .inlfft import qsp_response_fast
from .prony import cheb_eval

__all__ = [
    "cheb_nodes_first_kind",
    "target_hamiltonian",
    "qsp_response",
    "qsp_response_and_jacobian",
    "loss_function",
    "loss_and_grad",
    "pack_symmetric_phases",
    "unpack_symmetric_phases",
    "symmetric_loss_and_grad",
    "symmetric_qsp_init",
    "run_optimization",
    "optimize_phases",
    "optimize_symmetric_phases",
]


def _check_positive_int(val, name="n"):
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}.")
    iv = int(val)
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}.")
    return iv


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
    return qsp_response_fast(phi, x).real


def _qsp_forward_and_adjoint(phi, ct, ist, target_vals, mode="mse"):
    """Exact ``O(n * N_x)`` forward + reverse-mode adjoint gradient kernel."""
    if mode not in ("mse", "half_sse"):
        raise ValueError(f"mode must be 'mse' or 'half_sse', got {mode!r}.")
    phi = np.asarray(phi, dtype=float)
    n = len(phi)
    N = len(ct)
    ep = np.exp(1j * phi)
    em = np.conj(ep)

    ta = np.empty((n, N), dtype=complex)
    tb = np.empty((n, N), dtype=complex)
    a = np.full(N, ep[0], dtype=complex)
    b = np.zeros(N, dtype=complex)
    ta[0] = a
    tb[0] = b
    for k in range(1, n):
        wa = a * ct + b * ist
        wb = a * ist + b * ct
        a = wa * ep[k]
        b = wb * em[k]
        ta[k] = a
        tb[k] = b

    diff = ta[-1].real - target_vals
    if mode == "mse":
        loss = float(np.mean(diff * diff))
        r = (2.0 / N) * diff
    else:
        loss = 0.5 * float(np.dot(diff, diff))
        r = diff

    grad = np.empty(n, dtype=float)
    u = np.ones(N, dtype=complex)
    v = np.zeros(N, dtype=complex)
    for k in range(n - 1, -1, -1):
        # d(Re U_00) / d(phi_k) = -Im(ta[k] * u - tb[k] * v)
        grad[k] = -float(np.dot(r, (ta[k] * u - tb[k] * v).imag))
        if k > 0:
            tu = ep[k] * u
            tv = em[k] * v
            u = ct * tu + ist * tv
            v = ist * tu + ct * tv
    return loss, grad


def qsp_response_and_jacobian(phi, t):
    """Evaluate ``Re(U_11(t))`` and its exact Jacobian w.r.t. ``phi``.

    Parameters
    ----------
    phi : array_like (float), shape (n,)
        QSP phase sequence.
    t : array_like (float), shape (N,)
        Signal angles.

    Returns
    -------
    resp : ndarray (float), shape (N,)
    jac : ndarray (float), shape (N, n)
        Entry ``jac[j, k] = d(Re U_11(t_j)) / d(phi_k)``.
    """
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 1 or len(phi) == 0:
        raise ValueError("phi must be a non-empty 1-D array.")
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    n = len(phi)
    N = len(t_arr)
    ct = np.cos(t_arr)
    ist = 1j * np.sin(t_arr)
    ep = np.exp(1j * phi)
    em = np.conj(ep)

    ta = np.empty((n, N), dtype=complex)
    tb = np.empty((n, N), dtype=complex)
    a = np.full(N, ep[0], dtype=complex)
    b = np.zeros(N, dtype=complex)
    ta[0] = a
    tb[0] = b
    for k in range(1, n):
        wa = a * ct + b * ist
        wb = a * ist + b * ct
        a = wa * ep[k]
        b = wb * em[k]
        ta[k] = a
        tb[k] = b

    resp = ta[-1].real.copy()
    jac = np.empty((N, n), dtype=float)
    u = np.ones(N, dtype=complex)
    v = np.zeros(N, dtype=complex)
    for k in range(n - 1, -1, -1):
        jac[:, k] = -(ta[k] * u - tb[k] * v).imag
        if k > 0:
            tu = ep[k] * u
            tv = em[k] * v
            u = ct * tu + ist * tv
            v = ist * tu + ct * tv
    return resp, jac


def loss_function(phi, tau, x_pts):
    """MSE of the QSP response vs the Hamiltonian-simulation target."""
    return float(np.mean((qsp_response(phi, x_pts) - target_hamiltonian(tau, x_pts)) ** 2))


def loss_and_grad(phi, tau, x_pts, *, target_vals=None, mode="mse"):
    """Loss and exact ``O(n * N_x)`` adjoint gradient for QSP phases.

    Uses ``x_pts`` directly as the angle argument (matching
    :func:`loss_function`).
    """
    phi = np.asarray(phi, dtype=float)
    if phi.ndim != 1 or len(phi) == 0:
        raise ValueError("phi must be a non-empty 1-D array.")
    x_arr = np.atleast_1d(np.asarray(x_pts, dtype=float))
    y = (
        target_hamiltonian(tau, x_arr)
        if target_vals is None
        else np.asarray(target_vals, dtype=float)
    )
    return _qsp_forward_and_adjoint(phi, np.cos(x_arr), 1j * np.sin(x_arr), y, mode=mode)


# ----------------------------------------------------------------------
# Symmetric QSP reduction (Dong et al. 2021)
# ----------------------------------------------------------------------
def pack_symmetric_phases(phi):
    """Symmetrize ``phi`` and return the reduced half of length ``(n + 1) // 2``."""
    arr = np.asarray(phi, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("phi must be a non-empty 1-D array.")
    sym = 0.5 * (arr + arr[::-1])
    return sym[: (len(arr) + 1) // 2].copy()


def unpack_symmetric_phases(phi_red, n):
    """Expand reduced symmetric phases of length ``(n + 1) // 2`` to length ``n``."""
    n = _check_positive_int(n, name="n")
    arr = np.asarray(phi_red, dtype=float)
    m = (n + 1) // 2
    if arr.ndim != 1 or len(arr) != m:
        raise ValueError(
            f"phi_red must be a 1-D array of length {m} for n={n}, "
            f"got shape {arr.shape}."
        )
    if n == 1:
        return arr.copy()
    if n % 2 == 0:
        return np.concatenate([arr, arr[::-1]])
    return np.concatenate([arr, arr[-2::-1]])


def _sym_loss_and_grad_precomp(phi_red, n, ct, ist, target_vals, mode="mse"):
    phi = unpack_symmetric_phases(phi_red, n)
    loss, grad = _qsp_forward_and_adjoint(phi, ct, ist, target_vals, mode=mode)
    m = len(phi_red)
    if n % 2 == 0:
        g_red = grad[:m] + grad[: m - 1 : -1]
    else:
        g_red = grad[:m].copy()
        if m > 1:
            g_red[:-1] += grad[: m - 1 : -1]
    return loss, g_red


def symmetric_loss_and_grad(phi_red, n, t_pts, target_vals, *, mode="mse"):
    """Loss and exact reduced gradient for symmetric QSP phases."""
    t_arr = np.atleast_1d(np.asarray(t_pts, dtype=float))
    y = np.asarray(target_vals, dtype=float)
    return _sym_loss_and_grad_precomp(
        phi_red, n, np.cos(t_arr), 1j * np.sin(t_arr), y, mode=mode
    )


def symmetric_qsp_init(cheb_coeffs_or_n, parity=None):
    """Construct a symmetric QSP initial phase sequence.

    Parameters
    ----------
    cheb_coeffs_or_n : int or 1-D array_like (float)
        - If an integer ``n >= 1``, returns the fixed Dong et al. (2021)
          symmetric start: ``[pi/2]`` for ``n=1``, else
          ``[pi/4, 0, ..., 0, pi/4]``.
        - If a 1-D real Chebyshev coefficient array ``c_0..c_d``, returns
          the linearized first-order symmetric NLFT inverse around
          ``(pi/4, 0, ..., 0, pi/4)``.
    parity : {'even', 'odd'} or None, default None
        Optional parity check when ``cheb_coeffs_or_n`` is a coefficient array.
    """
    if isinstance(cheb_coeffs_or_n, (int, np.integer)) and not isinstance(
        cheb_coeffs_or_n, bool
    ):
        n = _check_positive_int(cheb_coeffs_or_n, name="n")
        if n == 1:
            return np.array([0.5 * np.pi], dtype=float)
        phi = np.zeros(n, dtype=float)
        phi[0] = 0.25 * np.pi
        phi[-1] = 0.25 * np.pi
        return phi

    c = np.asarray(cheb_coeffs_or_n, dtype=float)
    if c.ndim != 1 or len(c) == 0:
        raise ValueError("cheb_coeffs_or_n must be an int >= 1 or a non-empty 1-D array.")
    d = len(c) - 1
    p = d % 2
    inferred = "even" if p == 0 else "odd"
    if parity is not None:
        if parity not in ("even", "odd"):
            raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
        if parity != inferred:
            raise ValueError(
                f"parity={parity!r} does not match degree={d} (expected {inferred!r})."
            )
    coef = -c[p::2].copy()
    if p == 0:
        coef[0] *= 2.0
    psi_half = np.arctan(0.5 * coef[::-1])
    phi_red = psi_half.copy()
    phi_red[0] += 0.5 * np.pi if d == 0 else 0.25 * np.pi
    return unpack_symmetric_phases(phi_red, d + 1)


def _eval_mse_precomp(phi, ct, ist, y):
    u00 = np.full(len(ct), np.exp(1j * phi[0]), dtype=complex)
    u01 = np.zeros(len(ct), dtype=complex)
    for k in range(1, len(phi)):
        w00 = u00 * ct + u01 * ist
        w01 = u00 * ist + u01 * ct
        ep = np.exp(1j * phi[k])
        u00 = w00 * ep
        u01 = w01 * np.conj(ep)
    diff = u00.real - y
    return float(np.mean(diff * diff))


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
        Extra options: ``use_grad`` (bool, default True), ``symmetric``
        (bool, default False), ``maxiter`` (default 4000), ``ftol``
        (default 1e-15), ``gtol`` (default 1e-12).

    Returns
    -------
    best_loss, best_phi, total_time : (float, ndarray, float)
    """
    use_grad = bool(kwargs.get("use_grad", True))
    symmetric = bool(kwargs.get("symmetric", False))
    opts = {
        "maxiter": kwargs.get("maxiter", 4000),
        "ftol": kwargs.get("ftol", 1e-15),
        "gtol": kwargs.get("gtol", 1e-12),
    }

    x_pts = cheb_nodes_first_kind(100)
    ct = np.cos(x_pts)
    ist = 1j * np.sin(x_pts)
    y = target_hamiltonian(tau, x_pts)

    best_loss, best_phi, total_time = float("inf"), None, 0.0
    for trial in range(n_trials):
        t0 = time.time()
        phi0 = np.asarray(
            init_fn(n, trial) if callable(init_fn) else init_fn, dtype=float
        )
        if symmetric:
            p0 = pack_symmetric_phases(phi0)
            if use_grad:
                res = minimize(
                    _sym_loss_and_grad_precomp,
                    p0,
                    args=(n, ct, ist, y, "mse"),
                    jac=True,
                    method="L-BFGS-B",
                    options=opts,
                )
            else:
                res = minimize(
                    lambda pr: _eval_mse_precomp(unpack_symmetric_phases(pr, n), ct, ist, y),
                    p0,
                    method="L-BFGS-B",
                    options=opts,
                )
            phi_opt = unpack_symmetric_phases(res.x, n)
        else:
            if use_grad:
                res = minimize(
                    _qsp_forward_and_adjoint,
                    phi0,
                    args=(ct, ist, y, "mse"),
                    jac=True,
                    method="L-BFGS-B",
                    options=opts,
                )
            else:
                res = minimize(
                    _eval_mse_precomp,
                    phi0,
                    args=(ct, ist, y),
                    method="L-BFGS-B",
                    options=opts,
                )
            phi_opt = np.asarray(res.x, dtype=float)
        total_time += time.time() - t0
        if res.fun < best_loss:
            best_loss, best_phi = float(res.fun), phi_opt
        if total_time > max_time:
            break
    return best_loss, best_phi, total_time


def optimize_phases(
    phi0,
    tau,
    maxiter=4000,
    ftol=1e-15,
    n_pts=100,
    *,
    use_grad=True,
    symmetric=False,
    gtol=1e-12,
):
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
    use_grad : bool, default True
        If True, use exact ``O(n * N_x)`` reverse-mode adjoint gradient;
        if False, fall back to SciPy finite differences.
    symmetric : bool, default False
        If True, constrain ``phi_k == phi_{n-1-k}`` and optimize only half
        the parameters.
    gtol : float, default 1e-12
        Gradient norm tolerance passed to ``L-BFGS-B``.

    Returns
    -------
    result : dict
        ``{'phi': ndarray, 'loss': float, 'nit': int, 'nfev': int,
          'time_s': float, 'success': bool}``
    """
    phi0_arr = np.asarray(phi0, dtype=float)
    n = len(phi0_arr)
    x_pts = cheb_nodes_first_kind(n_pts)
    ct = np.cos(x_pts)
    ist = 1j * np.sin(x_pts)
    y = target_hamiltonian(tau, x_pts)
    opts = {"maxiter": maxiter, "ftol": ftol, "gtol": gtol}

    t0 = time.time()
    if symmetric:
        p0 = pack_symmetric_phases(phi0_arr)
        if use_grad:
            res = minimize(
                _sym_loss_and_grad_precomp,
                p0,
                args=(n, ct, ist, y, "mse"),
                jac=True,
                method="L-BFGS-B",
                options=opts,
            )
        else:
            res = minimize(
                lambda pr: _eval_mse_precomp(unpack_symmetric_phases(pr, n), ct, ist, y),
                p0,
                method="L-BFGS-B",
                options=opts,
            )
        phi_opt = unpack_symmetric_phases(res.x, n)
    else:
        if use_grad:
            res = minimize(
                _qsp_forward_and_adjoint,
                phi0_arr,
                args=(ct, ist, y, "mse"),
                jac=True,
                method="L-BFGS-B",
                options=opts,
            )
        else:
            res = minimize(
                _eval_mse_precomp,
                phi0_arr,
                args=(ct, ist, y),
                method="L-BFGS-B",
                options=opts,
            )
        phi_opt = np.asarray(res.x, dtype=float)
    elapsed = time.time() - t0
    return {
        "phi": phi_opt,
        "loss": float(res.fun),
        "nit": int(getattr(res, "nit", 0)),
        "nfev": int(getattr(res, "nfev", 0)),
        "time_s": elapsed,
        "success": bool(res.success),
    }


def optimize_symmetric_phases(
    target,
    degree=None,
    *,
    parity=None,
    phi0=None,
    scale=None,
    n_pts=None,
    maxiter=1000,
    gtol=1e-13,
    maxcor=20,
    **target_kwargs,
):
    """Solve symmetric QSP phases via reduced-dimension adjoint L-BFGS-B.

    Optimizes ``d // 2 + 1`` independent phases on Chebyshev angles in
    ``(0, pi/2)`` using the exact reverse-mode adjoint gradient and the
    linearized symmetric NLFT initializer :func:`symmetric_qsp_init`.

    Parameters
    ----------
    target : str, callable, or 1-D array_like
        Named target (see :func:`qspnlft.targets.list_targets`), real
        callable ``f(x)``, or real Chebyshev coefficient array ``c_0..c_d``.
    degree : int or None, default None
        Polynomial degree ``d >= 0``.  Inferred from coefficient array if
        array-like; otherwise defaults to ``9`` for ``'inversion'``/``'sign'``
        and ``8`` for other targets.
    parity : {'even', 'odd'} or None, default None
    phi0 : array_like or None, default None
        Optional initial phases (either full length ``d + 1`` or reduced
        length ``d // 2 + 1``).  Defaults to :func:`symmetric_qsp_init`.
    scale : float or None, default None
        Subnormalization divisor (defaults to ``max(1, ||a||_inf / 0.99)``).
    n_pts : int or None, default None
        Number of Chebyshev nodes on ``(0, pi/2)`` (defaults to ``d // 2 + 1``).
    maxiter : int, default 1000
    gtol : float, default 1e-13
    maxcor : int, default 20
    **target_kwargs
        Forwarded to :func:`qspnlft.targets.build_target_cheb`.

    Returns
    -------
    result : dict
        ``{'phi', 'loss', 'max_err', 'nit', 'nfev', 'time_s', 'success',
          'scale', 'parity', 'target', 'degree'}``
    """
    from .targets import build_target_cheb, cheb_max_norm

    is_array_target = not isinstance(target, str) and not callable(target)
    if is_array_target:
        arr = np.asarray(target)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError("target coefficient array must be a non-empty 1-D array.")
        if arr.dtype.kind not in ("i", "u", "f", "c"):
            raise ValueError(
                f"target coefficient array must have numeric dtype, got {arr.dtype}."
            )
        if degree is None:
            d = len(arr) - 1
        elif isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise ValueError(f"degree must be an integer, got {degree!r}.")
        elif int(degree) != len(arr) - 1:
            raise ValueError(
                f"degree={int(degree)} does not match coefficient array length "
                f"{len(arr)} (expected degree={len(arr) - 1})."
            )
        else:
            d = int(degree)
    else:
        if degree is None:
            d = 9 if (isinstance(target, str) and target in ("inversion", "sign")) else 8
        elif isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise ValueError(f"degree must be an integer, got {degree!r}.")
        else:
            d = int(degree)
    if d < 0:
        raise ValueError(f"degree must be >= 0, got {d}.")

    ca, resolved_parity, meta = build_target_cheb(
        target, d, parity=parity, **target_kwargs
    )
    if scale is None:
        scale = max(1.0, cheb_max_norm(ca) / 0.99)
    ca_scaled = ca / float(scale)

    m_pts = (d // 2 + 1) if n_pts is None else _check_positive_int(n_pts, name="n_pts")
    t_pts = (np.arange(m_pts) + 0.5) * (0.5 * np.pi) / m_pts
    ct = np.cos(t_pts)
    ist = 1j * np.sin(t_pts)
    y = cheb_eval(ca_scaled, ct)

    n = d + 1
    m = (n + 1) // 2
    if phi0 is None:
        phi0_red = pack_symmetric_phases(
            symmetric_qsp_init(ca_scaled, parity=resolved_parity)
        )
    else:
        p_arr = np.asarray(phi0, dtype=float)
        if p_arr.ndim != 1:
            raise ValueError("phi0 must be a 1-D array.")
        if len(p_arr) == n:
            phi0_red = pack_symmetric_phases(p_arr)
        elif len(p_arr) == m:
            phi0_red = p_arr.copy()
        else:
            raise ValueError(
                f"phi0 must have length {n} (full) or {m} (reduced) for degree={d}, "
                f"got {len(p_arr)}."
            )

    t0 = time.perf_counter()
    res = minimize(
        _sym_loss_and_grad_precomp,
        phi0_red,
        args=(n, ct, ist, y, "half_sse"),
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": maxiter,
            "ftol": 0.0,
            "gtol": gtol,
            "maxcor": maxcor,
        },
    )
    elapsed = time.perf_counter() - t0
    phi = unpack_symmetric_phases(res.x, n)
    max_err = float(np.max(np.abs(qsp_response_fast(phi, t_pts).real - y)))
    return {
        "phi": phi,
        "loss": float(res.fun),
        "max_err": max_err,
        "nit": int(getattr(res, "nit", 0)),
        "nfev": int(getattr(res, "nfev", 0)),
        "time_s": elapsed,
        "success": bool(res.success),
        "scale": float(scale),
        "parity": resolved_parity,
        "target": meta["target"],
        "degree": d,
    }
