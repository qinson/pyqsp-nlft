# -*- coding: utf-8 -*-
"""
Target function library for QSP, QSVT, and GQSP phase finding.

Provides:
  - Approximation & supremum-norm utilities on ``[-1, 1]`` and the unit circle:
    ``cheb_coefficients``, ``cheb_max_norm``, ``laurent_coefficients``,
    ``poly_unit_circle_max_norm``.
  - Built-in QSP/QSVT target evaluators:
      * ``"hamiltonian"`` — ``cos(tau * x)`` (even) / ``sin(tau * x)`` (odd)
      * ``"inversion"``   — ``(1 - exp(-gamma x^2)) / (2 kappa x)`` (odd)
      * ``"sign"``        — ``erf(k * x)`` (odd)
      * ``"filter"``      — ``0.5 * (erf(k*(x+mu)) - erf(k*(x-mu)))`` (even)
      * ``"gibbs"``       — ``exp(-beta*(x+1))`` (full / even / odd projection)
      * ``"gaussian"``    — ``exp(-beta * x^2)`` (even)
  - Unified target builders ``build_target_cheb`` and ``build_target_laurent``
    accepting named targets, arbitrary Python callables, or coefficient arrays.

Legacy exports (``target_hamiltonian``, ``target_cheb``,
``cheb_nodes_first_kind``, and ``TARGETS["hamiltonian"]`` /
``TARGETS["hamiltonian_cheb"]``) are preserved for backward compatibility.
"""

from __future__ import annotations

import numpy as np
from scipy.special import erf, jv

from .optimize import cheb_nodes_first_kind, target_hamiltonian
from .prony import target_cheb

__all__ = [
    "target_hamiltonian",
    "target_cheb",
    "cheb_nodes_first_kind",
    "TARGETS",
    "list_targets",
    "cheb_coefficients",
    "cheb_max_norm",
    "laurent_coefficients",
    "poly_unit_circle_max_norm",
    "target_hamiltonian_cos",
    "target_inversion",
    "target_sign",
    "target_filter",
    "target_gibbs",
    "target_gaussian",
    "build_target_cheb",
    "build_target_laurent",
]

_NAMED_TARGETS = (
    "hamiltonian",
    "inversion",
    "sign",
    "filter",
    "gibbs",
    "gaussian",
)


def _check_degree(degree, even_only=False):
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
        raise ValueError(f"degree must be an integer, got {degree!r}.")
    d = int(degree)
    if d < 0:
        raise ValueError(f"degree must be >= 0, got {d}.")
    if even_only and d % 2 != 0:
        raise ValueError(f"degree must be a non-negative even integer, got {d}.")
    return d


def _check_numeric_1d(arr, name="target"):
    a = np.asarray(arr)
    if a.ndim != 1 or len(a) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D numeric array.")
    if a.dtype.kind not in ("i", "u", "f", "c"):
        raise ValueError(f"{name} must have numeric dtype, got {a.dtype}.")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values.")
    return a


def _reject_unexpected_params(target_name, params, allowed):
    extra = sorted(set(params) - set(allowed))
    if extra:
        allowed_str = ", ".join(sorted(allowed)) if allowed else "none"
        raise ValueError(
            f"Unexpected parameter(s) {extra} for target {target_name!r} "
            f"(allowed: {allowed_str})."
        )


def _require_param(target_name, params, key):
    if key not in params or params[key] is None:
        raise ValueError(f"Parameter {key!r} is required for target {target_name!r}.")
    return params[key]


# ----------------------------------------------------------------------
# Approximation & supremum-norm utilities
# ----------------------------------------------------------------------
def cheb_coefficients(fn, degree, parity=None, n_pts=None):
    """Compute Chebyshev coefficients ``c_0..c_d`` of ``fn(x)`` via FFT.

    Evaluates ``fn(cos(theta))`` on a uniform grid over ``[0, 2*pi)`` so
    that ``sum_{k=0}^{d} c_k T_k(x)`` approximates ``fn(x)`` on ``[-1, 1]``.

    Parameters
    ----------
    fn : callable
        Real-valued function defined on ``[-1, 1]``.
    degree : int
        Polynomial degree ``d >= 0``.
    parity : {'even', 'odd'} or None, default None
        If given, zeroes opposite-parity entries.
    n_pts : int or None, default None
        FFT grid size.  Defaults to a power of 2 at least
        ``max(16 * max(degree, 1), 1024)``.

    Returns
    -------
    coeffs : ndarray (float), shape (degree + 1,)
    """
    d = _check_degree(degree)
    if parity not in (None, "even", "odd"):
        raise ValueError(f"parity must be 'even', 'odd', or None, got {parity!r}.")
    if n_pts is None:
        N = 1 << (max(16 * max(d, 1), 1024) - 1).bit_length()
    else:
        N = int(n_pts)
        if N < 2 * d + 2:
            raise ValueError(f"n_pts must be >= 2*degree + 2 ({2 * d + 2}), got {N}.")

    theta = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    vals = np.broadcast_to(np.asarray(fn(np.cos(theta)), dtype=float), (N,))
    if not np.all(np.isfinite(vals)):
        raise ValueError("Target callable produced non-finite values on [-1, 1].")

    c = 2.0 * (np.fft.fft(vals).real / N)
    c[0] *= 0.5
    ca = c[: d + 1].copy()
    if parity == "even":
        ca[1::2] = 0.0
    elif parity == "odd":
        ca[0::2] = 0.0
    return ca


def cheb_max_norm(coeffs, n_pts=None):
    """Estimate ``max_{x in [-1, 1]} |sum_k c_k T_k(x)|`` via IFFT."""
    c = np.asarray(coeffs, dtype=float)
    if c.ndim != 1:
        raise ValueError("coeffs must be a 1-D array.")
    if len(c) == 0:
        return 0.0
    if len(c) == 1:
        return float(abs(c[0]))

    d = len(c) - 1
    if n_pts is None:
        n_fft = 1 << (max(16 * d, 2048) - 1).bit_length()
    else:
        n_fft = int(n_pts)
        if n_fft < 2 * d + 1:
            raise ValueError(f"n_pts must be >= 2*d + 1 ({2 * d + 1}), got {n_fft}.")

    sym_freq = np.zeros(n_fft, dtype=complex)
    sym_freq[0] = c[0]
    half = 0.5 * c[1:]
    sym_freq[1 : d + 1] = half
    sym_freq[n_fft - d :] = half[::-1]
    a_vals = (np.fft.ifft(sym_freq) * n_fft).real
    return float(np.max(np.abs(a_vals)))


def laurent_coefficients(fn_theta, degree, n_pts=None):
    """Compute shifted Laurent polynomial coefficients of ``fn_theta(theta)``.

    Approximates ``fn_theta(theta) ≈ sum_{k=-K}^{K} h_k e^{i k theta}``
    where ``K = degree // 2`` (``degree`` must be even), and returns the
    shifted positive-power coefficients for ``z^K * fn_theta(theta)``
    ordered from ``z^0`` to ``z^{2K}``.

    Returns
    -------
    coeffs : ndarray (complex), shape (degree + 1,)
    shift_k : int
        Power shift ``K = degree // 2``.
    """
    d = _check_degree(degree, even_only=True)
    K = d // 2
    if n_pts is None:
        N = 1 << (max(16 * max(d, 1), 1024) - 1).bit_length()
    else:
        N = int(n_pts)
        if N < d + 2:
            raise ValueError(f"n_pts must be >= degree + 2 ({d + 2}), got {N}.")

    theta = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    vals = np.broadcast_to(np.asarray(fn_theta(theta), dtype=complex), (N,))
    if not np.all(np.isfinite(vals)):
        raise ValueError("Target callable produced non-finite values on the unit circle.")

    fhat = np.fft.fft(vals) / N
    if K == 0:
        return np.array([fhat[0]], dtype=complex), 0
    coeffs = np.concatenate([fhat[N - K :], fhat[: K + 1]])
    return coeffs, K


def poly_unit_circle_max_norm(poly_coeffs, n_pts=None):
    """Estimate ``sup_{|z|=1} |sum_k c_k z^k|`` via zero-padded IFFT."""
    c = np.asarray(poly_coeffs, dtype=complex)
    if c.ndim != 1:
        raise ValueError("poly_coeffs must be a 1-D array.")
    if len(c) == 0:
        return 0.0
    if len(c) == 1:
        return float(abs(c[0]))

    if n_pts is None:
        N = 1 << (max(16 * len(c), 256) - 1).bit_length()
    else:
        N = int(n_pts)
        if N < len(c):
            raise ValueError(f"n_pts must be >= len(poly_coeffs) ({len(c)}), got {N}.")

    vals = np.fft.ifft(c, n=N) * N
    return float(np.max(np.abs(vals)))


# ----------------------------------------------------------------------
# Built-in QSP / QSVT target evaluators
# ----------------------------------------------------------------------
def target_hamiltonian_cos(tau, x, parity="even"):
    """Hamiltonian-simulation target in the ``x = cos(t)`` basis.

    Returns ``cos(tau * x)`` for ``parity='even'`` and ``sin(tau * x)``
    for ``parity='odd'``.
    """
    if parity not in ("even", "odd"):
        raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
    x_arr = np.asarray(x, dtype=float)
    return np.cos(tau * x_arr) if parity == "even" else np.sin(tau * x_arr)


def target_inversion(x, kappa, epsilon=1e-4):
    """Smooth odd approximation to ``1 / (2 * kappa * x)`` on ``|x| >= 1/kappa``.

    Uses ``(1 - exp(-gamma * x^2)) / (2 * kappa * x)`` with
    ``gamma = kappa^2 * log(1 / epsilon)`` and a scale-invariant Taylor
    expansion for ``gamma * x^2 < 1e-8`` to remain accurate at ``x = 0``.
    """
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0, got {kappa}.")
    if not (0.0 < epsilon < 1.0):
        raise ValueError(f"epsilon must lie in (0, 1), got {epsilon}.")
    gamma = (float(kappa) ** 2) * np.log(1.0 / float(epsilon))
    x_arr = np.asarray(x, dtype=float)
    gx2 = gamma * x_arr * x_arr
    small = gx2 < 1e-8
    safe_x = np.where(small, 1.0, x_arr)
    taylor = gamma * x_arr * (1.0 - 0.5 * gx2 + (gx2 * gx2) / 6.0)
    exact = -np.expm1(-gx2) / safe_x
    return np.where(small, taylor, exact) / (2.0 * float(kappa))


def target_sign(x, k=10.0):
    """Smooth odd sign function ``erf(k * x)``."""
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}.")
    return erf(float(k) * np.asarray(x, dtype=float))


def target_filter(x, mu=0.5, k=10.0):
    """Smooth even bandpass filter ``0.5 * (erf(k*(x+mu)) - erf(k*(x-mu)))``."""
    if not (0.0 < mu < 1.0):
        raise ValueError(f"mu must lie in (0, 1), got {mu}.")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}.")
    x_arr = np.asarray(x, dtype=float)
    kf = float(k)
    muf = float(mu)
    return 0.5 * (erf(kf * (x_arr + muf)) - erf(kf * (x_arr - muf)))


def target_gibbs(x, beta, parity=None):
    """Overflow-free Gibbs / imaginary-time target ``exp(-beta * (x + 1))``.

    Parameters
    ----------
    x : array_like
        Points in ``[-1, 1]``.
    beta : float
        Inverse temperature (must be ``> 0``).
    parity : {None, 'even', 'odd'}, default None
        If None, returns ``exp(-beta * (x + 1))``.
        If ``'even'``, returns ``0.5 * (exp(-beta*(1-x)) + exp(-beta*(1+x)))``.
        If ``'odd'``, returns ``0.5 * (exp(-beta*(1+x)) - exp(-beta*(1-x)))``.
    """
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}.")
    if parity not in (None, "even", "odd"):
        raise ValueError(f"parity must be None, 'even', or 'odd', got {parity!r}.")
    b = float(beta)
    x_arr = np.asarray(x, dtype=float)
    if parity is None:
        return np.exp(-b * (x_arr + 1.0))
    e_plus = np.exp(-b * (1.0 + x_arr))
    e_minus = np.exp(-b * (1.0 - x_arr))
    if parity == "even":
        return 0.5 * (e_minus + e_plus)
    return 0.5 * (e_plus - e_minus)


def target_gaussian(x, beta):
    """Even Gaussian eigenvalue filter ``exp(-beta * x^2)``."""
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}.")
    x_arr = np.asarray(x, dtype=float)
    return np.exp(-float(beta) * x_arr * x_arr)


# ----------------------------------------------------------------------
# Registry & unified builders
# ----------------------------------------------------------------------
TARGETS = {
    "hamiltonian": {
        "description": "cos(tau*sin(theta)) / cos(tau*x) [even] or sin(tau*x) [odd] — Hamiltonian simulation",
        "default_parity": "even",
        "supported_parities": ("even", "odd"),
        "evaluate": target_hamiltonian,
    },
    "hamiltonian_cheb": {
        "description": "cos-basis coefficients of cos(tau*cos(t)) [even] / sin(tau*cos(t)) [odd]",
        "coeffs": target_cheb,
    },
    "inversion": {
        "description": "(1 - exp(-gamma*x^2)) / (2*kappa*x) — regularized matrix inversion",
        "default_parity": "odd",
        "supported_parities": ("odd",),
        "evaluate": target_inversion,
    },
    "sign": {
        "description": "erf(k*x) — smooth sign / eigenstate threshold function",
        "default_parity": "odd",
        "supported_parities": ("odd",),
        "evaluate": target_sign,
    },
    "filter": {
        "description": "0.5*(erf(k*(x+mu)) - erf(k*(x-mu))) — smooth bandpass window filter",
        "default_parity": "even",
        "supported_parities": ("even",),
        "evaluate": target_filter,
    },
    "gibbs": {
        "description": "exp(-beta*(x+1)) — Gibbs state / imaginary-time evolution (full, even, or odd)",
        "default_parity": "even",
        "supported_parities": ("even", "odd"),
        "evaluate": target_gibbs,
    },
    "gaussian": {
        "description": "exp(-beta*x^2) — Gaussian spectral filter",
        "default_parity": "even",
        "supported_parities": ("even",),
        "evaluate": target_gaussian,
    },
}


def list_targets():
    """Return the list of named targets accepted by :func:`qspnlft.find_phases`."""
    return list(_NAMED_TARGETS)


def _resolve_named_parity(target_name, degree, parity):
    spec = TARGETS[target_name]
    resolved = spec["default_parity"] if parity is None else parity
    if resolved not in ("even", "odd"):
        raise ValueError(f"parity must be 'even' or 'odd', got {resolved!r}.")
    if resolved not in spec["supported_parities"]:
        raise ValueError(
            f"Target {target_name!r} only supports parity in "
            f"{spec['supported_parities']}, got {resolved!r}."
        )
    if (resolved == "odd") != (degree % 2 == 1):
        req = "odd" if resolved == "odd" else "even"
        raise ValueError(
            f"parity={resolved!r} requires {req} degree (got degree={degree})."
        )
    return resolved


def build_target_cheb(target, degree, parity=None, **params):
    """Build real fixed-parity Chebyshev coefficients for a QSP/QSVT target.

    Parameters
    ----------
    target : str, callable, or 1-D array_like
        Named target (see :func:`list_targets`), real callable ``f(x)``
        on ``[-1, 1]``, or Chebyshev coefficient array ``c_0..c_d``.
    degree : int
        Polynomial degree ``d >= 0``.
    parity : {'even', 'odd'} or None, default None
        Target parity.  Inferred from the target/degree when None.
    **params
        Target-specific keyword arguments (e.g. ``tau``, ``kappa``,
        ``epsilon``, ``k``, ``mu``, ``beta``).

    Returns
    -------
    ca : ndarray (float), shape (degree + 1,)
    resolved_parity : {'even', 'odd'}
    meta : dict
    """
    d = _check_degree(degree)

    if isinstance(target, str):
        if target not in _NAMED_TARGETS:
            raise ValueError(
                f"Unknown target {target!r}; choose from {list(_NAMED_TARGETS)}, "
                "a callable, or a 1-D coefficient array."
            )
        resolved_parity = _resolve_named_parity(target, d, parity)
        meta = {"target": target}
        if target == "hamiltonian":
            _reject_unexpected_params(target, params, {"tau"})
            tau = float(_require_param(target, params, "tau"))
            meta["tau"] = tau
            fn = lambda x: target_hamiltonian_cos(tau, x, parity=resolved_parity)
        elif target == "inversion":
            _reject_unexpected_params(target, params, {"kappa", "epsilon"})
            kappa = float(_require_param(target, params, "kappa"))
            epsilon = float(params.get("epsilon", 1e-4))
            meta.update({"kappa": kappa, "epsilon": epsilon})
            fn = lambda x: target_inversion(x, kappa=kappa, epsilon=epsilon)
        elif target == "sign":
            _reject_unexpected_params(target, params, {"k"})
            k = float(params.get("k", 10.0))
            meta["k"] = k
            fn = lambda x: target_sign(x, k=k)
        elif target == "filter":
            _reject_unexpected_params(target, params, {"mu", "k"})
            mu = float(params.get("mu", 0.5))
            k = float(params.get("k", 10.0))
            meta.update({"mu": mu, "k": k})
            fn = lambda x: target_filter(x, mu=mu, k=k)
        elif target == "gibbs":
            _reject_unexpected_params(target, params, {"beta"})
            beta = float(_require_param(target, params, "beta"))
            meta["beta"] = beta
            fn = lambda x: target_gibbs(x, beta=beta, parity=resolved_parity)
        else:  # gaussian
            _reject_unexpected_params(target, params, {"beta"})
            beta = float(_require_param(target, params, "beta"))
            meta["beta"] = beta
            fn = lambda x: target_gaussian(x, beta=beta)
        ca = cheb_coefficients(fn, d, parity=resolved_parity)
        return ca, resolved_parity, meta

    if callable(target):
        _reject_unexpected_params("callable", params, set())
        p = d % 2
        inferred = "even" if p == 0 else "odd"
        if parity is None:
            raw = cheb_coefficients(target, d, parity=None)
            opp = raw[1 - p :: 2]
            if opp.size > 0 and float(np.max(np.abs(opp))) > 1e-6:
                raise ValueError(
                    f"Callable target has non-negligible opposite-parity "
                    f"components (max={float(np.max(np.abs(opp))):.2e}) for "
                    f"degree={d} ({inferred}). Use method='gqsp' for mixed-parity "
                    f"functions, or pass parity={inferred!r} explicitly to project."
                )
            raw[1 - p :: 2] = 0.0
            return raw, inferred, {"target": "callable"}
        if parity not in ("even", "odd"):
            raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
        if parity != inferred:
            req = "odd" if parity == "odd" else "even"
            raise ValueError(
                f"parity={parity!r} requires {req} degree (got degree={d})."
            )
        ca = cheb_coefficients(target, d, parity=parity)
        return ca, parity, {"target": "callable"}

    # Array-like Chebyshev coefficients
    _reject_unexpected_params("coeffs", params, set())
    arr = _check_numeric_1d(target, name="target")
    if np.iscomplexobj(arr):
        if float(np.max(np.abs(arr.imag))) > 1e-12:
            raise ValueError(
                "Complex coefficient arrays are not supported for real QSP; "
                "use method='gqsp' for complex polynomials."
            )
        ca = arr.real.astype(float)
    else:
        ca = arr.astype(float)
    if d != len(ca) - 1:
        raise ValueError(
            f"degree={d} does not match coefficient array length {len(ca)} "
            f"(expected degree={len(ca) - 1})."
        )
    p = d % 2
    inferred = "even" if p == 0 else "odd"
    if parity is None:
        resolved_parity = inferred
    else:
        if parity not in ("even", "odd"):
            raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
        if parity != inferred:
            req = "odd" if parity == "odd" else "even"
            raise ValueError(
                f"parity={parity!r} requires {req} degree (got degree={d})."
            )
        resolved_parity = parity
    opp = ca[1 - p :: 2]
    if opp.size > 0 and float(np.max(np.abs(opp))) > 1e-12:
        raise ValueError(
            f"Opposite-parity Chebyshev coefficients exceed 1e-12 "
            f"(max={float(np.max(np.abs(opp))):.2e}) for parity={resolved_parity!r}."
        )
    return ca.copy(), resolved_parity, {"target": "coeffs"}


def build_target_laurent(target, degree, domain="interval", **params):
    """Build shifted complex polynomial coefficients for GQSP.

    Parameters
    ----------
    target : str, callable, or 1-D array_like
        Named target, callable (``f(x)`` on ``[-1, 1]`` for
        ``domain='interval'``, or ``f(z)`` on ``|z|=1`` for
        ``domain='unit_circle'``), or complex polynomial coefficients
        ``c_0..c_d`` for ``sum c_k z^k``.
    degree : int
        Polynomial degree ``d >= 0`` (must be even for ``domain='interval'``
        and all named targets).
    domain : {'interval', 'unit_circle'}, default 'interval'
        Domain of a callable target.
    **params
        Target-specific keyword arguments.

    Returns
    -------
    poly_coeffs : ndarray (complex), shape (degree + 1,)
    shift_k : int
        Power shift ``K`` so that ``P(e^{it}) = e^{i K t} * target(...)``.
    meta : dict
    """
    if domain not in ("interval", "unit_circle"):
        raise ValueError(
            f"domain must be 'interval' or 'unit_circle', got {domain!r}."
        )
    d = _check_degree(degree)

    if isinstance(target, str):
        if target not in _NAMED_TARGETS:
            raise ValueError(
                f"Unknown target {target!r}; choose from {list(_NAMED_TARGETS)}, "
                "a callable, or a 1-D coefficient array."
            )
        d = _check_degree(d, even_only=True)
        meta = {"target": target}
        if target == "hamiltonian":
            _reject_unexpected_params(target, params, {"tau"})
            tau = float(_require_param(target, params, "tau"))
            K = d // 2
            ks = np.arange(-K, K + 1)
            coeffs = ((-1j) ** ks) * jv(ks, tau)
            meta["tau"] = tau
            return coeffs.astype(complex), K, meta
        if target == "gibbs":
            _reject_unexpected_params(target, params, {"beta"})
            beta = float(_require_param(target, params, "beta"))
            meta["beta"] = beta
            fn = lambda t: target_gibbs(np.cos(t), beta=beta, parity=None)
        elif target == "inversion":
            _reject_unexpected_params(target, params, {"kappa", "epsilon"})
            kappa = float(_require_param(target, params, "kappa"))
            epsilon = float(params.get("epsilon", 1e-4))
            meta.update({"kappa": kappa, "epsilon": epsilon})
            fn = lambda t: target_inversion(np.cos(t), kappa=kappa, epsilon=epsilon)
        elif target == "sign":
            _reject_unexpected_params(target, params, {"k"})
            k = float(params.get("k", 10.0))
            meta["k"] = k
            fn = lambda t: target_sign(np.cos(t), k=k)
        elif target == "filter":
            _reject_unexpected_params(target, params, {"mu", "k"})
            mu = float(params.get("mu", 0.5))
            k = float(params.get("k", 10.0))
            meta.update({"mu": mu, "k": k})
            fn = lambda t: target_filter(np.cos(t), mu=mu, k=k)
        else:  # gaussian
            _reject_unexpected_params(target, params, {"beta"})
            beta = float(_require_param(target, params, "beta"))
            meta["beta"] = beta
            fn = lambda t: target_gaussian(np.cos(t), beta=beta)
        coeffs, K = laurent_coefficients(fn, d)
        return coeffs, K, meta

    if callable(target):
        _reject_unexpected_params("callable", params, set())
        if domain == "interval":
            coeffs, K = laurent_coefficients(lambda t: target(np.cos(t)), d)
            return coeffs, K, {"target": "callable", "domain": domain}
        # unit_circle: f(z) = sum_{k=0}^{d} c_k z^k
        N = 1 << (max(16 * max(d, 1), 1024) - 1).bit_length()
        theta = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
        vals = np.broadcast_to(
            np.asarray(target(np.exp(1j * theta)), dtype=complex), (N,)
        )
        if not np.all(np.isfinite(vals)):
            raise ValueError(
                "Target callable produced non-finite values on the unit circle."
            )
        fhat = np.fft.fft(vals) / N
        return fhat[: d + 1].copy(), 0, {"target": "callable", "domain": domain}

    # Array-like complex polynomial coefficients
    _reject_unexpected_params("coeffs", params, set())
    arr = _check_numeric_1d(target, name="target")
    if d != len(arr) - 1:
        raise ValueError(
            f"degree={d} does not match coefficient array length {len(arr)} "
            f"(expected degree={len(arr) - 1})."
        )
    return arr.astype(complex).copy(), 0, {"target": "coeffs"}
