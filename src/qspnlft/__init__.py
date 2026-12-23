# -*- coding: utf-8 -*-
"""
pyqsp-nlft — QSP, QSVT, and GQSP phase solving engine.

Unified public API::

    from qspnlft import find_phases

    # Default: Weiss FFT + complex INLFFT (O(d log^2 d), stable for d >> 1000)
    phi = find_phases("hamiltonian", degree=64, tau=10.0)
    phi, info = find_phases("inversion", degree=101, kappa=5.0, return_info=True)
    (psi, phi), info = find_phases("gibbs", degree=64, method="gqsp", beta=5.0, return_info=True)

Five pipelines:

  P1  ``qspnlft.nlft``     — SU(2) NLFT forward/inverse transform
  P2  ``qspnlft.init``     — Bessel-guided initialization (naive + normalized)
  P3  ``qspnlft.optimize`` — L-BFGS second-order refinement (+ stats)
  P4  ``qspnlft.prony``    — Prony direct factorization (Ying 2022, + regsvd fallback)
  P5  ``qspnlft.inlfft``   — Weiss FFT + divide-and-conquer INLFFT (QSP & GQSP)
"""

from __future__ import annotations

import numpy as np

from . import nlft, init, optimize, prony, targets, verify, inlfft  # noqa: F401
from .nlft import (
    nlft_forward,
    inverse_nlft,
    verify_roundtrip,
    _phase_locked,
    _est_roundtrip_error,
)
from .init import nlft_init, nlft_init_normalized, random_init
from .optimize import (
    cheb_nodes_first_kind,
    target_hamiltonian,
    qsp_response,
    qsp_response_and_jacobian,
    loss_function,
    loss_and_grad,
    pack_symmetric_phases,
    unpack_symmetric_phases,
    symmetric_loss_and_grad,
    symmetric_qsp_init,
    run_optimization,
    optimize_phases,
    optimize_symmetric_phases,
)
from .prony import (
    qsp_response_ying,
    target_cheb,
    make_b_coeffs,
    fourier_coeffs_g,
    prony_charpoly,
    prony_charpoly_reg,
    build_pr,
    layer_stripping_ying,
    ying2022_phases,
    check_unitarity as _check_unitarity_laurent,
    verify_phases,
)
from .targets import (
    TARGETS,
    list_targets,
    cheb_coefficients,
    cheb_max_norm,
    laurent_coefficients,
    poly_unit_circle_max_norm,
    target_hamiltonian_cos,
    target_inversion,
    target_sign,
    target_filter,
    target_gibbs,
    target_gaussian,
    build_target_cheb,
    build_target_laurent,
)
from .verify import (
    check_unitarity,
    verify_qsp_phases,
    verify_qsp_response,
    verify_gqsp_response,
)
from .inlfft import (
    nlft_forward_fast,
    inverse_nlft_fast,
    weiss_complementary,
    qsp_response_fast,
    qsp_phases_inlfft,
    gqsp_phases_inlfft,
    gqsp_response,
    gqsp_hamiltonian_phases,
)

__version__ = "0.3.0"

__all__ = [
    "find_phases",
    # P1
    "nlft_forward",
    "inverse_nlft",
    "verify_roundtrip",
    "_phase_locked",
    "_est_roundtrip_error",
    # P2
    "nlft_init",
    "nlft_init_normalized",
    "random_init",
    # P3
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
    # P4
    "qsp_response_ying",
    "target_cheb",
    "make_b_coeffs",
    "fourier_coeffs_g",
    "prony_charpoly",
    "prony_charpoly_reg",
    "build_pr",
    "layer_stripping_ying",
    "ying2022_phases",
    "verify_phases",
    # Targets (QSVT library)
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
    # Verification
    "check_unitarity",
    "verify_qsp_phases",
    "verify_qsp_response",
    "verify_gqsp_response",
    # P5: INLFFT (Weiss FFT + divide-and-conquer inverse NLFT)
    "nlft_forward_fast",
    "inverse_nlft_fast",
    "weiss_complementary",
    "qsp_response_fast",
    "qsp_phases_inlfft",
    "gqsp_phases_inlfft",
    "gqsp_response",
    "gqsp_hamiltonian_phases",
    "__version__",
]


def find_phases(target="hamiltonian", degree=None, method="inlfft", tau=None, **kwargs):
    """Find QSP, QSVT, or GQSP phases approximating a target function.

    Parameters
    ----------
    target : str, callable, or 1-D array_like, default 'hamiltonian'
        - Named target in :func:`list_targets`: ``'hamiltonian'``,
          ``'inversion'``, ``'sign'``, ``'filter'``, ``'gibbs'``,
          ``'gaussian'``.
        - Custom Python callable: ``f(x)`` on ``[-1, 1]`` (or ``f(z)`` on
          ``|z|=1`` when ``method='gqsp', domain='unit_circle'``).
        - 1-D coefficient array: real Chebyshev coefficients ``c_0..c_d``
          for QSP methods, or complex polynomial coefficients ``c_0..c_d``
          for ``method='gqsp'``.
    degree : int or None, default None
        Polynomial degree ``d``.  When ``target`` is a coefficient array,
        defaults to ``len(target) - 1`` (and must match if given).
        Otherwise defaults to ``9`` for odd-only targets (``'inversion'``,
        ``'sign'``) and ``8`` for all other targets.

        .. note:: Length semantics — do not confuse with ``nlft_init``.
           ``'inlfft'``, ``'prony'``, ``'sym_lbfgs'``, and ``'gqsp'``
           return length ``degree + 1`` (``phi_0..phi_d``).
           ``'bessel_lbfgs'`` uses ``degree`` directly as the number of
           phases and returns length ``degree`` (matching
           ``nlft_init(tau, degree)``).
    method : {'inlfft', 'prony', 'bessel_lbfgs', 'sym_lbfgs', 'gqsp'}, default 'inlfft'
        ``'inlfft'``       — Weiss FFT complementary polynomial +
                             divide-and-conquer INLFFT (arXiv:2505.12615v2),
                             O(d log^2 d) and stable for d >> 1000.
        ``'prony'``        — Ying2022 direct factorization (P4), with
                             optional ``eps`` regularization fallback.
        ``'bessel_lbfgs'`` — Bessel/NLFT-guided init (P2) + adjoint L-BFGS
                             refinement (P3), ``target='hamiltonian'`` only.
        ``'sym_lbfgs'``    — Symmetric QSP reduced-dimension adjoint L-BFGS
                             (Dong et al. 2021) with linearized NLFT init.
        ``'gqsp'``         — Generalized QSP via Weiss FFT + complex INLFFT
                             (supports mixed parity and complex targets).
    tau : float or None, default None
        Hamiltonian simulation time.  Required for ``target='hamiltonian'``.
    **kwargs
        Target-specific parameters (e.g. ``kappa``, ``epsilon`` for
        ``'inversion'``; ``k`` for ``'sign'``/``'filter'``; ``mu`` for
        ``'filter'``; ``beta`` for ``'gibbs'``/``'gaussian'``) and method
        options:

        - INLFFT: ``parity`` (None|'even'|'odd'), ``scale`` (default None ->
          auto ``max(1, ||a||_inf/0.99)``), ``tol`` (default 1e-13).
        - Prony:  ``parity`` (None|'even'|'odd'), ``seed`` (default 42),
          ``scale`` (default None -> auto ``max(1, ||a||_inf/0.30)``),
          ``eps`` (regularization for large d).
        - Bessel: ``normalized`` (bool, default False), ``maxiter``, ``ftol``,
          ``gtol``, ``use_grad`` (default True), ``symmetric`` (default False).
        - SymLBFGS: ``parity``, ``phi0`` (full or reduced), ``scale``,
          ``n_pts``, ``maxiter`` (default 1000), ``gtol`` (default 1e-13),
          ``maxcor`` (default 20).
        - GQSP:   ``scale`` (default None -> auto ``max(1, ||P||_inf/0.99)``),
          ``tol`` (default 1e-13), ``convention`` ('nlft'|'motlagh_wiebe'),
          ``domain`` ('interval'|'unit_circle').
        - Common: ``return_info`` (bool, default False).

    Returns
    -------
    phi : ndarray (float)  [or ``(psi, phi)`` tuple for ``method='gqsp'``]
    (result, info) : tuple
        When ``return_info=True``.  For ``method='gqsp'``, returns
        ``((psi, phi), info)`` with ``info['scale']`` (divisor),
        ``info['effective_scale']`` (``1 / scale``), and ``info['shift_k']``.

    Notes
    -----
    All direct factorization methods (``'inlfft'``, ``'prony'``,
    ``'gqsp'``) and ``'sym_lbfgs'`` report ``info['scale']`` with unified
    divisor semantics: the returned circuit implements ``target / info['scale']``.
    For ``method='prony'`` on odd non-Hamiltonian targets, ``find_phases``
    negates the Chebyshev vector before calling ``ying2022_phases`` so the
    returned response matches ``+target / scale``.
    """
    return_info = kwargs.pop("return_info", False)

    is_array_target = not isinstance(target, str) and not callable(target)
    is_hamiltonian = isinstance(target, str) and target == "hamiltonian"

    if is_array_target:
        arr = np.asarray(target)
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError("target coefficient array must be a non-empty 1-D array.")
        if arr.dtype.kind not in ("i", "u", "f", "c"):
            raise ValueError(
                f"target coefficient array must have numeric dtype, got {arr.dtype}."
            )
        if degree is None:
            degree = len(arr) - 1
        elif isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise ValueError(f"degree must be an integer, got {degree!r}.")
        elif int(degree) != len(arr) - 1:
            raise ValueError(
                f"degree={int(degree)} does not match coefficient array length "
                f"{len(arr)} (expected degree={len(arr) - 1})."
            )
        else:
            degree = int(degree)
    else:
        if degree is None:
            degree = 9 if (isinstance(target, str) and target in ("inversion", "sign")) else 8
        elif isinstance(degree, bool) or not isinstance(degree, (int, np.integer)):
            raise ValueError(f"degree must be an integer, got {degree!r}.")
        else:
            degree = int(degree)

    if method in ("prony", "bessel_lbfgs"):
        if degree < 1:
            raise ValueError(f"degree must be >= 1 for method={method!r}, got {degree}.")
    elif method in ("inlfft", "gqsp", "sym_lbfgs"):
        if degree < 0:
            raise ValueError(f"degree must be >= 0 for method={method!r}, got {degree}.")
    else:
        raise ValueError(
            f"Unknown method {method!r}; choose 'inlfft', 'prony', "
            "'bessel_lbfgs', 'sym_lbfgs', or 'gqsp'."
        )

    if method == "bessel_lbfgs":
        if not is_hamiltonian:
            raise ValueError(
                "method='bessel_lbfgs' only supports target='hamiltonian'."
            )
        if tau is None:
            raise ValueError("tau is required for the 'hamiltonian' target.")
        allowed = {"normalized", "maxiter", "ftol", "gtol", "use_grad", "symmetric"}
        extra = sorted(set(kwargs) - allowed)
        if extra:
            raise ValueError(
                f"Unexpected parameter(s) {extra} for method='bessel_lbfgs'."
            )
        result, info = _find_phases_bessel_lbfgs(tau, degree, **kwargs)
    elif method == "prony":
        parity = kwargs.pop("parity", None)
        seed = kwargs.pop("seed", 42)
        scale = kwargs.pop("scale", None)
        eps = kwargs.pop("eps", None)
        if is_hamiltonian:
            if tau is None:
                raise ValueError("tau is required for the 'hamiltonian' target.")
            if kwargs:
                raise ValueError(
                    f"Unexpected parameter(s) {sorted(kwargs)} for target 'hamiltonian'."
                )
            resolved_parity = "even" if parity is None else parity
            result, info = _find_phases_prony(
                tau, degree, parity=resolved_parity, seed=seed, scale=scale, eps=eps
            )
            info["target"] = "hamiltonian"
        else:
            if tau is not None:
                kwargs["tau"] = tau
            ca, resolved_parity, meta = build_target_cheb(
                target, degree, parity=parity, **kwargs
            )
            if scale is None:
                scale = max(1.0, cheb_max_norm(ca) / 0.30)
            ca_scaled = ca / float(scale)
            # ying2022_phases applies phi[0] += pi for odd parity, flipping
            # the sign of a true cos-basis odd target; negate to preserve +target.
            ca_prony = -ca_scaled if resolved_parity == "odd" else ca_scaled
            phi, _ = ying2022_phases(
                ca_prony, degree, seed=seed, parity=resolved_parity, eps=eps
            )
            result = np.asarray(phi, dtype=float)
            info = {
                "scale": float(scale),
                "parity": resolved_parity,
                "target": meta["target"],
            }
    elif method == "inlfft":
        parity = kwargs.pop("parity", None)
        scale = kwargs.pop("scale", None)
        tol = kwargs.pop("tol", 1e-13)
        if is_hamiltonian or tau is not None:
            kwargs["tau"] = tau
        ca, resolved_parity, meta = build_target_cheb(
            target, degree, parity=parity, **kwargs
        )
        if scale is None:
            scale = max(1.0, cheb_max_norm(ca) / 0.99)
        phi, q_info = qsp_phases_inlfft(
            ca / float(scale), parity=resolved_parity, tol=tol, return_info=True
        )
        result = np.asarray(phi, dtype=float)
        info = {"scale": float(scale), "target": meta["target"], **q_info}
    elif method == "sym_lbfgs":
        parity = kwargs.pop("parity", None)
        phi0 = kwargs.pop("phi0", None)
        scale = kwargs.pop("scale", None)
        n_pts = kwargs.pop("n_pts", None)
        maxiter = kwargs.pop("maxiter", 1000)
        gtol = kwargs.pop("gtol", 1e-13)
        maxcor = kwargs.pop("maxcor", 20)
        if is_hamiltonian or tau is not None:
            kwargs["tau"] = tau
        res = optimize_symmetric_phases(
            target,
            degree=degree,
            parity=parity,
            phi0=phi0,
            scale=scale,
            n_pts=n_pts,
            maxiter=maxiter,
            gtol=gtol,
            maxcor=maxcor,
            **kwargs,
        )
        result = res["phi"]
        info = {k: v for k, v in res.items() if k != "phi"}
    else:  # method == "gqsp"
        scale = kwargs.pop("scale", None)
        tol = kwargs.pop("tol", 1e-13)
        convention = kwargs.pop("convention", "nlft")
        domain = kwargs.pop("domain", "interval")
        if is_hamiltonian or tau is not None:
            kwargs["tau"] = tau
        poly_coeffs, shift_k, meta = build_target_laurent(
            target, degree, domain=domain, **kwargs
        )
        if scale is None:
            scale = max(1.0, poly_unit_circle_max_norm(poly_coeffs) / 0.99)
        psi, phi, g_info = gqsp_phases_inlfft(
            poly_coeffs / float(scale), tol=tol, convention=convention, return_info=True
        )
        result = (psi, phi)
        info = {
            "scale": float(scale),
            "effective_scale": 1.0 / float(scale),
            "shift_k": int(shift_k),
            "target": meta["target"],
            **g_info,
        }

    if return_info:
        return result, info
    return result


def _find_phases_prony(tau, degree, parity="even", seed=42, scale=None, eps=None):
    d = degree
    if parity not in ("even", "odd"):
        raise ValueError(f"parity must be 'even' or 'odd', got {parity!r}.")
    if (parity == "odd") != (d % 2 == 1):
        raise ValueError(
            f"parity={parity} requires degree {'odd' if parity == 'odd' else 'even'} "
            f"(got d={d})."
        )
    ca = target_cheb(tau, d, parity)
    if scale is None:
        # paper: ||a||_inf, ||b||_inf <= 1/3 for stability of 1-a^2-b^2
        t_eval = np.linspace(0, 2 * np.pi, 2000)
        a_norm = np.max(np.abs(prony.eval_target(ca, t_eval, parity)))
        scale = max(1.0, a_norm / 0.30)
    ca_scaled = ca / scale
    phi, info = ying2022_phases(ca_scaled, d, seed=seed, parity=parity, eps=eps)
    return np.asarray(phi, dtype=float), {"scale": float(scale), "parity": parity}


def _find_phases_bessel_lbfgs(
    tau,
    degree,
    normalized=False,
    maxiter=4000,
    ftol=1e-15,
    gtol=1e-12,
    use_grad=True,
    symmetric=False,
):
    if normalized:
        phi0 = nlft_init_normalized(tau, degree)
    else:
        phi0 = nlft_init(tau, degree)
    res = optimize_phases(
        phi0,
        tau,
        maxiter=maxiter,
        ftol=ftol,
        gtol=gtol,
        use_grad=use_grad,
        symmetric=symmetric,
    )
    return np.asarray(res["phi"], dtype=float), {"loss": res["loss"], "nit": res["nit"]}
