# pyqsp-nlft

[![CI](https://github.com/qinson/pyqsp-nlft/actions/workflows/ci.yml/badge.svg)](https://github.com/qinson/pyqsp-nlft/actions/workflows/ci.yml)

**QSP, QSVT, and GQSP phase solving engine** — companion code of the QSP_NLFT_v2 paper.

Turn QSP/QSVT phase solving from a black-box multi-restart optimization into
*Weiss FFT + O(d log² d) complex INLFFT*, analytical initialization, and
deterministic factorization.

Pure NumPy + SciPy, CPU only. No quantum hardware, no JAX/TF, no GPU.

## Install

```bash
pip install pyqsp-nlft          # once published
# or from source:
git clone https://github.com/qinson/pyqsp-nlft.git
pip install -e ./pyqsp-nlft
```

Requires Python >= 3.10, NumPy >= 1.24, SciPy >= 1.10.

## Quick start

```python
import numpy as np
from qspnlft import find_phases, verify_qsp_response, verify_gqsp_response

# 1. Default solver: Weiss FFT + INLFFT (O(d log^2 d), stable for d >> 1000)
phi, info = find_phases("hamiltonian", degree=64, tau=10.0, return_info=True)

# 2. Built-in QSVT targets: inversion, sign, filter, gibbs, gaussian
phi_inv, info_inv = find_phases("inversion", degree=101, kappa=5.0, epsilon=1e-4, return_info=True)
phi_sgn, info_sgn = find_phases("sign", degree=121, k=10.0, return_info=True)
phi_flt, info_flt = find_phases("filter", degree=120, mu=0.5, k=10.0, return_info=True)
phi_gau, info_gau = find_phases("gaussian", degree=64, beta=10.0, return_info=True)

# 3. Direct complex/mixed-parity evolution via GQSP (single circuit, no parity constraint)
(psi_h, phi_h), info_h = find_phases("hamiltonian", degree=64, method="gqsp", tau=10.0, return_info=True)
(psi_g, phi_g), info_g = find_phases("gibbs", degree=64, method="gqsp", beta=5.0, return_info=True)

# 4. Custom callables or coefficient arrays (real Chebyshev for QSP, complex polynomial for GQSP)
phi_c, info_c = find_phases([0.2, 0.0, -0.4, 0.0, 0.15], return_info=True)
(psi_u, phi_u), info_u = find_phases(
    lambda z: 0.25 + 0.3j * z - 0.15 * z**2,
    degree=2,
    method="gqsp",
    domain="unit_circle",
    return_info=True,
)

# 5. Paper pipelines: Prony direct factorization (d <= 96) & Bessel init + L-BFGS
phi_prony = find_phases("hamiltonian", degree=8, method="prony", tau=0.5)
phi_bfgs = find_phases("hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5)
```

For QSP methods (`inlfft`, `prony`, `bessel_lbfgs`), `phi` is a real phase sequence
`{phi_0 ... phi_d}` for the circuit

```
U(t) = RZ(phi0) e^{itX} RZ(phi1) ... e^{itX} RZ(phid)
```

with `Re(U_11(t)) ≈ target(cos t) / info['scale']` (or `cos(tau sin theta)` directly
for `bessel_lbfgs`). For `method="gqsp"`, `find_phases` returns `(psi, phi)` for
`SU(2)` rotations `R(psi_k, phi_k)` implementing `target / info['scale']`
(with phase shift `z^{info['shift_k']}` for interval targets).

## Pipelines

| # | Module | What | Status |
|---|--------|------|--------|
| P1 | `qspnlft.nlft` | SU(2) NLFT forward/inverse (layer stripping) | machine precision (~1e-16 roundtrip, real & complex) |
| P2 | `qspnlft.init` | Bessel-guided init `phi_k = 2 arctan(J_k(tau))` (naive + normalized) | paper: 2.7–15.4x speedup vs 5 random restarts |
| P3 | `qspnlft.optimize` | Exact $O(n \cdot N_x)$ adjoint L-BFGS + symmetric QSP reduction (`sym_lbfgs`) | 3.8x–20.3x faster than FD (up to `n=48`); `d=128` symmetric in ~0.78 s |
| P4 | `qspnlft.prony` | Prony direct factorization (Ying 2022, even/odd parity) + regularized fallback | d <= 96: 1e-13..1e-15 |
| P5 | `qspnlft.inlfft` | Weiss FFT complementary polynomial + divide-and-conquer INLFFT (QSP & GQSP) | d up to 4096+: ~1e-13..1e-15 in < 0.31 s |
| — | `qspnlft.targets` | General QSVT target library (`hamiltonian`, `inversion`, `sign`, `filter`, `gibbs`, `gaussian`, callables, coeffs) | ready |
| — | `qspnlft.verify` | Vectorized unitarity + QSP/GQSP response verifiers | ready |

> **Adjoint gradient & symmetric QSP benchmark** (`python3 benchmarks/bench_optimize_adjoint.py`): replacing finite differences with the exact reverse-mode adjoint gradient speeds up `optimize_phases` by **3.8x** (`tau=0.5, n=8`) to **20.3x** (`tau=10.0, n=48`: `6.50 s → 0.32 s`). `method="sym_lbfgs"` (`optimize_symmetric_phases`) optimizes only `d // 2 + 1` phases with a linearized NLFT start (`cos(40x), d=128`: `776 ms, max_err=3.55e-14`).

## Benchmark: Prony vs Weiss FFT + INLFFT / GQSP

Measured with `python3 benchmarks/bench_inlfft_vs_prony.py` (CPU, double precision):

| d | tau | Prony ms | Prony err | INLFFT ms | INLFFT err | GQSP ms | GQSP err |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1.0 | 9.56 | 1.61e-15 | 1.26 | 1.22e-15 | 1.33 | 1.04e-08* |
| 64 | 10.0 | 47.32 | 8.52e-15 | 3.55 | 4.00e-15 | 4.33 | 1.50e-14 |
| 96 | 15.0 | 86.50 | 3.67e-14 | 5.29 | 6.66e-15 | 6.72 | 3.50e-15 |
| 128 | 25.0 | 216.06 | 9.02e-12 | 6.93 | 7.66e-15 | 9.35 | 4.97e-15 |
| 176 | 40.0 | 446.33 | 6.07e-01 | 8.68 | 1.19e-14 | 11.11 | 9.09e-15 |
| 256 | 60.0 | 938.85 | 6.61e-04 | 14.44 | 1.67e-14 | 16.87 | 3.07e-14 |
| 512 | 150.0 | — | skipped | 26.34 | 3.65e-14 | 35.89 | 7.97e-14 |
| 1024 | 350.0 | — | skipped | 52.90 | 7.72e-14 | 71.96 | 2.02e-13 |
| 2048 | 750.0 | — | skipped | 107.63 | 1.32e-13 | 146.12 | 4.01e-13 |
| 4096 | 1500.0 | — | skipped | 229.54 | 2.49e-13 | 307.63 | 9.33e-13 |

\* At `(d=16, tau=1.0)`, the GQSP error against exact `exp(-i tau cos t)` is limited by the Jacobi–Anger truncation term (`|J_9(1)|`); the polynomial factorization error itself is `~1e-15`. Subnormalization uses divisor `scale ≈ 3.33` for Prony and `scale ≈ 1.01` (`effective_scale = 0.99`) for INLFFT/GQSP.

## Gate conventions（门约定）

**两种 QSP 门约定并存，数值不可直接互相比较——这是设计使然，不是 bug。**

| 约定 | 电路 | 本库使用处 | 数值量级（τ=0.5, n=8 例） |
|------|------|-----------|--------------------------|
| **W_t**（Ying2022 约定） | `U = RZ(φ₀)·W·RZ(φ₁)···W·RZ(φ_d)`，`W = e^{itX}`，`a(t)=Re U₁₁(t)` | **库优化管线默认**（`qspnlft.optimize`、`qsp_response_ying`、`qsp_response_fast`、INLFFT、Prony 全链路 Table V/Fig 5a、phase4/phase5 JSON、regsvd） | loss ≈ **1.35e-5**（更优） |
| **W_x**（论文 Table II/III、Fig 3a/3b 测量约定） | `U = H·R(φ/2)·H···`，节点 `linspace(-1,1,100)` | 仅论文原文与回归测试的复现辅助函数（`test_paper_baselines.py` 内 `qsp_response_wx`） | loss ≈ **1.38e-3** |

- **库 loss 更优是约定差异**：同一相位序列在 W_t 约定下 loss ≈ 1.35e-5，在论文
  W_x 约定下 ≈ 1.38e-3 —— 差异来自门分解与误差节点不同，**不是精度退化**，
  两边各自与论文/JSON 位级一致（回归测试已锁死）。
- **对照方法**：`find_phases`/`optimize` 默认全部走 W_t 约定。如需复现论文
  Table II/III 的 W_x 数字，请自行用 `H·R(φ/2)·H` 分解评估相位序列
  （测试文件 `tests/test_paper_baselines.py` 的 `qsp_response_wx` + `loss_wx`
  即论文测量协议的可执行实现），**不要**把库 loss 直接与论文表格数字对比。
- Bessel 初始化 `nlft_init(tau, n)` 与相位序列本身约定无关，两约定共用。

## Precision statement (must-read)

After fixing the complex-conjugation mismatch in `nlft_forward` (which
previously omitted conjugation on reversed updates and returned
`(conj(a*), b)` instead of `(a*(z), b(z))`), **both real γ and general
well-conditioned complex γ roundtrip at machine precision** in layer
stripping and INLFFT. Floating-point instability occurs only when `a*(z)`
violates the outer condition (zeros inside or near the unit disk, e.g. large
`||γ||`), affecting real and complex γ alike (per Ni et al.,
`arXiv:2505.12615v2`, Theorem 5.5). When the measured roundtrip error
exceeds `1e-8` (or is non-finite), `verify_roundtrip` emits a
`RuntimeWarning` and sets `{'ill_conditioned': True, 'measured_error': ...}`
in `return_info`.

| Scenario | Accuracy | Boundary / conditions |
|----------|----------|-----------------------|
| Real γ (well-conditioned / Bessel) | 1e-16 .. 1e-19 | machine precision (standard QSP) |
| Bessel γ = J_k(τ), τ ∈ [0.5, 8] (paper core) | 1e-16 .. 1e-19 | machine precision; validated n ≤ 24 with explicit-`n` API |
| General complex γ (independent phases, outer `a*(z)`) | ~1e-17 .. 1e-13 | machine precision after `nlft_forward` conjugation fix |
| Non-outer / large-norm γ (real or complex) | > 1e-8 (up to O(1)) | ill-conditioned — `RuntimeWarning` + `ill_conditioned` info |
| Weiss FFT + INLFFT (QSP & GQSP) | ~1e-15 .. 1e-13 | validated up to `d = 4096` with `scale >= ||P||_inf / 0.99` |
| Prony (P4) d ≥ ~128 | ~1e-8 .. 1e-10 | degrades; d ≥ ~176 plain SVD collapses → use `method="inlfft"` |

**Tail-trimming (v0.2.0 behaviour change):** `nlft_forward(gamma)` and
`inverse_nlft(a, b)` take an explicit length parameter `n`
(default `n = len(gamma)` / `n = len(b)`) and **preserve the requested
length**. Pass `trim=True` to `nlft_forward` to restore legacy `<1e-15`
tail trimming; `inverse_nlft(a, b, n=n)` zero-pads to the requested length.

**Compatibility helpers:** `qspnlft.nlft._phase_locked` and
`_est_roundtrip_error` remain exported at package level for backward
compatibility and phase-lock inspection. See
[docs/literature_survey.md](docs/literature_survey.md) for the 2017–2026
literature survey, the `nlft_forward` conjugation fix derivation and
benchmarks, and the Half Cholesky / FFPI roadmap.

## Stability boundary (must-read)

| Degree d | Prony accuracy | INLFFT / GQSP accuracy |
|----------|----------------|------------------------|
| d <= 96  | machine precision (~1e-13..1e-15) | machine precision (~1e-15) |
| d ~ 128  | degrades to ~1e-8..1e-10 | machine precision (~1e-14) |
| d ~ 176  | plain SVD collapses | machine precision (~1e-14) |
| d = 256..4096 | out of support envelope (`UserWarning`) | ~1e-14 .. 1e-13 |

**Declared support boundary for Prony**：`ying2022_phases` declares support
for **d ≤ 160** (machine precision only for d ≤ 96) and emits a `UserWarning`
for `d > 160`. For `d > 96`, use the default `method="inlfft"` (or
`method="gqsp"`).

**`eps` parameter on Prony**：regularization only activates at `d >= 160`;
for `d < 160` passing `eps=` is bit-identical to plain SVD.

## Reproducible data & deprecation (A2)

发布数据以**自洽的 pronyd + regsvd** 为准（Fig 5a / 附录 regsvd，与论文 JSON
位级一致、可复现）。论文 `phase5_expt_results.json` 的 **experiment_A 部分已判定
为废弃/矛盾数据，不随发布包分发**（见 `tests/data/README.md`）。

## Changelog

See full history in [CHANGELOG.md](CHANGELOG.md).

### v0.3.0 (2026-12-23) — Weiss FFT + INLFFT, GQSP & QSVT target library

- **Weiss FFT + complex INLFFT (`qspnlft.inlfft`)**：新增 `nlft_forward_fast`,
  `inverse_nlft_fast`, `weiss_complementary`, `qsp_response_fast`,
  `qsp_phases_inlfft`, `gqsp_phases_inlfft`, `gqsp_response`,
  `gqsp_hamiltonian_phases`；复杂度 $O(d \log^2 d)$，实测 `d = 4096` 约 230 ms。
- **通用 QSVT 目标库 (`qspnlft.targets`)**：新增 `inversion`, `sign`, `filter`,
  `gibbs`（防溢出）, `gaussian` 及自定义 `callable` / 系数数组构建器。
- **`find_phases` 泛化**：默认切换至 `method="inlfft"`，统一支持 `inlfft` /
  `prony` / `bessel_lbfgs` / `gqsp`，并统一 `info['scale']` 为除数语义。
- **`qspnlft.verify` 增强**：向量化 `check_unitarity`，新增 `verify_qsp_response`
  与 `verify_gqsp_response`。
- **文档与示例**：更新 `README.md`、`docs/api.md`、`docs/tutorial.md`，新增
  `notebooks/04_qsvt_inlfft_and_gqsp.ipynb`，修复 README License 标注为 `MIT`。

### v0.2.1 (2026-08-16) — release gate remediation

- Gate conventions (`W_t` vs `W_x`) documented, Prony `d > 160` `UserWarning`,
  `eps` clarification, `nlft_init(tau, n)` length semantics note, A2 data note.

### v0.2.0 (2026-08-16) — numerical hardening (phase 2)

- Explicit-length `n` parameter on `nlft_forward` / `inverse_nlft`,
  `verify_roundtrip` diagnostics, `_phase_locked` / `_est_roundtrip_error`.

## Docs & Notebooks

- [docs/tutorial.md](docs/tutorial.md) — 5 分钟上手（QSP / QSVT / GQSP）
- [docs/api.md](docs/api.md) — 完整 API 参考
- [docs/literature_survey.md](docs/literature_survey.md) — 2017–2026 文献调研与路线图
- [docs/qiskit_integration.md](docs/qiskit_integration.md) — Qiskit 电路集成验证
- `notebooks/01_quickstart.ipynb` .. `04_qsvt_inlfft_and_gqsp.ipynb`

## Tests

```bash
python3 -m pytest tests/ -q
# or standalone without pytest:
python3 tests/test_smoke.py
python3 tests/test_inlfft.py
python3 tests/test_targets.py
```

## References

- QSP_NLFT_v2 paper (companion): NLFT-guided initialization for QSP phase factors
- A. Gilyén, Y. Su, G. H. Low, N. Wiebe, *Quantum singular value transformation and beyond*, STOC 2019
- L. Ying, *Stable factorization for phase factors of quantum signal processing*, Quantum 6, 842 (2022); [arXiv:2202.02671](https://arxiv.org/abs/2202.02671)
- D. Motlagh, N. Wiebe, *Generalized quantum signal processing*, PRX Quantum 5, 020368 (2024); [arXiv:2308.01501](https://arxiv.org/abs/2308.01501)
- M. Alexis, L. Lin, G. Mnatsakanyan, C. Thiele, J. Wang, *Infinite quantum signal processing for arbitrary Szegő functions* (2024); [arXiv:2407.05634](https://arxiv.org/abs/2407.05634)
- L. Laneve, *Generalized Quantum Signal Processing and Non-Linear Fourier Transform are equivalent*, Quantum (2025); [arXiv:2503.03026](https://arxiv.org/abs/2503.03026)
- H. Ni, R. Sarkar, L. Ying, L. Lin, *Stable inverse nonlinear fast Fourier transform on SU(2) with applications to quantum signal processing* (2025/2026); [arXiv:2505.12615](https://arxiv.org/abs/2505.12615)

## License

MIT (see [LICENSE](LICENSE) and `pyproject.toml`).
