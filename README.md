# pyqsp-nlft

[![CI](https://github.com/qinson/pyqsp-nlft/actions/workflows/ci.yml/badge.svg)](https://github.com/qinson/pyqsp-nlft/actions/workflows/ci.yml)

**QSP phase solving engine** — companion code of the QSP_NLFT_v2 paper.

Turn the hardest step of quantum algorithm design — QSP phase solving —
from a black-box multi-restart optimization into *analytical
initialization + deterministic factorization*.

Pure NumPy + SciPy, CPU only. No quantum hardware, no JAX/TF, no GPU.

## Install

```bash
pip install pyqsp-nlft          # once published
# or from source:
pip install -e .
```

Requires Python >= 3.10, NumPy >= 1.24, SciPy >= 1.10.

## Quick start

```python
from qspnlft import find_phases

# Method 1: Prony direct factorization (Ying 2022) — machine precision for d <= 96
phi = find_phases("hamiltonian", degree=8, method="prony", tau=0.5)

# Method 2: Bessel-guided init + L-BFGS refinement (paper's speedup story)
phi = find_phases("hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5)
```

`phi` is a real phase sequence `{phi_0 ... phi_d}` for the QSP circuit

```
U(t) = RZ(phi0) e^{itX} RZ(phi1) ... e^{itX} RZ(phid)
```

with `a(t) = Re(U_11(t)) ≈ cos(tau sin theta)`, `theta = arccos x`.

## Pipelines

| # | Module | What | Status |
|---|--------|------|--------|
| P1 | `qspnlft.nlft` | SU(2) NLFT forward/inverse (layer stripping) | machine precision (~1e-16 roundtrip) |
| P2 | `qspnlft.init` | Bessel-guided init `phi_k = 2 arctan(J_k(tau))` (naive + normalized) | paper: 2.7–15.4x speedup vs 5 random restarts |
| P3 | `qspnlft.optimize` | L-BFGS second-order refinement with iteration/time stats | converges in 4–5 iterations |
| P4 | `qspnlft.prony` | Prony direct factorization (Ying 2022, even/odd parity) + regularized fallback | d <= 96: 1e-13..1e-15 |

## Gate conventions（门约定）

**两种 QSP 门约定并存，数值不可直接互相比较——这是设计使然，不是 bug。**

| 约定 | 电路 | 本库使用处 | 数值量级（τ=0.5, n=8 例） |
|------|------|-----------|--------------------------|
| **W_t**（Ying2022 约定） | `U = RZ(φ₀)·W·RZ(φ₁)···W·RZ(φ_d)`，`W = e^{itX}`，`a(t)=Re U₁₁(t)` | **库优化管线默认**（`qspnlft.optimize`、`qsp_response_ying`、Prony 全链路 Table V/Fig 5a、phase4/phase5 JSON、regsvd） | loss ≈ **1.35e-5**（更优） |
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
stripping. Floating-point instability occurs only when `a*(z)` violates
the outer condition (zeros inside or near the unit disk, e.g. large
`||γ||`), affecting real and complex γ alike (per Ni et al.,
`arXiv:2505.12615v2`, Theorem 5.5). When the measured roundtrip error
exceeds `1e-8` (or is non-finite), `verify_roundtrip` emits a
`RuntimeWarning` and sets `{'ill_conditioned': True, 'measured_error': ...}`
in `return_info`.

| Scenario | Roundtrip accuracy | Boundary / conditions |
|----------|--------------------|-----------------------|
| Real γ (well-conditioned / Bessel) | 1e-16 .. 1e-19 | ✅ machine precision (standard QSP) |
| Bessel γ = J_k(τ), τ ∈ [0.5, 8] (paper core) | 1e-16 .. 1e-19 | ✅ machine precision; validated n ≤ 24 with the explicit-`n` API |
| Real γ, large n (n = 100) | 2.1e-14 | ✅ machine-precision scale |
| Complex γ, common phase line (r·e^{iθ}·ones, real·(1+iε)) | ~1e-16 | ✅ machine precision |
| General complex γ (independent phases, outer `a*(z)`) | ~1e-17 .. 1e-13 | ✅ machine precision after `nlft_forward` conjugation fix |
| Non-outer / large-norm γ (real or complex, zeros inside/near disk) | > 1e-8 (up to O(1)) | ⚠️ ill-conditioned — `RuntimeWarning` + `ill_conditioned` info |
| Prony (P4) d ≥ ~128 | ~1e-8 .. 1e-10 | ⚠️ degrades; d ≥ ~176 plain SVD collapses → use `eps=` fallback |

**Tail-trimming (v0.2.0 behaviour change):** `nlft_forward(gamma)` and
`inverse_nlft(a, b)` now take an explicit length parameter `n`
(default `n = len(gamma)` / `n = len(b)`) and **preserve the requested
length** — the legacy `<1e-15` tail pop-trimming is off by default.
This fixes the fast-decaying Bessel case (τ=0.5, n=16/24 previously
returned length 12 and `verify_roundtrip` crashed; now length `n`,
error ~1e-16..1e-19). Pass `trim=True` to `nlft_forward` to restore
legacy trimming; `inverse_nlft(a, b, n=n)` zero-pads to the requested
length.

```python
from qspnlft import nlft_forward, inverse_nlft, verify_roundtrip
from scipy.special import jv

n = 24
gamma = jv(np.arange(1, n + 1), 0.5)

err, gamma_rec = verify_roundtrip(gamma)     # length 24, err ~ 1e-19

a, b = nlft_forward(gamma, n=n)              # length-preserving
back = inverse_nlft(a, b, n=n)               # zero-padded to n
```

**Compatibility helpers:** `qspnlft.nlft._phase_locked` and
`_est_roundtrip_error` remain exported at package level for backward
compatibility and phase-lock inspection. See
[docs/literature_survey.md](docs/literature_survey.md) for the 2017–2026
literature survey, the `nlft_forward` conjugation fix derivation and
benchmarks, and the Weiss + INLFFT / Half Cholesky roadmap (milestone M3).

## Stability boundary (must-read)

| Degree d | Prony accuracy |
|----------|----------------|
| d <= 96  | machine precision (~1e-13..1e-15) |
| d ~ 128  | degrades to ~1e-8..1e-10 |
| d ~ 144  | ~1e-5..1e-7 |
| d >= 176 | plain SVD Prony collapses; use `eps=` regularization fallback |

**Declared support boundary（v0.2.1）**：`ying2022_phases` 声明支持 **d ≤ 160**
（机器精度仅保证 d ≤ 96）。`d > 160` 时发出 `UserWarning`：该域超出单次
SVD/单次 Tikhonov 的能力（即使 `eps=` 正则化也仅部分恢复精度——论文附录
regsvd 已证单次 Tikhonov 不恢复精度）；论文 §3c 声称 d≳170 需切换到
Ying2022 **迭代式 solver**（可达 d~1e4-1e5），该迭代式实现列入 **v0.3 路线图**。

**`eps` 参数（D3 澄清）**：正则化分支仅在**大 d（d ≥ 160）**生效。
小 d（d < 160）传入 `eps=` 与 plain 结果**位级相同**（Hankel 矩阵本已良态，
正则项 `eps·I` 不改变极小特征向量），**无保护作用**——不要在小 d 下
期望 `eps` 提升精度或“兜底”。

```python
phi = find_phases("hamiltonian", degree=180, method="prony", tau=0.5, eps=1e-10)  # d>160: UserWarning
```

## Reproducible data & deprecation (A2)

发布数据以**自洽的 pronyd + regsvd** 为准（Fig 5a / 附录 regsvd，与论文 JSON
位级一致、可复现）。论文 `phase5_expt_results.json` 的 **experiment_A 部分已判定
为废弃/矛盾数据，不随发布包分发**：其记录 d=128..256 全部 success=False (NaN)，
与 pronyd JSON 同点成功相矛盾（论文内部两个 JSON 互斥，见 PHASE3_REPORT.md
§3.2 A2 与 PHASE3.1_REPORT.md）。experiment_B（Fig 5b 大 τ 初始化质量）不受影响。
早期探索数据 `data_large_tau / data_no_finetune / data_speedup / data_convergence`
（error≈0.119 等）未被论文正文引用，仅作历史回归。

## Changelog

### v0.2.1 (2026-08-16) — release gate remediation（发布闸门整改）

- **Gate conventions（门约定）章节**：明确库优化管线默认 W_t = RZ·W·RZ
  （Ying2022）约定，论文 Table II/III 用 W_x = H·R(φ/2)·H 约定；库 loss 更优
  （τ=0.5 n=8: 1.35e-5 vs 论文 1.38e-3）是约定差异，附对照方法（C1/D1）。
- **支持边界声明（R1）**：`ying2022_phases` 声明 d ≤ 160（机器精度 d ≤ 96），
  d > 160 抛 `UserWarning`；迭代式 solver 列入 v0.3 路线图。
- **`eps` 参数澄清（D3）**：仅在大 d（d ≥ 160）生效；小 d 传 `eps` 与 plain
  位级相同，无保护作用。
- **`nlft_init(tau, n)` 语义加注（D2）**：`n` = d（相位数），非 N = d+1；
  API 文档区分 `find_phases(degree=)` 的长度语义（prony 返回 d+1 个相位，
  bessel_lbfgs 返回 d 个）。
- **A2 数据矛盾处理**：experiment_A 判定为废弃数据，不随发布包分发；
  发布数据以 pronyd + regsvd 为准（`tests/data/README.md` 同步说明）。
- 版本号 v0.2.0 → v0.2.1（patch 级，文档 + warning 变更）。

### v0.2.0 (2026-08-16) — numerical hardening (phase 2)

- **`nlft_forward(gamma, n=None, trim=False)` / `inverse_nlft(a, b, n=None)`**
  — explicit length parameter; default preserves length (no tail pop).
  Behaviour change vs v0.1.0: returned length is now always `n`
  (legacy `<1e-15` tail trimming available via `trim=True`). Fixes the
  τ=0.5, n=16/24 crash (length 12 → 24, roundtrip 1e-19).
- **`verify_roundtrip(gamma, verbose=False, return_info=False)`** —
  phase-lock detection; general complex γ now issues a `RuntimeWarning`
  with `est_error ~ O(|γ|²)` and (with `return_info=True`) returns
  `{'complex_unstable': True, 'est_error': ...}`.
- **`_phase_locked(gamma, tol=1e-10)`**, `_est_roundtrip_error(gamma)`
  exported (public API, O(n)); detection wired into `verify_roundtrip`.
- README precision statement table; new
  `docs/complex_gamma_diagnosis.md`.
- Tests: 15 → 34 (19 new P0 tests: tail-trimming regression, phase-lock
  detection, warning behaviour).

## Tests

```bash
python -m pytest tests/ -q
# or without pytest:
python tests/test_smoke.py
```

## References

- QSP_NLFT_v2 paper (companion): NLFT-guided initialization for QSP phase factors
- L. Ying, *Stable factorization for phase factors of quantum signal
  processing*, Quantum 6, 842 (2022); arXiv:2202.02671
- Ni et al., arXiv:2505.12615 (fast stable inverse NLFT, upstream/complementary)

## License

Apache-2.0
