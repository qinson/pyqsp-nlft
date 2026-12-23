# pyqsp-nlft API Reference

> pyqsp-nlft v0.2.1 · QSP 相位求解引擎 · 基于 QSP_NLFT_v2 论文（SU(2) NLFT 框架）

## 统一入口（推荐）

### `find_phases(target='hamiltonian', degree=8, method='prony', tau=None, **kwargs)`

求解 QSP 相位序列的**唯一公共入口**。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `target` | str | `'hamiltonian'` | 目标函数，当前支持 `'hamiltonian'`（cos(τ·sinθ)） |
| `degree` | int | 8 | 多项式阶数 d。⚠️ **长度语义**：`method='prony'` 返回 **d+1** 个相位；`method='bessel_lbfgs'` 返回 **d** 个相位（见下） |
| `method` | str | `'prony'` | `'prony'`（P4 确定性分解）或 `'bessel_lbfgs'`（P2 解析初始化 + P3 L-BFGS 精调） |
| `tau` | float | None | 演化时间参数 τ。**必填**（两 method 都需要） |

**method='prony' 的 kwargs**：
- `parity='even'|'odd'`：目标函数奇偶性（默认 even）
- `seed=42`：随机种子（make_b_coeffs）
- `scale=None`：稳定性缩放，None 时自动 `max(1, ‖a‖∞/0.30)`
- `eps=None`：正则化参数，**仅 d≥160 生效**（小 d 传入与 plain 位级相同，无保护）
- `return_info=False`：True 时返回 `(phi, info)`，info 含 `scale/parity/loss/nit` 等

**method='bessel_lbfgs' 的 kwargs**：
- `normalized=False`：是否用归一化 Bessel 初始化（τ≥5 建议 True）
- `maxiter=4000, ftol=1e-15`：L-BFGS 参数
- `return_info=False`：True 时返回 `(phi, info)`

**返回**：`phi`（ndarray，float）——QSP 相位序列。

**示例**：
```python
import qspnlft

# 方式 1：Prony 直接分解（确定性、机器精度）
phi_prony, info = qspnlft.find_phases("hamiltonian", degree=8, method="prony", tau=0.5, return_info=True)
# → 9 个相位（d+1），info['scale']≈3.33

# 方式 2：Bessel 初始化 + L-BFGS 精调（论文核心卖点）
phi_bfgs, info2 = qspnlft.find_phases("hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5, return_info=True)
# → 8 个相位（d），info2['loss']≈1.35e-5

# 大 τ 用归一化初始化
phi_big = qspnlft.find_phases("hamiltonian", degree=16, method="bessel_lbfgs", tau=8.0, normalized=True)
```

**精度边界**（详见 README Precision statement 与 [literature_survey.md](literature_survey.md)）：
- 实 γ / Bessel / 一般复 γ（`a*(z)` 满足外函数条件）：机器精度 ~1e-13~1e-19
- Prony d≤96：机器精度；d≤160：声明支持；d>160：抛 UserWarning（v0.3 建议转向 Weiss + INLFFT / Half Cholesky）
- 非外函数 / 大范数 γ（实或复）：浮点病态误差放大，触发 `RuntimeWarning`

---

## P1 正逆 NLFT 变换（`qspnlft.nlft`）

### `nlft_forward(gamma, n=None, trim=False)`
SU(2) NLFT 正变换：系数序列 `γ -> (a*(z), b(z))`（均为 `z^0..z^{n-1}` 正幂多项式）。

| 参数 | 说明 |
|------|------|
| `gamma` | 系数序列（实或复） |
| `n=None` | 显式长度；None 时默认 `len(gamma)`（`n=0` 返回空复数组） |
| `trim=False` | 是否裁剪尾部 `|系数|<1e-15`（默认 False 保长度，最少保留 1 项） |

返回 `(a, b)`（即 `(a*(z), b(z))`，已向量化为 $O(n^2)$）。

### `inverse_nlft(a, b, n=None)`
逆变换：`(a*(z), b(z)) -> γ`。补零/截断到请求长度 `n`。
**精度边界**：修复 `nlft_forward` 复数共轭后，实 γ、Bessel、公共相位复 γ 及满足外函数条件的一般复 γ 均可达到机器精度；仅当 `a*(z)` 在闭单位圆盘内有零点（如超大 `||γ||`）时出现浮点病态误差放大（实、复皆然，见 Ni et al. `arXiv:2505.12615v2` Theorem 5.5）。

### `verify_roundtrip(gamma, verbose=False, return_info=False)`
正逆变换 roundtrip 校验。当实测误差 `> 1e-8` 或非有限值时触发 `RuntimeWarning` 并返回
`info={'ill_conditioned': True, 'measured_error': err}`；否则 `info={}`。

---

## P2 Bessel 解析初始化（`qspnlft.init`）

### `nlft_init(tau, n)`
解析初始化：`φ_k = 2·arctan(J_k(τ))`，k=1..n。
⚠️ **参数 `n` = d（相位个数），不是 d+1**（与 `find_phases(degree=)` 的 1 偏移语义不同）。

### `nlft_init_normalized(tau, n, scale=3.0)`
归一化版本，τ≥5 时 `|J_k(τ)|` 可能超 1（超出 NLFT 系数单位圆），用
`φ_k = 2·arctan(J_k(τ)/max(1, scale·max|J_k|))` 归一化。

### `random_init(n, seed=42)`
随机基线（对照用，替代 5 次随机重启的对照组）。

---

## P3 L-BFGS 精调（`qspnlft.optimize`）

### `optimize_phases(phi0, tau, maxiter=4000, ftol=1e-15, n_pts=100)`
从初值出发做 L-BFGS 精调。返回 `(phi, info)`，info 含 `success/nit/time/final_loss`。

### `run_optimization(tau, n, init_fn, n_trials=5, max_time=30.0, **kwargs)`
多次启动优化（多随机重启对照）。论文结论：Bessel 解析初始化 1 次 = 5 次随机重启最优。

### `loss_function(phi, tau, x_pts)` / `cheb_nodes_first_kind(nx)`
loss 计算与 Chebyshev 节点。**门约定**：默认 W_t = RZ·W·RZ（Ying2022 约定）；
论文 Table II/III 用 W_x = H·R(φ/2)·H 约定，数值不可直接对比（库 loss 更优，见 README）。

---

## P4 Prony 分解（`qspnlft.prony`）

### `ying2022_phases(ca, d, seed=42, parity='even', verbose=False, eps=None)`
Ying2022 全流程 Prony 分解（奇偶 parity 全支持）。**支持边界 d≤160**（机器精度 d≤96），
d>160 抛 UserWarning。`eps` 正则化分支（Tikhonov，`εI+HᵀH`）仅大 d 生效。

### `prony_charpoly(ghat, d, parity='even')` / `prony_charpoly_reg(ghat, d, parity, eps)`
特征多项式求解（plain / 正则化）。`prony_charpoly_reg` 为 phase5_regsvd 的
`eps*I + HᵀH` 正则化 fallback。

### 辅助函数
- `make_b_coeffs(d, seed=42, parity='even')`：随机 b 系数（Ying 协议）
- `fourier_coeffs_g(ca, b_coeffs, n_coeffs, parity='even')`：g 的 Fourier 系数
- `build_pr(ca, b_coeffs, m, d, n_alpha_pts=4096, parity='even')`：构建 P/R 矩阵
- `layer_stripping_ying(p, r, d)`：Ying2022 层剥离递推

---

## 目标函数与验证（`qspnlft.targets` / `qspnlft.verify`）

### targets
- `target_hamiltonian(tau, x)`：cos(τ·sinθ)，θ=arccos(x)
- `target_cheb(tau, d, parity)`：Chebyshev 系数目标

### verify
- `verify_phases(phi, tau, d, parity, n_pts=400, scale=1.0)`：相位序列误差校验
- `verify_qsp_phases(phi, tau, d, parity='even', n_pts=400, scale=1.0)`：QSP 响应校验
- `check_unitarity(phi, n_pts=400)`：酉性偏差校验（~1e-15）
- `_phase_locked(gamma, tol=1e-10)`：复 γ 相位锁定检测（兼容保留，O(n)）

---

## 版本与变更

- **v0.1.0**（阶段 1）：代码收敛，统一 API，6 模块
- **v0.2.0**（阶段 2）：尾部裁剪修复（n/trim 参数）、复 γ 边界检测 + warning、README 精度声明表
- **v0.2.1**（闸门整改）：d>160 支持边界 warning、门约定文档化、A2 废弃数据标注、D1-D3 修复

## 相关文档
- [README.md](../README.md)：安装、快速上手、精度声明、门约定
- [tutorial.md](tutorial.md)：5 分钟上手
- [literature_survey.md](literature_survey.md)：2017–2026 文献调研、复数共轭修复验证与路线图
- notebooks/：01 快速上手、02 Hamiltonian 模拟、03 Qiskit 集成
