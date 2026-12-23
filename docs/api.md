# pyqsp-nlft API Reference

> pyqsp-nlft v0.3.0 · QSP / QSVT / GQSP 相位求解引擎（基于 SU(2) NLFT 框架）

## 统一入口（推荐）

### `find_phases(target='hamiltonian', degree=None, method='inlfft', tau=None, **kwargs)`

求解 QSP、QSVT 或 GQSP 相位序列的**统一公共入口**。

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `target` | `str \| callable \| array_like` | `'hamiltonian'` | 内置目标名（见 `list_targets()`）、自定义函数 `f(x)`（或 `domain='unit_circle'` 时的 `f(z)`）、或一维系数数组（QSP 用实 Chebyshev 系数，GQSP 用复多项式系数） |
| `degree` | `int \| None` | `None` | 多项式阶数 `d`。传系数数组时默认 `len(target)-1`（显式传入时必须一致）；否则奇目标（`'inversion'`, `'sign'`）默认 `9`，其余默认 `8`。<br>⚠️ **长度语义**：`'inlfft'`, `'prony'`, `'sym_lbfgs'`, `'gqsp'` 返回长度 **`d+1`**；`'bessel_lbfgs'` 返回长度 **`d`**（与 `nlft_init(tau, d)` 一致） |
| `method` | `str` | `'inlfft'` | `'inlfft'`（P5 默认）、`'prony'`（P4）、`'bessel_lbfgs'`（P2+P3，仅 `'hamiltonian'`）、`'sym_lbfgs'`（P3 对称降维伴随 L-BFGS）、`'gqsp'`（P5 复数/混奇偶） |
| `tau` | `float \| None` | `None` | 哈密顿量演化时间参数（`target='hamiltonian'` 时必填） |

#### 内置目标及参数（`list_targets()`）

| 目标名 | 数学形式 | 支持奇偶性（默认） | 必填参数 | 可选参数 |
|--------|----------|-------------------|----------|----------|
| `'hamiltonian'` | `cos(τx)` / `sin(τx)`（GQSP：`e^{-iτx}`） | `even`, `odd`（默认 `even`） | `tau` | — |
| `'inversion'` | `(1 - e^{-γx²}) / (2κx)`，`γ=κ² ln(1/ε)` | `odd` | `kappa` | `epsilon=1e-4` |
| `'sign'` | `erf(kx)` | `odd` | — | `k=10.0` |
| `'filter'` | `0.5·(erf(k(x+μ)) - erf(k(x-μ)))` | `even` | — | `mu=0.5`, `k=10.0` |
| `'gibbs'` | `e^{-β(x+1)}`（QSP 奇/偶投影，GQSP 完整函数） | `even`, `odd`（默认 `even`） | `beta` | — |
| `'gaussian'` | `e^{-βx²}` | `even` | `beta` | — |

> 参数名区分：`'inversion'` 的近似误差参数为 **`epsilon`**，不与 Prony 正则化 **`eps`** 或 Weiss FFT 尾范数容差 **`tol`** 冲突。

#### 各 `method` 的关键字参数

- **`method='inlfft'`**（默认）：
  - `parity=None`（`'even'` / `'odd'`；自定义可调用对象混奇偶且 `parity=None` 时抛出 `ValueError`，可显式传 `parity` 投影或改用 `'gqsp'`）
  - `scale=None`（默认自动 `max(1, ‖a‖∞/0.99)`）
  - `tol=1e-13`（Weiss FFT 尾范数容差）
  - `return_info=False`
- **`method='prony'`**：
  - `parity=None`（`'even'` / `'odd'`；`'hamiltonian'` 默认 `'even'`）
  - `seed=42`（`make_b_coeffs` 随机种子）
  - `scale=None`（默认自动 `max(1, ‖a‖∞/0.30)`）
  - `eps=None`（Tikhonov 正则化参数，仅 `d>=160` 生效）
  - `return_info=False`
  - > 对于非 `'hamiltonian'` 的奇目标，`find_phases` 会自动对传入 `ying2022_phases` 的系数取负，以抵消其内部 `phi[0] += pi` 导致的符号翻转，保证响应一致为 `+target / scale`。
- **`method='bessel_lbfgs'`**（仅 `target='hamiltonian'`）：
  - `normalized=False`（`τ>=5` 建议 `True`）
  - `maxiter=4000`, `ftol=1e-15`, `gtol=1e-12`
  - `use_grad=True`（默认启用 $O(n \cdot N_x)$ 精确伴随解析梯度；`False` 退回有限差分）
  - `symmetric=False`（`True` 时对称降维优化一半参数）
  - `return_info=False`
- **`method='sym_lbfgs'`**：
  - `parity=None`, `phi0=None`（可传完整长度 `d+1` 或缩减长度 `d//2+1`；默认使用线性化对称 NLFT 初值）
  - `scale=None`（默认自动 `max(1, ‖a‖∞/0.99)`；近全相干平顶目标如高幅 `sign` 可传更大 `scale`、`phi0=qsp_phases_inlfft(...)` 热启动或直接用 `'inlfft'`）
  - `n_pts=None`（默认 `(0, π/2)` 上取 `d//2+1` 个 Chebyshev 角度节点）
  - `maxiter=1000`, `gtol=1e-13`, `maxcor=20`
  - `return_info=False`
- **`method='gqsp'`**：
  - `scale=None`（默认自动 `max(1, ‖P‖∞/0.99)`）
  - `tol=1e-13`（Weiss FFT 尾范数容差）
  - `convention='nlft'`（`'nlft'` 或 `'motlagh_wiebe'`）
  - `domain='interval'`（`'interval'` 时 `callable` 定义在 `[-1, 1]` 且需偶数 `degree`；`'unit_circle'` 时定义在 `|z|=1` 且允许任意 `degree >= 0`）
  - `return_info=False`

#### 返回值与统一 `scale` 语义

- QSP 方法（`'inlfft'`, `'prony'`, `'bessel_lbfgs'`, `'sym_lbfgs'`）：返回 `phi`（或 `(phi, info)`）。
- GQSP 方法（`'gqsp'`）：返回 `(psi, phi)`（或 `((psi, phi), info)`）。
- 所有直接分解方法（`'inlfft'`, `'prony'`, `'gqsp'`）与 `'sym_lbfgs'` 的 `info['scale']` 统一为**除数语义**：电路实现 `target / info['scale']`。GQSP 的 `info` 同时包含 `effective_scale = 1 / scale` 与 `shift_k`。

---

## P1 正逆 NLFT 变换（`qspnlft.nlft`）

### `nlft_forward(gamma, n=None, trim=False)`
SU(2) NLFT 正变换（$O(n^2)$ 向量化）：`γ -> (a*(z), b(z))`（`z^0..z^{n-1}` 正幂多项式）。`trim=True` 恢复旧版 `<1e-15` 尾部裁剪。

### `inverse_nlft(a, b, n=None)`
层剥离逆变换：`(a*(z), b(z)) -> γ`。修复 `nlft_forward` 复数共轭后，满足外函数条件的实/复 `γ` 均可达到机器精度（见 Ni et al., `arXiv:2505.12615v2`, Theorem 5.5）。

### `verify_roundtrip(gamma, verbose=False, return_info=False)`
正逆变换 roundtrip 校验。当误差 `> 1e-8` 或非有限时发出 `RuntimeWarning` 并返回 `info={'ill_conditioned': True, 'measured_error': err}`。

---

## P2 Bessel 解析初始化（`qspnlft.init`）

- `nlft_init(tau, n)`：`φ_k = 2·arctan(J_k(τ))`，`k=1..n`（⚠️ `n` 为相位个数，非 `d+1`）。
- `nlft_init_normalized(tau, n, scale=3.0)`：适用于 `τ>=5` 的归一化初始化。
- `random_init(n, seed=42)`：随机基线初始化。

---

## P3 伴随解析梯度 L-BFGS 与对称 QSP（`qspnlft.optimize`）

### `optimize_phases(phi0, tau, maxiter=4000, ftol=1e-15, n_pts=100, *, use_grad=True, symmetric=False, gtol=1e-12)`
从初值出发做 L-BFGS-B 精调（默认启用精确 $O(n \cdot N_x)$ 伴随解析梯度），返回字典：
`{'phi': ndarray, 'loss': float, 'nit': int, 'nfev': int, 'time_s': float, 'success': bool}`。

### `run_optimization(tau, n, init_fn, n_trials=5, max_time=30.0, **kwargs)`
多次启动优化（支持 `use_grad=True`, `symmetric=False`, `maxiter`, `ftol`, `gtol`），返回 `(best_loss, best_phi, total_time)`。

### `optimize_symmetric_phases(target, degree=None, *, parity=None, phi0=None, scale=None, n_pts=None, maxiter=1000, gtol=1e-13, maxcor=20, **target_kwargs)`
对称 QSP 降维伴随 L-BFGS-B（仅优化 `d // 2 + 1` 个参数，节点位于 `(0, π/2)`），返回：
`{'phi', 'loss', 'max_err', 'nit', 'nfev', 'time_s', 'success', 'scale', 'parity', 'target', 'degree'}`。

### 解析梯度与对称 QSP 辅助函数
- `qsp_response_and_jacobian(phi, t)`：单次前向+反向伴随返回 `(resp, jac)`（`jac` 形状 `(N, n)`）。
- `loss_and_grad(phi, tau, x_pts, *, target_vals=None, mode='mse')`：返回 `(loss, grad)`（支持 `'mse'` / `'half_sse'`）。
- `pack_symmetric_phases(phi)` / `unpack_symmetric_phases(phi_red, n)`：对称相位压缩与展开。
- `symmetric_loss_and_grad(phi_red, n, t_pts, target_vals, *, mode='mse')`：对称降维损失与折叠梯度。
- `symmetric_qsp_init(cheb_coeffs_or_n, parity=None)`：传整数 `n` 返回 Dong et al. (2021) 固定初值 `[π/4, 0, …, 0, π/4]`；传 Chebyshev 系数数组返回一阶线性化对称 NLFT 初值。
- `loss_function(phi, tau, x_pts)` / `cheb_nodes_first_kind(nx)` / `qsp_response(phi, x)`：保留导出（`qsp_response` 已复用向量化 `qsp_response_fast`；默认 `W_t` 约定差异见 `README.md`）。

---

## P4 Prony 分解（`qspnlft.prony`）

- `ying2022_phases(ca, d, seed=42, parity='even', verbose=False, eps=None)`：Ying 2022 全流程 Prony 分解。声明支持 `d <= 160`（机器精度 `d <= 96`），`d > 160` 发出 `UserWarning`。
- `prony_charpoly(ghat, d, parity='even')` / `prony_charpoly_reg(ghat, d, parity, eps)`：特征多项式（普通 / Tikhonov 正则化）。
- 辅助函数：`make_b_coeffs`, `fourier_coeffs_g`, `build_pr`, `layer_stripping_ying`, `target_cheb`, `cheb_eval`, `eval_trig`, `eval_target`, `qsp_response_ying`, `check_unitarity`, `verify_phases`。

---

## P5 Weiss FFT + INLFFT 与 GQSP（`qspnlft.inlfft`）

基于 Ni, Sarkar, Ying & Lin (`arXiv:2505.12615v2`) 与 Weiss FFT 外函数构造，时间复杂度 $O(n \log^2 n)$。

| 函数 | 签名 | 说明 |
|------|------|------|
| `nlft_forward_fast` | `(gamma, n=None)` | 分治 + FFT 正变换 `γ -> (a*(z), b(z))` |
| `inverse_nlft_fast` | `(a_star, b, n=None)` | 分治 + FFT 复数 INLFFT `(a*(z), b(z)) -> γ` |
| `weiss_complementary` | `(b_coeffs, tol=1e-13, max_N=1<<22, return_info=False)` | 自适应 FFT 网格构造唯一外函数互补多项式 `a*(z)` |
| `qsp_response_fast` | `(phi, t)` | 向量化标量递推求值 `U_11(t)`（无 `einsum` 开销） |
| `qsp_phases_inlfft` | `(cheb_coeffs, parity=None, tol=1e-13, return_info=False)` | 对称 QSP 相位求解（利用对称性仅分解一半层） |
| `gqsp_phases_inlfft` | `(poly_coeffs, tol=1e-13, convention='nlft', return_info=False)` | 任意复多项式 `P(z)` 的 GQSP 旋转角 `(psi, phi)` |
| `gqsp_response` | `(psi, phi, z, convention='nlft', return_matrix=False)` | 在单位圆点 `z` 上求值 GQSP 响应或完整 2×2 酉矩阵 |
| `gqsp_hamiltonian_phases` | `(tau, degree, scale=0.99, tol=1e-13, convention='nlft', return_info=False)` | 直接合成复演化 `e^{-iτ cos t}`（`info['effective_scale']` 为乘数） |

GQSP 约定：
- `'nlft'`：目标多项式位于 `U[0, 1]`。
- `'motlagh_wiebe'`：右乘固定门 `S = [[0, -1], [1, 0]]`，目标多项式位于 `U[0, 0]`。

---

## 通用目标库（`qspnlft.targets`）

### 注册表与构建器
- `TARGETS`：目标元信息字典（保留 `'hamiltonian'` 与 `'hamiltonian_cheb'`，新增 `'inversion'`, `'sign'`, `'filter'`, `'gibbs'`, `'gaussian'`）。
- `list_targets()`：返回 `['hamiltonian', 'inversion', 'sign', 'filter', 'gibbs', 'gaussian']`。
- `build_target_cheb(target, degree, parity=None, **params)` -> `(ca, resolved_parity, meta)`。
- `build_target_laurent(target, degree, domain='interval', **params)` -> `(poly_coeffs, shift_k, meta)`。

### 逼近与范数工具
- `cheb_coefficients(fn, degree, parity=None, n_pts=None)`：FFT 计算 `fn(x)` 的 Chebyshev 系数 `c_0..c_d`。
- `cheb_max_norm(coeffs, n_pts=None)`：IFFT 估计 `[-1, 1]` 上的无穷范数。
- `laurent_coefficients(fn_theta, degree, n_pts=None)`：计算偶数阶 `degree=2K` 的移位 Laurent 系数与 `shift_k=K`。
- `poly_unit_circle_max_norm(poly_coeffs, n_pts=None)`：零填充 IFFT 估计单位圆上的无穷范数。

### 内置目标求值函数
- `target_hamiltonian(tau, x)`：`cos(τ sin θ)`（`θ = arccos x`，L-BFGS 约定）。
- `target_hamiltonian_cos(tau, x, parity='even')`：`cos(τx)` / `sin(τx)`。
- `target_inversion(x, kappa, epsilon=1e-4)`：带尺度不变 Taylor 保护的正则化矩阵求逆。
- `target_sign(x, k=10.0)`：`erf(kx)`。
- `target_filter(x, mu=0.5, k=10.0)`：带通窗滤波。
- `target_gibbs(x, beta, parity=None)`：防溢出的 `exp(-β(x+1))`（支持 `None` / `'even'` / `'odd'`）。
- `target_gaussian(x, beta)`：`exp(-βx²)`。
- `target_cheb(tau, d, parity)` / `cheb_nodes_first_kind(nx)`：保留导出。

---

## 验证工具（`qspnlft.verify`）

- `check_unitarity(phi, n_pts=1024, tau=None, d=None, parity='even', scale=1.0)`：已向量化的 QSP 相位酉性检查。
- `verify_qsp_phases(phi, tau, d, parity='even', n_pts=400, scale=1.0)`：返回 `(err, response, target)`（哈密顿量专用）。
- `verify_qsp_response(phi, target, n_pts=400, scale=1.0, domain=None)`：验证任意可调用函数或 Chebyshev 系数数组（支持 `domain=(x_min, x_max)`）。
- `verify_gqsp_response(psi, phi, target, n_pts=400, scale=1.0, shift_k=0, convention='nlft', domain='interval')`：验证 GQSP 回路响应。
- `verify_roundtrip(gamma, verbose=False, return_info=False)`：NLFT 正逆变换往返验证。

---

## 相关文档

- [README.md](../README.md)：安装、快速上手、基准对比、精度声明与门约定
- [tutorial.md](tutorial.md)：5 分钟上手（QSP / QSVT / GQSP）
- [literature_survey.md](literature_survey.md)：2017–2026 文献调研与路线图
- [qiskit_integration.md](qiskit_integration.md)：Qiskit 电路集成验证
- `notebooks/`：`01_quickstart.ipynb`, `02_hamiltonian_simulation.ipynb`, `03_qiskit_integration.ipynb`, `04_qsvt_inlfft_and_gqsp.ipynb`
