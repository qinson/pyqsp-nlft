# pyqsp-nlft 5 分钟上手

> 目标：从安装到跑通哈密顿量模拟、QSVT 目标与 GQSP 相位求解，5 分钟。

## 1. 安装

```bash
# 发布后（PyPI）
pip install pyqsp-nlft

# 当前（源码）
git clone https://github.com/qinson/pyqsp-nlft.git
pip install -e ./pyqsp-nlft
```

依赖仅 `numpy` + `scipy`（纯 CPU，零硬件依赖，Python ≥ 3.10）。

## 2. 默认求解器：Weiss FFT + INLFFT（支持大阶数）

`find_phases` 默认使用 `method="inlfft"`（$O(d \log^2 d)$，稳定支持 $d \gg 1000$）：

```python
import numpy as np
from qspnlft import (
    find_phases,
    target_hamiltonian_cos,
    verify_qsp_response,
    check_unitarity,
)

phi, info = find_phases("hamiltonian", degree=64, tau=10.0, return_info=True)
err, _, _ = verify_qsp_response(
    phi, lambda x: target_hamiltonian_cos(10.0, x, "even"), scale=info["scale"]
)
print(f"相位个数: {len(phi)}, scale: {info['scale']:.4f}, 误差: {err:.2e}")
print(f"酉性偏差: {check_unitarity(phi):.2e}")
```

## 3. 内置 QSVT 目标（inversion / sign / filter / gibbs / gaussian）

```python
from qspnlft import (
    find_phases,
    list_targets,
    target_sign,
    target_filter,
    target_gibbs,
    target_gaussian,
    verify_qsp_response,
)

print("内置目标:", list_targets())

# 矩阵求逆：在 [1/kappa, 1] 上逼近 1 / (2 * kappa * scale * x)
phi_inv, info_inv = find_phases("inversion", degree=101, kappa=5.0, epsilon=1e-4, return_info=True)
err_inv, resp, tgt = verify_qsp_response(
    phi_inv, lambda x: 1.0 / (2.0 * 5.0 * x), scale=info_inv["scale"], domain=(0.2, 1.0)
)
print(f"inversion abs err on [0.2, 1]: {err_inv:.2e}")

# 符号函数 / 阶跃滤波（奇）
phi_sgn, info_sgn = find_phases("sign", degree=121, k=10.0, return_info=True)
err_sgn, _, _ = verify_qsp_response(phi_sgn, lambda x: target_sign(x, 10.0), scale=info_sgn["scale"])
print(f"sign err: {err_sgn:.2e}")

# 带通窗滤波（偶）
phi_flt, info_flt = find_phases("filter", degree=120, mu=0.5, k=10.0, return_info=True)
err_flt, _, _ = verify_qsp_response(phi_flt, lambda x: target_filter(x, 0.5, 10.0), scale=info_flt["scale"])
print(f"filter err: {err_flt:.2e}")

# 高斯谱滤波（偶）
phi_gau, info_gau = find_phases("gaussian", degree=64, beta=10.0, return_info=True)
err_gau, _, _ = verify_qsp_response(phi_gau, lambda x: target_gaussian(x, 10.0), scale=info_gau["scale"])
print(f"gaussian err: {err_gau:.2e}")
```

## 4. GQSP：单电路实现复演化与混奇偶目标

```python
from qspnlft import find_phases, target_gibbs, verify_gqsp_response

# 1) 直接合成复演化 e^{-i * tau * x}
(psi_h, phi_h), info_h = find_phases(
    "hamiltonian", degree=64, method="gqsp", tau=10.0, return_info=True
)
err_h, _, _ = verify_gqsp_response(
    psi_h, phi_h, lambda x: np.exp(-1j * 10.0 * x),
    scale=info_h["scale"], shift_k=info_h["shift_k"],
)
print(f"GQSP hamiltonian err: {err_h:.2e}, scale: {info_h['scale']:.4f}")

# 2) 单电路实现混奇偶 Gibbs 函数 exp(-beta * (x + 1))
(psi_g, phi_g), info_g = find_phases(
    "gibbs", degree=96, method="gqsp", beta=5.0, return_info=True
)
err_g, _, _ = verify_gqsp_response(
    psi_g, phi_g, lambda x: target_gibbs(x, 5.0),
    scale=info_g["scale"], shift_k=info_g["shift_k"],
)
print(f"GQSP gibbs err: {err_g:.2e}")
```

## 5. 自定义函数与系数数组

```python
# 实 Chebyshev 系数数组（自动推断 degree 与奇偶性）
c_even = np.array([0.2, 0.0, -0.4, 0.0, 0.15])
phi_c, info_c = find_phases(c_even, return_info=True)
err_c, _, _ = verify_qsp_response(phi_c, c_even, scale=info_c["scale"])
print(f"coeffs err: {err_c:.2e}, scale: {info_c['scale']}")

# 单位圆复函数（GQSP，支持任意阶数）
fn_uc = lambda z: 0.25 + 0.3j * z - 0.15 * z**2 + 0.2j * z**3
(psi_u, phi_u), info_u = find_phases(
    fn_uc, degree=3, method="gqsp", domain="unit_circle", return_info=True
)
err_u, _, _ = verify_gqsp_response(
    psi_u, phi_u, fn_uc, scale=info_u["scale"], domain="unit_circle"
)
print(f"unit-circle GQSP err: {err_u:.2e}")
```

## 6. 论文基线方法：Prony 与 Bessel + L-BFGS

```python
from qspnlft import find_phases, verify_qsp_phases

# Prony 直接分解（d <= 96 机器精度，返回 d+1 个相位）
phi_prony, info_p = find_phases(
    "hamiltonian", degree=8, method="prony", tau=0.5, return_info=True
)
err_p, _, _ = verify_qsp_phases(phi_prony, tau=0.5, d=8, parity="even", scale=info_p["scale"])
print(f"Prony err: {err_p:.2e}, scale: {info_p['scale']:.4f}")

# Bessel 解析初始化 + L-BFGS 精调（仅 hamiltonian，返回 d 个相位）
phi_bfgs, info_b = find_phases(
    "hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5, return_info=True
)
print(f"Bessel+L-BFGS len={len(phi_bfgs)}, loss={info_b['loss']:.3e}, nit={info_b['nit']}")
```

> ⚠️ **长度语义**：`inlfft` / `prony` / `gqsp` 返回 `degree + 1` 个参数；`bessel_lbfgs` 返回 `degree` 个相位。

## 7. 常用场景速查

| 场景 | 代码 |
|------|------|
| 哈密顿量 QSP（任意阶数，默认） | `find_phases("hamiltonian", degree=d, tau=τ)` |
| 复演化 / 混奇偶目标（单电路） | `find_phases(target, degree=d, method="gqsp", ...)` |
| 矩阵求逆 / 符号 / 滤波 / 高斯 | `find_phases("inversion"\|"sign"\|"filter"\|"gaussian", degree=d, ...)` |
| 自定义系数数组 | `find_phases(coeffs)` 或 `find_phases(coeffs, method="gqsp")` |
| Prony 基线（`d <= 96`） | `find_phases("hamiltonian", degree=d, method="prony", tau=τ)` |
| Bessel 解析初始化 + 精调 | `find_phases("hamiltonian", degree=d, method="bessel_lbfgs", tau=τ, normalized=(τ>=5))` |

## 8. 下一步

- `notebooks/01_quickstart.ipynb`：完整快速上手（含可视化）
- `notebooks/02_hamiltonian_simulation.ipynb`：τ 扫描、精度对比、误差预算选阶
- `notebooks/03_qiskit_integration.ipynb`：相位 → Qiskit 电路 → 模拟验证
- `notebooks/04_qsvt_inlfft_and_gqsp.ipynb`：大阶数 INLFFT、QSVT 目标库、GQSP 与自定义函数演示
- [api.md](api.md)：完整 API 参考
- [literature_survey.md](literature_survey.md)：2017–2026 文献调研、复数共轭修复验证与路线图
