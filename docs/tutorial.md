# pyqsp-nlft 5 分钟上手

> 目标：从安装到跑通第一个 QSP 相位求解，5 分钟。

## 1. 安装

```bash
# 发布后（PyPI）
pip install pyqsp-nlft

# 当前（源码）
cd company/pyqsp-nlft
pip install -e .
```

依赖仅 `numpy` + `scipy`（纯 CPU，零硬件依赖，Python ≥3.9）。

## 2. 第一个相位序列

```python
import qspnlft
import numpy as np

# 求解 Hamiltonian 模拟 e^{-iτ·sinθ} 的 QSP 相位（τ=0.5, 阶数 8）
phi_prony, info = qspnlft.find_phases(
    "hamiltonian", degree=8, method="prony", tau=0.5, return_info=True
)
print(f"相位个数: {len(phi_prony)} (degree+1 = 9)")
print(f"scale (Ying 稳定性缩放): {info['scale']:.6f}")
print(f"parity: {info['parity']}")
print("φ =", np.round(phi_prony, 6))
```

输出（机器精度，确定性）：
```
相位个数: 9  (degree+1 = 9)
scale (Ying 稳定性缩放): 3.3333330760534845
parity: even
φ = [ 0.570256 -0.010096 -0.020597  0.01306  -0.285453  0.006079  0.020497  0.010096  1.5708  ]
```

## 3. 第二种方法：Bessel 初始化 + L-BFGS

论文核心卖点：用解析初始化 `φ_k = 2·arctan(J_k(τ))` 替代 5 次随机重启，
**1 次确定性初始化达到随机重启最优值**。

```python
phi_bfgs, info2 = qspnlft.find_phases(
    "hamiltonian", degree=8, method="bessel_lbfgs", tau=0.5, return_info=True
)
print(f"相位个数: {len(phi_bfgs)} (degree = 8)")
print(f"final loss: {info2['loss']:.6e}")
print(f"迭代次数: {info2['nit']}")
```

输出：
```
相位个数: 8  (degree = 8)
final loss: 1.352648542633504e-05
迭代次数: 16
```

> ⚠️ **长度语义**：`method='prony'` 返回 d+1 个相位（含 φ₀），`method='bessel_lbfgs'` 返回 d 个相位。

## 4. 验证相位

```python
from qspnlft import verify_qsp_phases
from qspnlft.verify import check_unitarity

# Prony 相位代回 QSP 响应，与理论目标对比
err = verify_qsp_phases(phi_prony, tau=0.5, d=8, parity='even')
print(f"Prony 最大误差 (vs cos(τ·cos t)/scale): {err:.2e}")
# → 1.57e-13（机器精度）

# 酉性检查（QSP 电路对任意 t 都是酉的）
print(f"酉性偏差: {check_unitarity(phi_prony):.2e}")
# → 2.00e-15
```

## 5. 常用场景速查

| 场景 | 代码 |
|------|------|
| 机器精度直接分解（推荐） | `find_phases("hamiltonian", degree=d, method="prony", tau=τ)` |
| 解析初始化 + 精调（论文卖点） | `find_phases("hamiltonian", degree=d, method="bessel_lbfgs", tau=τ)` |
| 大 τ（τ≥5）归一化初始化 | `find_phases(..., method="bessel_lbfgs", tau=8.0, normalized=True)` |
| 大阶数（d>96） | `find_phases(..., method="prony", tau=τ)`（d≤160，超界警告） |
| 复 γ NLFT roundtrip（外函数良态） | 已修复共轭不一致，机器精度；见 [literature_survey.md](literature_survey.md) |

## 6. 下一步

- `notebooks/01_quickstart.ipynb`：完整快速上手（含可视化）
- `notebooks/02_hamiltonian_simulation.ipynb`：τ 扫描、精度对比、误差预算选阶
- `notebooks/03_qiskit_integration.ipynb`：相位 → Qiskit 电路 → 模拟验证
- [api.md](api.md)：完整 API 参考
- [literature_survey.md](literature_survey.md)：2017–2026 文献调研、复数共轭修复验证与路线图
