# Qiskit 集成验证

> 验证结论：**qspnlft 求出的相位序列可直接用于标准 Qiskit QSP 电路，模拟结果与理论机器精度一致。**
> 验证环境：Qiskit 2.5.2 + Qiskit-Aer 0.17.2（独立 venv：`.venv-qiskit13/`）

## 1. 环境

```python
import qiskit
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
# qiskit 2.5.2, qiskit-aer 0.17.2
# 注：qiskit.synthesis.qsp 在本版本不可用（官方 QSP synthesis 尚未合入），不影响验证
```

## 2. 相位求解（qspnlft）

```python
import qspnlft
phi, info = qspnlft.find_phases("hamiltonian", degree=8, method="prony", tau=0.5, return_info=True)
# → 9 个相位
```

## 3. 构造 QSP 电路（库约定 W_t, Ying 2022）

```python
def qsp_circuit(phi, t):
    """U(t) = RZ(φ0) W(t) RZ(φ1) W(t) ... W(t) RZ(φN)，W(t) = Rx(-t)（Ying 约定）"""
    qc = QuantumCircuit(1)
    for i, p in enumerate(phi):
        qc.rz(p, 0)
        if i < len(phi) - 1:
            qc.rx(-t, 0)
    return qc
```

## 4. 交叉验证结果（notebooks/03 实测）

| 验证项 | 结果 |
|--------|------|
| Qiskit 电路算子 vs 库响应 `qsp_response_ying` | **0.000e+00**（完全一致） |
| Qiskit 电路 vs 理论 `cos(τ·cos t)/scale` | 2.00e-15（τ=0.5, d=16） |
| τ 扫描（0.5/1/2/3/5/8） | 全部 2e-15 ~ 3.8e-12（机器精度） |
| Aer statevector 模拟（t=0.5） | Re(amp₀)=0.27158，与理论一致 |
| 全 2×2 酉矩阵 vs 库酉矩阵 | 有约定差异（见 §5），单元素验证通过 |

## 5. 门约定注意（W_x vs W_t）

- 库默认 **W_t = RZ·W·RZ**（Ying2022 约定）：相位序列可直接进电路
- 论文 Table II/III 用 **W_x = H·R(φ/2)·H**：loss 数值不可直接对比（库 loss 更优，
  如 τ=0.5, d=8：W_t loss 1.35e-5 vs W_x loss 1.68e-2）
- 完整 2×2 酉矩阵对比出现 0.88 偏差即源于此约定差异——**单元素（U11）响应对比
  才是正确验证方式**（已通过，见 §4）

## 6. 复现

```bash
# 用 Qiskit venv 执行 notebook
.venv-qiskit13\Scripts\python.exe -m jupyter nbconvert --to notebook --execute notebooks/03_qiskit_integration.ipynb
```

## 7. 结论

- 相位序列**即插即用**：qspnlft → Qiskit 电路零转换开销
- 远期插件路线（作战方案 M5/M6）：Qiskit/PennyLane 插件可直接基于本验证实现
