# QSP / QSVT 相位求解与 SU(2) NLFT 文献调研

> 整理日期：2026-12-23 · 覆盖范围：2017–2026 年 12 月 · 面向 `pyqsp-nlft` v0.2.x → v0.3+ 架构决策

本文系统梳理量子信号处理（QSP）/ 量子奇异值变换（QSVT）/ 广义量子信号处理（GQSP）相位求解与 $\mathrm{SU}(2)$ 非线性傅里叶变换（NLFT）十年演进脉络、主流算法与开源生态对比，并记录本次对 `qspnlft.nlft.nlft_forward` 复数共轭不一致缺陷的定位与修复实测结果。

---

## 一、十年技术脉络：四代范式演进

### 第一代：奠基与代数求根（2017–2020）

- **Low & Chuang (PRL 118, 010501, 2017)** — *Optimal Hamiltonian simulation by quantum signal processing*  
  奠定 QSP 哈密顿量模拟框架，首次达到关于时间与精度的最优查询复杂度。
- **Gilyén, Su, Low & Wiebe (STOC 2019, pp. 193–204)** — *Quantum singular value transformation and beyond*  
  将 QSP 推广为统一矩阵算术框架 QSVT。
- **Haah (Quantum 3, 190, 2019)** — *Product decomposition of periodic functions in quantum signal processing*  
  给出周期函数乘积分解与层剥离算法，但分析要求 $O(d \log(d/\epsilon))$ 位高精度浮点，实际受限于高阶多项式求根病态性。
- **Chao, Ding, Gilyén, Huang & Szegedy (2020)** — *Finding angles for quantum signal processing with machine precision*  
  提出分治（halving）与剥离（carving）分解改进，但依然依赖高阶求根与高精度算术。

### 第二代：对称 QSP、迭代优化与 Prony 直接分解（2021–2024）

- **Dong, Meng, Whaley & Lin (Phys. Rev. A 103, 042419, 2021)** — *Efficient phase-factor evaluation in quantum signal processing*  
  引入**对称 QSP**（$\psi_i = \psi_{d-i}$），将参数自由度减半并发现固定初值出发的 L-BFGS 在双精度下稳定高效（`QSPPACK` 基础）。
- **Wang, Dong & Lin (Quantum 6, 850, 2022)** — *On the energy landscape of symmetric quantum signal processing*  
  证明对称 QSP 相位存在唯一“极大解”，分析能量景观与收敛条件。
- **Ying (Quantum 6, 842, 2022, [arXiv:2202.02671](https://arxiv.org/abs/2202.02671))** — *Stable factorization for phase factors of quantum signal processing*  
  用 **Prony 特征多项式**（Hankel 矩阵零空间）绕过显式求根，直接构建 $p, r$ 后做层剥离；是本项目 [`qspnlft.prony`](../src/qspnlft/prony.py) 的算法来源。
- **Dong, Lin, Ni & Wang (Quantum 8, 1558, 2024, [arXiv:2209.10162](https://arxiv.org/abs/2209.10162))** — *Infinite quantum signal processing*  
  提出 **iQSP** 与不动点迭代（FPI）：当目标 Chebyshev 系数 $\ell^1$ 范数有界时，双精度下证明 $d \to \infty$ 极限相位的 $\ell^1$ 存在性与收敛性。
- **Dong, Lin, Ni & Wang (SIAM J. Sci. Comput. 46(5), A2951–A2971, 2024, [arXiv:2307.12468](https://arxiv.org/abs/2307.12468))** — *Robust iterative method for symmetric quantum signal processing in all parameter regimes*  
  利用对称 QSP 的 **MPS / Tensor Train 结构**以单次前向代价计算雅可比矩阵，并结合实数化牛顿法；在极度病态的全相干区（如 $\alpha\cos(1000x)$，$d \approx 1433$，$\alpha = 1 - 10^{-9}$）双精度仅需 18 次迭代即达机器精度（$\alpha = 0.9$ 时 6 次）。
- **Motlagh & Wiebe (PRX Quantum 5, 020368, 2024, [arXiv:2308.01501](https://arxiv.org/abs/2308.01501))** — *Generalized quantum signal processing*  
  提出 **GQSP**：使用任意单比特 $\mathrm{SU}(2)$ 旋转替代单一泡利轴旋转，消除奇偶性约束，可用单个辅助比特直接实现复系数多项式（如 $e^{-iHt}$）。
- **Yamamoto & Yoshioka (2024, [arXiv:2402.03016](https://arxiv.org/abs/2402.03016))** — *Robust Angle Finding for Generalized Quantum Signal Processing*  
  将 Ying (2022) Prony 方法严格推广至 GQSP，在哈密顿量模拟中达到 $10^{-13}$ 精度并使受控信号算符查询数基本减半；配套实现 `quantum-programming/gqsp-angle-finding`。

### 第三代：NLFT 理论统一与近线性稳定算法（2024–2026，当前主线）

- **Alexis, Mnatsakanyan & Thiele (Rev. Mat. Complut. 37, 1–40, 2024, [arXiv:2310.12683](https://arxiv.org/abs/2310.12683))** — *Quantum signal processing and nonlinear Fourier analysis*  
  首次系统建立对称 QSP 与 **$\mathrm{SU}(2)$ 非线性傅里叶级数（NLFT）**的等价关系，借用非线性 Plancherel 恒等式把 iQSP 从 $\ell^1$ 推广到 $\ell^2$。
- **Berntson & Sünderhauf (2024/2025, [arXiv:2406.04246](https://arxiv.org/abs/2406.04246))** — *Complementary polynomials in quantum signal processing*  
  从复分析围道积分给出规范互补多项式 $Q$ 的显式表示，在单位圆上化为纯 **FFT** 算法并首次附带显式误差上界。
- **Alexis, Lin, Mnatsakanyan, Thiele & Wang (2024, [arXiv:2407.05634](https://arxiv.org/abs/2407.05634))** — *Infinite quantum signal processing for arbitrary Szegő functions*  
  提出 **Riemann–Hilbert–Weiss (RHW)** 算法：用 **Weiss FFT 算法**构造唯一外函数互补多项式，再用 Riemann–Hilbert 分解并行/独立求出任意单个相位——首个在任意 Szegő 函数与全相干区可证明数值稳定的算法（$O(d^4)$）。
- **Ni & Ying (SIAM J. Sci. Comput. 48(4), B651, 2026, [arXiv:2410.06409](https://arxiv.org/abs/2410.06409))** — *Fast Phase Factor Finding for Quantum Signal Processing*  
  提出两个关键算法（附 SIAM 可复现代码徽章 `HongkangNi/Fast-Phase-Factor-Finding-for-QSP`）：
  1. **Half Cholesky (HC)**：利用位移结构矩阵快速 Cholesky，将 RHW 全参数区可证明稳定复杂度从 $O(d^4)$ 降至 **$O(d^2)$**，并自然扩展至 GQSP；
  2. **Fast Fixed Point Iteration (FFPI)**：分治加速 QSP 矩阵求值至 $O(d \log^2 d)$，在非全相干区实现近线性求解 $\tilde{O}(d)$。
- **Laneve (Quantum 2025, [arXiv:2503.03026](https://arxiv.org/abs/2503.03026))** — *Generalized Quantum Signal Processing and Non-Linear Fourier Transform are equivalent*  
  证明 **GQSP $\equiv$ $\mathrm{SU}(2)$ NLFT**，所有常见单比特 QSP 变体均可归约为 GQSP / $\mathrm{SU}(2)$ NLFT，给出唯一性与无限阶刻画，并指出 RHW 可无额外复杂度开销统一求解所有变体。
- **Ni, Sarkar, Ying & Lin (v1 May 2025, v2 Dec 4, 2026, [arXiv:2505.12615](https://arxiv.org/abs/2505.12615))** — *Stable inverse nonlinear fast Fourier transform on $\mathrm{SU}(2)$ with applications to quantum signal processing*  
  1. **Theorem 5.5**：首次证明当 $a^*(z)$ 为外函数（闭单位圆盘内无零点，对应 $\|b\|_\infty \le 1 - \eta$）时，经典 **$\mathrm{SU}(2)$ 层剥离（layer stripping）本身就是数值稳定的**（修正了 Haah 2019 需 $O(n)$ 比特的过强要求）；
  2. 提出 **INLFFT（Inverse Nonlinear FFT）**：基于分治 + FFT 的逆 NLFT，时间复杂度降至近最优 **$O(n \log^2 n)$**，稳定性条件与层剥离一致，统一适用于 **QSP 与 GQSP**。
- **Lin Lin (ICM 2026 Proceedings / SIAM, [arXiv:2510.00443](https://arxiv.org/abs/2510.00443))** — *Mathematical and numerical analysis of quantum signal processing*  
  权威综述，系统梳理 QSP/QSVT、Weiss 矩阵补全、NLFT 逆变换、INLFFT 与位移结构消元、以及迭代方法之间的完整联系。
- **Numerical Stability of the Inverse Nonlinear Fast Fourier Transform on $\mathrm{SU}(2)$ (Dec 2, 2026, [arXiv:2612.03446](https://arxiv.org/abs/2612.03446))**  
  在标准浮点模型下以递归树后向误差构造证明 INLFFT 前向相对误差满足 $\|\hat\gamma - \gamma\|_2 \le C_* \eta^{-1} n^{3/2} u \|\gamma\|_2$，将所需精度比特数从 $O(\log^2 n)$ 收紧至线性 $O(\log n)$。

### 第四代：高维推广、绕开求角与上游逼近前沿（2025–2026）

- **Alase (2025, [arXiv:2501.07002](https://arxiv.org/abs/2501.07002))** — *Quantum signal processing without angle finding*  
  通过类 QPE 电路与对角编码算子绕开经典求角预处理。
- **Double-Bracket QSP (Quantum 2025, [q-2025-12-23-1954](https://quantum-journal.org/papers/q-2025-12-23-1954/))** — 无需辅助比特与后选择的递归 QSP，可作为容错 QSP 的低阶热启动。
- **Alexis, Becker, Oliveira e Silva & Thiele (2026, [arXiv:2601.03987](https://arxiv.org/abs/2601.03987))** — *An $\mathrm{SU}(2n)$-valued nonlinear Fourier transform*  
  将 NLFT 推广至更高维酉群。
- **Constrained Minimax Approximation for QSP (2026, [arXiv:2608.30937](https://arxiv.org/abs/2608.30937))**  
  研究受约束 $|P(x)| \le 1$ 下的最优极小极大（Remez / active-set / LP）多项式逼近。
- **Oscillator–Qubit Primitives for Molecular Quantum Dynamics (2026, [arXiv:2609.40078](https://arxiv.org/abs/2609.40078))**  
  结合广义 Jacobi–Anger 展开与 GQSP–NLFT / INLFFT 合成混合振子-比特门，验证了实际物理应用链路。
- **Multivariate QSP (2026, [arXiv:2610.03393](https://arxiv.org/abs/2610.03393), [arXiv:2610.08714](https://arxiv.org/abs/2610.08714))**  
  多变量 QSP 查询复杂度与合成算法进展。
- **Robustness of QSP (2026, [arXiv:2610.03885](https://arxiv.org/abs/2610.03885))**  
  资源感知与噪声鲁棒 QSP 分析。
- **Alexis & Thiele (2026 Brouwer Lecture, [arXiv:2611.26477](https://arxiv.org/abs/2611.26477))** — *Nonlinear Fourier series*  
  非线性傅里叶级数与快速展开综述。

---

## 二、主流相位求解算法横向对比

| 算法 | 代表文献 | 时间复杂度 | 全相干区 ($\|f\|_\infty \to 1$) | 支持 GQSP | 数值稳定性证明 | 实用阶数规模 |
|---|---|---|---|---|---|---|
| 求根 + 层剥离 | Haah 2019 / Chao+ 2020 | $O(d^3)$（需高精度） | 差 | 否 | 需 $O(d)$ 比特 | $d \lesssim 50\text{–}100$ |
| Prony 单次 SVD | Ying 2022 (`2202.02671`) | $O(d^3)$ | 中等（需缩放 $\le 1/3$） | 扩展版支持 (`2402.03016`) | 未证明 | $d \lesssim 100\text{–}160$ |
| 对称 QSP + L-BFGS | Dong+ 2021 (`QSPPACK`) | $O(d^2 \cdot \text{iter})$ | 慢 / 易停滞 | 否 | 局部有界 | $d \sim 10^3\text{–}10^4$ |
| 对称 QSP + MPS Newton | Dong+ 2024 (`2307.12468`) | $O(d^3 \cdot \text{iter})$（实数化极快） | **极稳**（$\alpha = 1 - 10^{-9}$） | 否 | 经验极稳 | $d \sim 10^3\text{–}10^4$ |
| RHW (Weiss + RH) | Alexis+ 2024 (`2407.05634`) | $O(d^4)$ | **可证明稳定** | 支持 (`2503.03026`) | **严格证明** | $d \lesssim 10^2\text{–}10^3$ |
| **Half Cholesky (HC)** | Ni & Ying 2026 (`2410.06409`) | **$O(d^2)$** | **可证明稳定** | **支持** | **严格证明** | $d \sim 10^4+$ |
| **FFPI** | Ni & Ying 2026 (`2410.06409`) | **$\tilde{O}(d \log(1/\epsilon))$** | 不适用 | 否 | 非全相干区证明 | $d \sim 10^5+$ |
| **Weiss + INLFFT** | Ni+ 2025/2026 (`2505.12615v2`, `2612.03446`) | **$O(d \log^2 d)$** | **外函数条件下稳定** | **原生统一支持** | **严格证明 ($O(\log d)$ bit)** | **$d \sim 10^5+$** |

---

## 三、开源软件生态对比（截至 2026 年 12 月）

| 项目 / 库 | 语言与依赖 | 已内置求解器 | 支持 GQSP | 定位与差距 |
|---|---|---|---|---|
| **QSPPACK** | MATLAB 为主 | L-BFGS、FPI、MPS-Newton、NLFT 原型 | 部分 | 算法完备但 Python 生态集成不便 |
| **pyqsp** | Python（可选 TensorFlow） | Laurent 求根、TF 优化、`sym_qsp` | 否 | 未整合 2024–2026 Weiss / HC / INLFFT |
| **PennyLane** (`qp.poly_to_angles`, v0.45 / 2.0b) | Python（可选 JAX + Optax） | `root-finding`、`iterative` (SciPy L-BFGS-B)、`iterative-optax`（2026.12 新增，JAX 64-bit JIT L-BFGS） | 是 | `iterative-optax` 依赖 JAX/Optax 且有 JIT 编译开销；未内置 INLFFT |
| 科研复现脚本 | Python / MATLAB | `gqsp-angle-finding` (Prony+carving)、`Fast-Phase-Factor-Finding-for-QSP` (HC+FFPI) | 分别支持 | 论文代码，非统一可安装工程库 |
| **`pyqsp-nlft`（本项目）** | **纯 NumPy + SciPy** | SU(2) NLFT、Bessel 初始化 + L-BFGS、Prony | 计划中 | **明确生态空白**：纯 NumPy/SciPy 零重依赖、统一整合 Weiss + INLFFT + Half Cholesky + 解析梯度/Bessel 初始化，同时支持 QSP/GQSP |

---

## 四、对 `pyqsp-nlft` 的落地启示与实测验证

### 1. 已验证并修复：`nlft_forward` 复数共轭不一致缺陷

对照 `arXiv:2505.12615v2` 与 `arXiv:2612.03446` 的标准 $\mathrm{SU}(2)$ NLFT 矩阵乘积：

$$F(z) = \prod_{k=0}^{n-1} \frac{1}{\sqrt{1+|\gamma_k|^2}} \begin{pmatrix} 1 & \gamma_k z^k \\ -\bar\gamma_k z^{-k} & 1 \end{pmatrix} = \begin{pmatrix} a(z) & b(z) \\ -b^*(z) & a^*(z) \end{pmatrix}$$

其中 $f^*(z) = \overline{f(1/\bar{z})}$ 在反转系数下标时**必须取共轭**。正幂基下的 $(a^*(z), b(z))$ 递推为：

$$a^*_{k+1}(z) = \frac{a^*_k(z) - \gamma_k z^k b^*_k(z)}{\sqrt{1+|\gamma_k|^2}}, \qquad b_{k+1}(z) = \frac{b_k(z) + \gamma_k z^k a_k(z)}{\sqrt{1+|\gamma_k|^2}}$$

- **原实现根因**：[`nlft_forward`](../src/qspnlft/nlft.py) 此前在反转下标更新中写为 `a_new[m] -= np.conj(g) * b[j]` 与 `b_new[m] += g * a[j]`，漏掉了对 `b[j]`、`a[j]` 的共轭，实际返回了 $(\overline{a^*}, b) = (a(1/z), b(z))$（实测 `max |a_old - conj(a_fix)| == 0.0`）。在实 $\gamma$ 或同相位复 $\gamma$ 下两项相等故被掩盖，而在独立相位复 $\gamma$ 下引入 $O(|\gamma|^2)$ 代数偏差。
- **修复方式**：`inverse_nlft` 本身已实现了正幂基 $(a^*(z), b(z))$ 上的精确层剥离 $\mathcal{R}_h(a^*, b)$；因此仅需将 `nlft_forward` 更新为向量化的 `- g * np.conj(b_prev[::-1])` 与 `+ g * np.conj(a_prev[::-1])`（复杂度同时从旧版的 $O(n^3)$ 降至 $O(n^2)$），并将 `verify_roundtrip` 的警告改为基于实际病态误差（`err > 1e-8` 或非有限值）触发。

#### 修复前后实测对比

| 测试用例 | 修复前 roundtrip 误差 | 修复后 roundtrip 误差 | 修复前单位圆酉性误差 | 修复后单位圆酉性误差 |
|---|---:|---:|---:|---:|
| `test_smoke` 固定复序列 (`n=4`) | `8.443e-02` | `1.24e-16` | — | `< 1e-14` |
| `complex_2` (`[0.3+0.2j, -0.1+0.4j]`) | `8.93e-02` | `5.55e-17` | `4.24e-01` | `8.88e-16` |
| `complex_5` | `1.25e-01` | `3.10e-17` | `7.39e-01` | `7.77e-16` |
| `complex_20` (seed 42, std 0.3) | `6.26e-01` | `3.51e-16` | `7.58e-01` | `2.66e-15` |
| `complex_100` (seed 42, std 0.2) | `9.18e-01` | `1.75e-09` | `9.14e-01` | `1.13e-14` |
| `complex_100` (seed 42, std 0.1) | — | `4.00e-16` | — | — |
| 随机相位扫描 `\|g\|=0.05, n=4` (seed 123) | `4.14e-04` | `7.76e-18` | — | — |
| 随机相位扫描 `\|g\|=0.20, n=10` (seed 123) | `1.03e-01` | `5.72e-17` | — | — |
| 随机相位扫描 `\|g\|=0.50, n=20` (seed 123) | `1.11e+00` | `1.09e-15` | — | — |
| 随机相位扫描 `\|g\|=1.00, n=20` (seed 123) | `3.75e+00` | `1.00e-13` | — | — |
| 实 Bessel `tau=0.5, N=8`（回归） | `4.337e-19` | `4.337e-19` | — | 位级一致 (`0.0`) |
| 实 Bessel `tau=0.5, n=24` (`trim=True`) | len `11` | len `11` | — | 位级一致 (`0.0`) |

> **真正的浮点病态边界**：当 $\|\gamma\|$ 过大导致 $a^*(z)$ 违反外函数条件（闭单位圆盘内出现零点，如 `n=50, std=0.8` 样本中 $a^*(0) \approx 2.16 \times 10^{-7}$、最小根模长 $\approx 0.1806$）时，**实 $\gamma$ 与复 $\gamma$ 同样**在层剥离中出现指数级舍入误差放大（分别测得 `11.50` 与 `3.84`），这与 `arXiv:2505.12615v2` Theorem 5.5 的外函数稳定性条件完全吻合。

### 2. v0.3 大阶数求解建议：Weiss FFT + INLFFT / Half Cholesky

与其继续沿着 Prony 路线实现 Ying (2022) §3.3 迭代 solver，文献表明更优架构是两阶段 **NLFT 统一管线**：

1. **补全阶段（Completion）**：采用 **Weiss FFT 算法**（`arXiv:2407.05634`、`arXiv:2406.04246`），以数次 FFT 直接构造外函数 $a^*(z)$，无需随机选取 $b(t)$ 或对病态 Hankel 矩阵做 SVD。
2. **分解阶段（Inverse NLFT）**：默认采用 **INLFFT**（`arXiv:2505.12615v2`, $O(d \log^2 d)$）；在极端全相干区可选 **Half Cholesky**（`arXiv:2410.06409`, $O(d^2)$）。
3. **额外收益**：根据 Laneve (`arXiv:2503.03026`)，同一引擎可原生统一支持 **QSP 与 GQSP**（复演化 $e^{-i\tau x}$ 查询数减半）。

### 3. 差异化方向：Bessel 解析初始化 + 解析梯度 / MPS-Newton / FFPI

- 现有 [`qspnlft.optimize`](../src/qspnlft/optimize.py) 使用有限差分调用 `L-BFGS-B`，为 QSP 链补齐 $O(d \cdot N_x)$ 伴随解析梯度或 MPS-Newton（`arXiv:2307.12468`）及向量化递推后，可叠加本项目论文的 Bessel 解析初始化，在纯 NumPy/SciPy 零重依赖下保持显著工程与性能优势。
- 上游可衔接 [`arXiv:2608.30937`](https://arxiv.org/abs/2608.30937) 受约束极小极大逼近，下游提供 Qiskit / PennyLane 轻量导出接口，形成端到端 QSP/GQSP/QSVT 工具链。
