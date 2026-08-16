# tests/data/ — 论文基准数据（只读）

本目录是 QSP_NLFT_v2 论文实验数据的**只读镜像**，与
`C:\Users\Administrator\.qclaw\workspace\NFT_papers\` 下的原始 JSON 逐字节一致
（SHA-256 校验通过）。**禁止修改本目录任何 JSON** —— 它们是回归基准。

> ⚠️ **v0.2.1 发布闸门决定（A2 数据矛盾处理）**：`phase5_expt_results.json` 的
> `experiment_A` 部分已判定为**废弃/矛盾数据，不随发布包分发**。详见下方
> “已知不一致”与 PHASE3.1_REPORT.md。发布数据以自洽的 **pronyd + regsvd** 为准。

## 数据来源与用途

| 文件 | 生成脚本 | 论文出处 | 用途 |
|------|---------|---------|------|
| `phase5_pronyd_data.json` | phase5 系列 | Fig 5a（even，d=64..256） | ✅ 回归基准（位级一致） |
| `phase5_pronyd_odd.json` | phase5 系列 | Fig 5a（odd，d=65..257） | ✅ 回归基准（位级一致） |
| `phase5_regsvd_results.json` | phase5_regsvd.py | 附录 regsvd（d=160..193） | ✅ 回归基准（位级一致） |
| `phase4_large_tau_results.json` | phase4_large_tau.py | Table large4（τ=8,10） | ✅ 回归基准（位级一致） |
| `phase5_expt_results.json` | phase5_supp_experiments.py | Fig 5b（τ=3,5 初始化质量） | ✅ 回归基准（位级一致） |
| `data_large_tau.json` | qsp_simulation.py | ⚠️ 早期探索数据（未被论文正文引用） | 历史回归 |
| `data_no_finetune.json` | qsp_simulation.py | ⚠️ 早期探索数据（未被论文正文引用） | 历史回归 |
| `data_speedup.json` | qsp_simulation.py | ⚠️ 早期探索数据（未被论文正文引用） | 历史回归 |
| `data_convergence.json` | qsp_simulation.py | ⚠️ 早期探索数据（未被论文正文引用） | 历史回归 |

## 已知不一致（详见 PHASE3_REPORT.md §3.2 与 PHASE3.1_REPORT.md）

### A2：experiment_A 已废弃（发布自洽性，v0.2.1 拍板）

- `phase5_expt_results.json` 的 `experiment_A` 记录 d=128..256 全部 success=False
  （max_error/unitarity 全 NaN），**与 `phase5_pronyd_*.json`（同约定下 d=128/160
  正常成功、位级可复现）自相矛盾** —— 论文内部两个 JSON 互斥，属数据矛盾。
- **判定**：废弃数据，不随发布包分发。发布数据以自洽的 **pronyd + regsvd** 为准
  （两者同约定、位级一致、可复现）。`experiment_B`（Fig 5b 大 τ 初始化质量）
  不受影响，继续作为回归基准。
- 该 JSON 文件本身仍保留在本目录（只读镜像完整性，SHA-256 与原始一致），
  但 `experiment_A` 部分**不得被任何发布级测试/文档引用为“失败证据”**；
  baselines.py 中对应的 `p4_exptA_*` 记录仅为数据留档，不参与任何测试断言。

### 其他已知事项

- 三个 `data_*.json`（旧）使用 qsp_simulation.py 自研的 QSP 递推约定
  （`qsp_polynomial`，M=200/500 均匀网格，J₀ 索引 Bessel），数值（如
  error≈0.119）与论文最终表（1.38e-3）**不可直接比较** —— 它们是论文早期
  探索阶段的中间产物，论文正文未引用，仅作历史回归保留。

## 约定备忘（防止误读）

| 数据集 | QSP 门约定 | 误差节点 | Bessel 索引 | scale |
|--------|-----------|---------|------------|-------|
| Table II/III（优化） | W_x = H·R(φ/2)·H | linspace(-1,1,100) | J₁..J_N | — |
| Table V / Fig 5a（Prony） | W_t = RZ·W·RZ（库同款） | Chebyshev n_pts=400 | — | max(1, ‖a‖∞/0.30) |
| 附录 regsvd | W_t（库同款） | n_pts=800 未缩放 | — | 3·max‖ca‖ |
| data_*（旧） | 自研递推（cos(φ/2)） | M=200/500 均匀 | J₀..J_{N-1} | — |
