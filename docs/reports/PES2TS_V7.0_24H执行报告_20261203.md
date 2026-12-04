# PES2TS V7.0 (RP-RL) 24 小时冲刺执行报告（Wave 0 → Mini-PPO）

> **状态**：`Evidence-ReadOnly`（只读证据型报告：只记录 T+0~T+16h 的真实产物与门禁输出，不修改规范、不升级能力声明；V7.0 能力状态按宪法 §11.5 逐项标注）
> **生成**：2026-12-03（America/Guatemala）；**基线 commit** `299a27f`（V6.1 工作树入库）→ **Wave 0** `b200004` → **本报告提交前 HEAD** `d558095`（报告提交见台账）
> **上游依据**：[ADR-0037 v1.1](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)、[RP-RL Contract v1.1](../contracts/PES2TS_RP_RL_Contract_v1.md)、[代码体系 v1.1](../plans/PES2TS_V7.0_代码体系_位置规模与复用依赖_v1.0_20261203.md)、[测试方案 v1.1](../plans/PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md)、[Mask Crosswalk v1](../contracts/PES2TS_RP_RL_MaskCrosswalk_v1.md)
> **数据与边界**：真实 QC 仅本地 ORCA 6.1.1（GFN2-xTB）小规模闭环（合计 8+32+32+128+256+128+160 = **744 条真实轨迹**，含 smoke/stress）；未读 confirm；未跑 OptTS/Freq/IRC 精修；教师构建读取 split=train（访问日志已登记）
> **不是规范**：与宪法/ADR 冲突时以宪法与 ADR 为准；所有 RL 数字均为单 seed 工程诊断，**不构成科学结论**

---

## 1. Commit、LOC 台账与治理门禁

### 1.1 Commit 链

| 阶段 | commit | 内容 |
|---|---|---|
| 清洁基线 | `299a27f` | V6.1 双 Decoder 工作树 + V7.0 文档三件套入库 |
| Wave 0 | `b200004` | Owner 裁决落档（ADR/合同/计划 v1.1）、`MAX_ACTIVE_LOC` 28,000、合同骨架 `rp_actions/rp_records/rp_relax/rp_frozen`、fake backend、5K manifest、Mask crosswalk |
| Wave 1 合流 | `ce70b55` `44b0097` `bec788f` `c0f417a` | A（物理环境 + local_orca）、B（IRC 教师）、C（RL 引擎，含环境去重）、D（cohort/成本/benchmark/YAML） |
| PR07 接线 | `1406b16` … `6599557` | 唯一 runner 分发、`RPTrainer`（继承 `V5Trainer`，反向/step 唯一落点）、W 有界采集、教师适配器、warm start |
| 修复 | `0249f0f` `724434d` `fcb89ad` `c219343` | 原生 stdout 解析、Kabsch TS 身份检查、bridge 签名、异原子数 batch |
| 最终 | 本报告提交 | 见台账 |

### 1.2 LOC 台账（G6 区 `pes2ts_data + pes2ts_v5 + infra`）

| 时点 | 实测 LOC | 上限 | 备注 |
|---|---:|---:|---|
| Wave 0 基线 | 25,202 | 25,500 | — |
| Wave 0 后 | 25,205 | 28,000 | owner 裁决 +2,500 |
| Wave 1–2 合流后 | 29,260 | 28,000 → **29,500** | 超限 1,260 → 熔断汇报 → owner 批准二次重设 |
| PR07 后 | 29,619 | 29,500 → **30,200（最终硬停）** | owner 批准；此后改动净增 ≤0 |
| **最终** | **30,052** | **30,200** | 余 148 |

实际新增：W1 1,454（D 1,184 / B 270）、W2 2,601（C，后去重 −97）、W3 接线 +357、输入适配器 +471、其余修复净 −。规划 1,110 vs 实际 ~4,800：主因是 D 的 cohort/records/cost/benchmark 与 C 的引擎按文件级 350 行上限分拆后规模高于估算。

### 1.3 四项治理命令输出（最终树）

```text
docs_consistency --strict : scanned 165 file(s); 0 violation(s); CLEAN
check_docs_links         : checked 177 docs; 0 error(s), 155 warning(s) [frozen-history tolerated: 23]
render_gv_map --check    : G–V mapping doc is current
arch_guard --json        : clean=True; G1–G6 0 findings; LOC 30052/30200; ruff 0;
                           backward_owners=['pes2ts_v5/training/trainer.py']; campaign_version_files=[]
```

`pytest -q tests/kernel tests/data tests/v5` → **687 passed, 4 skipped, 1 deselected（orca 标记）**。

## 2. L0–L7 测试通过清单（fake vs real）

| 层 | 内容 | 后端 | 结果 |
|---|---|---|---|
| L0 | 四门禁 + 全仓测试 | — | 全绿（§1.3） |
| L1 | 动作/记录/relax 合同、log-prob 手算 ≤1e-6、GAE 四终止手算、弧长/向量场/指标手算、active core | fake | 全绿（test_rp_* 共 ~400 用例） |
| L2 | SO(3) 等变性（100 seeds）、平移不变、重采样不变、未来帧扰动不变性 | fake | 全绿 |
| L3 | 视图泄漏哨兵、记录 SHA 链、confirm 读前拒绝、成本/删失 | fake | 全绿 |
| L4 | 唯一 runner 全闭环：trainable-only optimizer、consumed batch 唯一、冻结参数零变化 | fake | `tests/v5/test_rp_l4_closed_loop.py` 5 passed |
| L5 | **5+5 与 10 iteration 参数逐位相同**、非有限 loss/梯度 typed abort | fake | passed |
| L6 | 真实 ORCA smoke（W=1×2，W=4×6 含注入超时）+ 微并发压测 W=1/2/4/8 | **real** | passed，见 §3.1 |
| L7 | Oracle-32、Frozen-BC-128、Stage 1 Flow 2×128、V7-B 评估 128、Mini-PPO 10×B=16 | **real** | 物理/记录通过；**PPO 演员未有效更新**（见 §3.4） |

## 3. 四份核心报告关键指标

### 3.1 `outputs/v7/l6/local_orca_smoke_and_stress.json`

- 二进制：`orca` `d65fe8fe…648d1`，`otool_xtb` `debf27a9…a12a`；方法 `! GFN2-XTB EnGrad Opt LooseOpt`，冻结语法 `{ C i C }`，MaxIter 25。
- smoke：W=1 2 条全部 CONVERGED（step p50 0.16 s）；W=4 6 条 + 1 条注入 50 ms 超时 → `TIMEOUT` → `EXTERNAL_TRUNCATION`，killpg 后 **无残留 orca/otool_xtb**。
- 压测（8 episodes/档）：吞吐加速 W2 1.18 / W4 1.49 / W8 1.87；效率 0.59 / 0.37 / 0.23（<70%）→ **W\*=1**（ORCA 非瓶颈，Python 侧策略/教师与 GIL 主导）。
- 宿主：commit 余量 10.2–11.5 GiB（owner 授权 10 GiB 微烟囱门槛，熔断线 12 GiB 未触发）；vmmem 峰值 4.0 GiB。
- 步状态：CONVERGED 271 / MAXITER_SOFT 8 / CONSTRAINT_FAIL 1 / TIMEOUT 1（注入）。

### 3.2 `outputs/v7/l7/oracle_32_report.json`

- Oracle-32：1,409 步，**CONVERGED 99.0%**，约束失效 **0.2%**（否决阈值 20%，**未触发**），无梯度/映射失败；方向分 0.95，因果进度终值 0.76。
- Frozen-BC-128（V7-A）：方向分 **0.017**；BUDGET_STOP 105 / **PHYSICAL_ABORT 22（17%）** / 截断 1；MAXITER_SOFT 154 步；9.4 s/episode。
- **物理发现**：`CONSTRAINT_FAIL` 集中于 ORCA **未收敛退出路径**——该路径末帧冻结原子漂移可达 ~0.02 Å（已复现：RXN_0000033431 第 12 步 maxdev 0.0195 Å），环境按合同 §5.1 硬终止。Oracle 路径（IRC 驱动）仅 0.2%。
- 冻结归一化（供 Day 2 用）：BC reward |p95| ≈ 61，std ≈ 13.8；`l_max`/`C_ref` 仍为占位（0.08 / 1.0），须由 BC 分位数替换。

### 3.3 `outputs/v7/stage1/v7a_bc_vs_v7b_flow_128.json`（同组 128 反应）

| 指标 | V7-A Frozen-BC | V7-B Flow（2 轮 DAgger） | 配对 bootstrap（10,000 draws） |
|---|---:|---:|---|
| direction_score_mean | 0.017 | **0.091** | Δ +0.074，CI95 [+0.052, +0.094]，p<1e-4，Holm 显著 |
| causal_progress_last | 0.232 | 0.208 | Δ −0.025，CI95 [−0.038, −0.011]（显著但方向为负） |
| reward_total | −38.5 | −36.2 | Δ +2.28，CI95 [+0.56, +3.96]，p=0.008 |
| PHYSICAL_ABORT | 22 | 25 | — |

Stage 1 flow_loss 3.55 → 3.38；教师方向对齐有统计显著的小幅改善，但进度与硬失败未改善。

### 3.4 `outputs/v7/ppo/mini_ppo_10iter_diag.json`

- 10 iteration × B=16 = 160 条真实轨迹全部采集并入账（BUDGET_STOP 142 / PHYSICAL_ABORT 18），consumed batch 10/10 唯一，无 NaN/Inf，冻结参数零梯度断言全程通过，value loss 161 → 105–187 波动。
- **阻断性发现**：经 runner 路径的每一步 `ratio ≡ 1.0`、`approx_kl ≡ 0.0`、`policy_loss ≡ 0.0`——actor 未发生有效更新（critic 在学习）。对照：同一模型/后端在进程内直接驱动 `PPOUpdatePlan` / `run_rp_train` 可得非平凡 ratio（step 1 0.999992，后续 0.57），说明损失/GAE/optimizer 路径本身可用，差异特异于 runner 分发路径，**T+15.5h 未解决**。因此 **PPO 增益在本窗口不可评估**，不得据此启动 512/3,200 预算。

## 4. Day 2 预算重估与 Go/No-Go

实测口径：W\*=1，48 步预算，s/episode ≈ 9.4（BC）/ ≈ 8.2（含更新，Mini-PPO）。

| 项目 | episodes | W=1 | W=4（吞吐 ×1.49，效率 0.37） |
|---|---:|---:|---:|
| 512 消融（冻结策略评估） | 512 | **≈1.3 h** | ≈0.9 h |
| 3,200 单 seed PPO（100 iter × B=32） | 3,200 | **≈7.5–9 h**（含更新） | ≈5–6 h |

**Go/No-Go 建议**：

- **No-Go（现在）**：启动 512/3,200 PPO。前置未满足：① runner 路径 actor 零更新缺陷未修复；② `l_max`/`C_ref` 仍为占位；③ 教师包仅覆盖 2,671/3,996 interaction_train（Kabsch 修复后需重建，Windows ~9 h / WSL 待测）；④ 未收敛路径约束漂移（17% BC 硬失败）需在环境侧给出策略（提高 MaxIter 或将 MAXITER 末帧约束校验改为软标记）并重跑 Oracle/BC。
- **Go（有条件）**：512 条冻结策略消融（V6-BASE / V7-A / V7-B，无 PPO）可在 Day 2 立即执行（≈1.3 h），前提是先修复 ③④ 并重冻结 `l_max`/`C_ref`。
- **科学状态**：V7.0 = `smoke_passed`（真实 ORCA 闭环、记录、成本、教师可达）；RL 收益 = `unknown`（负结果如实保留）。
