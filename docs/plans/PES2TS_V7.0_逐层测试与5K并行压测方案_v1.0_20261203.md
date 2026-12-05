# PES2TS V7.0 逐层测试、首批 5K 实验与并行压测方案

> **状态**：Frozen-Preregistered v1.0（测试与扩量协议；尚未执行真实 V7 QC/RL）
> **层级**：L2 验证执行 / L0–L10 逐层证据链
> **取代关系**：落实并细化 ADR-0037 的 Gate 0–4；不替代既有全仓测试与物理验证合同
> **上游依赖**：[RP-RL 冻结研究方案](PES2TS_V7.0_RP-RL_冻结研究方案_v1.0_20261203.md)、[代码开发计划](PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md)、[RP-RL Contract v1](../contracts/PES2TS_RP_RL_Contract_v1.md)、[WSL 内存治理](../infra/PES2TS_WSL稳定运行与内存治理方案_v1_20261122.md)
> **下游消费者**：四个开发 Agent、本地 ORCA 执行器测试方、独立 Benchmark、训练执行者、科学验收者
> **当前版本**：v1.3 @ 2026-12-05（Day-2 Phase 2：§7.2 增补 Reward schema v2 与 `MAXITER_SOFT` 熔断测试；Day-2 P0：§7.2 优势归一化口径与 L4 差分门禁；resume 等价口径为数值容差等价；v1.1 @ 2026-12-03：L6 改为本地 ORCA smoke，新增 §0.1 熔断规则与 §8.3 微并发压测）

## 0. 验收原则与本轮事实

- 先证明合同/数学/物理正确，再证明 RL 有效；先测 W=1，再增加并行；先 128/512，再签 5K。
- fake backend 只能证明工程逻辑，不能证明物理收敛、TS 成功或真实吞吐。
- 5000 是唯一候选 curve ID 数，不是独立 reaction group 数，也不是六臂×种子后的 episode 数。
- 在线训练、冻结策略配对评估、Oracle 上限评估三本账分开；任何合并汇总必须标 `INVALID_COMPARISON`。
- 失败、重试、取消、删失、未运行和零成功全部保留；禁止删除失败样本后计算成本。
- 本轮只写文档并做本机只读核查，未执行真实 V7 QC、PPO 或压力测试。

本机实测：Ryzen 9 7950X 16C/32T、63.15 GiB RAM、RTX 4060 Ti 8 GiB、WSL Ubuntu、ORCA 6.1.1 与 `otool_xtb` 可见。核查时宿主 commit 余量约 9.5 GiB，低于重活 <12 GiB 的停止线，故当前不得启动真实压测；先释放宿主内存并满足 preflight。

### 0.1 24H 窗口熔断规则（owner 2026-12-03 裁决）

24H 窗口规模：L6 = 8 条真实 ORCA smoke + 约 32 条轨迹微并发压测（W 扫 1,2,4,8，可选 12）；L7 = 32 Oracle + 128 Frozen-BC；Stage 1 Flow = 2 轮×128；Mini-PPO = 10 iter×B=16 = 160 条轨迹。真实 ORCA 的宿主 preflight：commit 余量 ≥15 GiB。四条熔断：

| 熔断条件 | 动作 |
|---|---|
| commit 余量 <12 GiB，或 vmmem >20 GiB，或存在残留 `orca`/`otool_xtb` 进程 | 降 W（回收残留进程后重跑 preflight） |
| 单 episode 平均 >60 s | 计划减半（episodes 数） |
| Oracle 阶段约束失败 >20% | 停在 L7，不进入 PPO |
| 任一物理一致性门（约束/同帧梯度/有限差分）失败 | 回到 L1/L4 |

24H 窗口**不**运行 OptTS+Freq+双向 IRC（L10 解耦）：只持久化候选几何与证据，严格验证由独立链按原节奏执行。

## 1. L0–L10 总测试矩阵

| 层 | 目标 | 后端/规模 | 必过证据 | 失败后禁止 |
|---|---|---|---|---|
| L0 治理/静态 | 目录、接口、文档、LOC、依赖合法 | 无 QC | 五门+旧测试、schema/链接有效 | 任何 V7 实现合并 |
| L1 单元数学 | mask、单位、对齐、教师、奖励、GAE、概率手算 | 合成数组 | 手算/边界/typed rejection | 集成测试 |
| L2 性质/对称 | SO(3)、平移、置换、反 intent、重采样 | property fixtures | 等变/不变/方向一致 | 模型/教师联调 |
| L3 合同/记录 | 信息隔离、版本、成本、终止、round-trip | 合成记录 | 泄漏哨兵、SHA、删失/成本完整 | rollout |
| L4 fake 集成 | 全 episode、故障、重试、恢复、on-policy | `FakeRelaxBackend` | 状态机、幂等、consumed、resume | 真实 ORCA |
| L5 模型/训练 | 冻结 parity、零残差、PPO/Flow 更新 | CPU tiny；GPU smoke | 只训 residual+critic、有限梯度、exact resume | 真实采集 |
| L6 真实物理 smoke | 本地 ORCA 约束、同帧梯度、成本、取消、进程回收 | **8 episodes**（W=1×2，W=4×6 含 1 条注入 timeout）+ ~32 条轨迹微并发压测 | 约束/EnGrad/有限差分/收据、无残留进程、二进制 SHA | Oracle |
| L7 Oracle/BC | 环境可达性与分布偏移 | 32 Oracle + 128 BC | Oracle 报告、成本/收敛/奖励分布 | PPO |
| L8 RL 可行性/pilot | B/C/D 是否稳定且有增益 | 128 → 512 唯一任务 | 三 seed、配对效应、全成本 | 5K |
| L9 并行压力 | 可持续 W、吞吐、尾波、宿主稳定性 | fake + 真实 W 扫描 | 效率、P95/P99、资源曲线、停止门 | 正式 W/5K |
| L10 科学验收 | 冻结 finalists 的严格成功和成本 | 5K 内层 + 独立外部集 | OptTS/Freq/IRC、全费用、独立统计 | 任何部署声明 |

上一层是下一层的必要而非充分条件。真实 ORCA smoke 通过不等于 Oracle 可达，Oracle 可达不等于 PPO 有收益，PPO 代理收益不等于 verified TS 收益。

## 2. L0：治理、配置与静态门

### 2.1 每次集成必跑

```text
python infra/governance/docs_consistency.py --strict
python infra/governance/check_docs_links.py
python infra/governance/render_gv_map.py --check
python infra/governance/arch_guard.py --json
python -m pytest -q tests/kernel
python -m pytest -q tests/data
python -m pytest -q tests/v5
```

默认 `pytest.ini` 排除 `realdata/xtb/acp/orca`；真实测试必须显式标记、单独授权和独立输出目录。

### 2.2 V7 专项断言

- 新文件 ≤350 行，无 `v7_*.py`、第二 CLI、第二反向站点或历史 import。
- 当前 `data+v5+infra` LOC 上限已由 owner 批准为 **28,000**（基线 25,202；Wave 台账 170/220/900/1,170）；累计超 28,000 时 L0 直接失败并停止，不做第二次自动加码。
- 配置拒绝未知字段、`gamma!=1` 的本 campaign 误配、B<1、W<1、`U_max` 缺失、非固定 mask 和无预算运行。
- `model.kind=rp_rl` 只能经唯一 runner；训练配置含 actor/critic 两个参数组及冻结参数白名单。
- **subprocess 白名单**：唯一允许启动 ORCA 的模块是 `pes2ts_core/integration/local_orca/runner.py`，登记于 `truth_guard.SUBPROCESS_IMPORT_ALLOWLIST`；调用必须 argv-only（直接 exec `/opt/orca_6_1_1/orca`），**禁止 `shell=True`**；任何其他模块 import `subprocess`/启动 `orca`/`otool_xtb` 即 L0 失败。
- Wave 0 六个冻结签名（`select_active_core`、`build_relax_request`、`relax_step`、`teacher_at_step`、`score_trajectory`、`ppo_loss`）与 `contracts/rp_frozen.py` 登记 SHA 一致，漂移即失败。

## 3. L1：单元与手算测试

### 3.1 化学与物理基础

| ID | 测试 | 精确断言 |
|---|---|---|
| U-PHY-01 | 成键/断键/键级变化 | RP mask 恰为 ΔE 原子并集；重复边不重复计数；空核 typed rejection |
| U-PHY-02 | mask 对齐 | RP、forward-view CV 扩展、Classic driver 三者映射明确；非 RP 均值/std/action=0 |
| U-PHY-03 | 单位 | Å、Hartree、Hartree/Bohr、eV/Å 转换只一次；符号 `F=-g` 正确 |
| U-PHY-04 | 三种位移 | cmd/raw/eff 手算一致；Kabsch 不用于原始约束判定 |
| U-PHY-05 | 冻结约束 | 原始核坐标与 proposed 的 L∞ 误差小于 epsilon；旋转后的假阳性不能通过 |
| U-PHY-06 | 电子态/映射 | 原子序、电荷、多重度、atom-order SHA 不一致均拒绝 |
| U-PHY-07 | 状态判定 | 正常退出但未收敛→非 CONVERGED；错帧梯度→PARSER_FAIL |
| U-PHY-08 | 成本 | 重试、EnGrad、取消和 parser fail 的调用/时间按证据入账；缺失为 null+reason |

### 3.2 教师与曲线

| ID | 测试 | 精确断言 |
|---|---|---|
| U-IRC-01 | 弧长 | 折线弧长、归一化 s、反向路径与均匀/非均匀节点手算一致 |
| U-IRC-02 | 插值 | 重采样保持几何/切向连续，端点 clamp 合法 |
| U-IRC-03 | 向量场 | κ=0/0.5/1 时切向/纠偏分解正确；平行偏移产生非零纠偏 |
| U-IRC-04 | 因果窗口 | 只读取当前前缀；任何未来索引访问触发哨兵 |
| U-IRC-05 | 回退 | 单调锚点与 signed progress 分列；回退不被伪报为持续前进 |
| U-IRC-06 | 指标 | S_dir、D_flow、D_spec、coverage、backtrack 用短轨迹手算；零分母安全 |
| U-IRC-07 | 不良轨迹 | 停滞、循环、提前停止不能获得高综合评分 |

### 3.3 动作、奖励与 GAE

- σ=0.01 Å 明确为每个 active Cartesian 分量的独立标准差，不是整体径向标准差；对 active 3K 维手算高斯 log-prob，误差 ≤`1e-6`；非核维不参与，总探索位移随 √3K 累积的分布单独检查。
- 越界、NaN、Inf 动作 typed rejection，QC 调用数为 0；禁止 clamp 后执行。
- SCF 首次合法动作与减半 retry 分开存，原 old_log_prob 不变，两次成本均计。
- 方向、进度、成本、失败和终局奖励用 2–3 步手算；停滞不会通过累计方向获得高分。
- GAE 分别验证：正常 terminated、硬失败 terminated、预算 truncated、外部取消 censored； terminated/truncated 不得共享同一 bootstrap 分支。
- Flow loss 除 `K*d0²`，改变 K 或原子数时尺度符合手算。

## 4. L2：对称性、重采样与性质测试

1. 随机旋转 Q：坐标、raw/effective 位移、梯度、参考向量同时旋转；Actor 均值/采样等变，Critic/能量/标量不变。
2. 随机平移：所有相对量、评分和动作不变。
3. 原子及边置换：输入顺序变化后，映射回原顺序的输出一致；active mask 不错位。
4. 反 intent：参考方向、q 符号、成断键符号与反应图同步反转；禁止只翻转坐标不翻转图。
5. 反射按现行模型合同单独测试，不把 SO(3) 结论误写为所有手性任务均 E(3) 等价。
6. IRC 节点随机抽稀/加密及非均匀采样：弧长、教师与全曲线评分在冻结容差内稳定。
7. 退化输入：2 原子核、共线原子、无 spectator、零力、零切向、重复帧均不崩溃且不伪造物理结论。

建议每个性质至少 100 个随机种子小样本；fp32 默认 `atol=rtol=1e-5`，更高精度对照单独登记。

## 5. L3：合同、信息防火墙与记录

### 5.1 视图与缓存哨兵

- Actor 视图注入 `reference_ts/causal_progress/global_progress/future_energy/final_score` 任意一项立即失败。
- Critic 只允许当前/历史 `causal_progress,d_t`；注入全局 DP、未来峰值或终局奖励立即失败。
- Teacher/validation 字段不得进入 Actor tensor、归一化统计、cache key 或优化器特征。
- 同一 episode 的 Actor/Critic/Teacher cache key 不可混用；split/family 不成为模型输入。
- `confirm` 请求必须在读盘前触发 `SEALED_SPLIT_ACCESS`；dev/family 需冻结 evaluation plan。

### 5.2 记录与账本

- 四类记录 round-trip 后字段、shape、dtype、单位和 SHA 一致；未知 schema/缺失父 SHA typed rejection。
- 每个 transition 能追溯 reaction/episode/step/policy/physics/action/request/evidence/reward。
- `unattempted` 不写 failed；`censored_budget` 不写成功；`cost_complete=false` 不把总成本写 0。
- 缓存命中成本为 0 但保留生产者；原始尝试不删除。
- 中断后续写不重复 episode、不重复终局奖励、不重复收费；已 consumed batch 不可再次作为新 on-policy batch。

## 6. L4：fake backend 全闭环故障注入

建立确定性 fake，支持预设能量/梯度、坐标响应和以下故障：

| 场景 | 预期 |
|---|---|
| CONVERGED | 接受新帧，预算按真实 fake 成本扣减 |
| MAXITER_SOFT | 标近似松弛、软惩罚，不宣称包络条件 |
| ACTION_ILLEGAL | 父帧不变、无 QC、失败入账 |
| CONSTRAINT_FAIL / GEOMETRY_FAIL | 硬终止、父帧和证据保留 |
| SCF_FAIL→retry success | 减半一次、两条 attempt、原动作概率不变 |
| SCF_FAIL→retry fail | 硬终止、两次计费 |
| TIMEOUT / cancel | 进程组回收、truncated/censored 正确 |
| PARSER_FAIL / 错帧梯度 | 工程异常，不转化为化学 hard negative |
| checkpoint/resume | 同 RNG、采样链、优化器和记录，结果与连续运行一致 |

再执行 100 个 fake PPO iterations 作为工程 soak：无 NaN、无旧版本样本、无泄漏、无重复奖励；该测试不报告科学收益。

## 7. L5：冻结模型、PPO 与恢复

### 7.1 参考策略与参数隔离

- `FrozenReferenceMove` 在 `eval()+no_grad` 下与原 V6 输出 parity；CPU 优先 bitwise，GPU 容差预注册。
- 所有 EGNN/reference MOVE/PROCESS 参数 `requires_grad=False`，不在 optimizer；只训练 residual Actor 和 Critic。
- 零初始化残差复现 reference mean；非零初始化测试能检测错误接线。
- reference key mask 投影到 RP mask 后，非 RP mean/std/action 全零；V6-BASE/V7-A 使用同一 RP mask。

### 7.2 训练算法

- 单样本 PPO ratio/clip/value/KL/Flow 与手算一致；anchor KL 方向固定为 `anchor || current`。
- 变长 padding 不影响 ratio、GAE、loss 和 minibatch 数量。
- **优势归一化口径（Day-2 P0 修订，2026-12-05）**：advantage 的均值/标准差在**整个 rollout batch** 上计算一次并由全部 minibatch 继承；禁止按 minibatch 归一化——`minibatch_size=1` 时中心化优势恒为 0，策略梯度恒为 0，即 V7.0 PPO "actor 零更新" 的根因（optimizer 的 weight decay 仍在改变 `policy_version`，掩盖了停滞）。L4 差分门禁（`tests/v5/test_rp_l4_closed_loop.py`）：非退化 buffer（fake teacher、混合原子数、单样本 minibatch）上断言 `actor_grad_norm>0`、`actor_param_delta>0`、`approx_kl>0`、`ratio_std>0`、冻结参数与 buffer 变化严格为 0、runner 路径与直接调用路径更新后参数在数值容差内一致。
- **Reward schema v2（Day-2，合同 §9）**：`tests/kernel/test_rp_reward_v2.py` 以真实 `step_teacher`/`step_reward` 给六条虚拟轨迹打分（Oracle 最高正分、半步较低正分、碎步净进度≈0 且为负、往返无套利、错误分支受罚且跳跃刷不到分、提前 `PHYSICAL_ABORT` 严格劣于同状态正常推进）并单测 `MAXITER_SOFT` 准入判据（漂移/残余梯度/碰撞）与冻结尺度；`tests/v5/test_rp_reward_v2_loop.py` 在真实 `collect_episode` 回路上验证终局惩罚只加一次、连续 2 / 累计 5 软步熔断。真实重放证据：`outputs/v7/day2/replay/maxiter_soft_replay.json`（68 步，ORCA 6.1.1）。
- 整轮收集时旧策略冻结：`old_log_prob/value/advantage` 在采集时落盘并 detach，4 个 epoch 内不用新权重重新计算；更新后 batch 标记 consumed。
- `PPO epochs=4` 只增加 learner 样本呈现，不增加环境 QC。
- 越界拒绝、SCF 减半重试、Classic/专家 fallback 都不是“新 on-policy 动作”：它们要么作为同一宏转移的环境内部 attempt 保留原 raw log-prob，要么不进入 PPO 样本。
- 固定 σ 时 entropy 对 Actor 无梯度：不得宣称 entropy bonus 在调节探索；clip=0.15 与 4 epochs 不保证小 KL，须记录近似 KL 并支持提前停止。
- Stage 1 是在当前访问状态上重新获取教师标签的 DAgger 式监督适配，**不具备 PPO on-policy 资格**，其样本不得混入 Stage 2 的 PPO batch；Stage 2 每轮只用当前策略新采集的数据。
- Actor LR=1e-4、Critic LR=3e-4 各自生效；grad clip=0.5；梯度只到 residual/critic。
- 线性小问题上 value/actor loss 可下降；entropy、KL、clip fraction、shield rejection、cap 比例全部有日志。
- 50+50 与连续 100 iterations 的模型、optimizer、RNG、batch 顺序和记录一致。
- GPU 单 learner 串行，记录峰值显存；峰值+0.5 GiB 余量不得超过运行时当前空闲显存。

## 8. L6：本地 ORCA 8-episode smoke 与微并发压测

### 8.1 前置

- V6 基线、`LocalOrcaRelaxBackend`（`pes2ts_core/integration/local_orca/`）、ORCA/`otool_xtb`/xTB 版本完整；preflight 记录 `orca` 与 `otool_xtb` **二进制 SHA256** 与参数 SHA。
- 宿主重活 preflight OK：**commit 余量 ≥15 GiB**（owner 裁决，取代 v1.0 的 ≥20 GiB），无新增 Event 2004，无残留 `orca`/`otool_xtb` 进程，vmmem 与磁盘安全，cgroup/进程组覆盖全部子进程。
- 8 条来自 interaction-train，覆盖不同 N、active size、有无 spectator 和预期难易；不追求六臂矩阵。

### 8.2 验收（8 episodes：W=1×2 → W=4×6）

1. 先在 W=1 跑 2 条，基本正确后才到 W=4 跑 6 条；W=4 批次中**注入 1 条人为 timeout**，验证 `local_orca/runner.py` 的进程组 kill 生效且**无残留 `otool_xtb`/`orca` 进程**。
2. 真实 Cartesian 冻结原子约束 100% 满足；环境原子可松弛。
3. 最终 XYZ 与梯度文件坐标一致；同构型无约束 EnGrad 交叉验证通过。
4. 至少 2 个代表结构做中心有限差分，验证数值、符号与单位；步长/容差写入报告。
5. 若优化输出不能提供未投影梯度，保留最终 EnGrad 且计入每次成本。
6. 正常、MaxIter、SCF retry、timeout/cancel、parser/结果缺失都有可审计处理；故障可通过 `runner.py` 测试参数注入，不为制造失败破坏正常样本。
7. 8 episodes 全部有原始 WORK/RESULT 引用、全成本和终态；恢复提交不重复计算；exit 0 不被当作 CONVERGED。
8. 任何物理一致性失败均回到 L1/L4，不进入 Oracle。

### 8.3 微并发压测（~32 条轨迹）

- 规模：约 32 条轨迹，`OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1`，每实例 1 CPU/1 thread；W 扫 1,2,4,8，**W=12 仅在 commit 余量 >18 GiB 时可选**。
- 锁定 `W*` 的条件：并行效率 ≥70%（相对 W=1）、vmmem <20 GiB、commit 余量 ≥15 GiB、无 OOM/Event 2004/残留进程；取满足条件的高吞吐档。
- 任一 §0.1 熔断触发即降 W 并记录；该级结果只用于锁定 24H 窗口的正式 W，不报告科学收益。

## 9. L7：32 Oracle 与 128 Frozen-BC

### 9.1 Oracle 32

从 interaction-train 分层选择 32 个唯一任务，直接给定 IRC active 核坐标。记录 Oracle-relaxed 与参考路径的 active/spectator 偏差、能量、收敛、硬失败、实际 T/K/耗时和 OptTS 候选结果。

- 零物理可达支持或普遍副反应：停止 RL，检查环境、active core、初始构象和理论等级。
- 仅 spectator 持续偏离：区分环境失配与策略误差，不盲目加大 PPO。
- Oracle 是特权上限，绝不进入普通 Actor 输入、奖励归一化或部署排名。

### 9.2 Frozen-BC 128

在 128 个唯一任务上采集冻结 BC，得到实际 \(\bar T,\bar K,\bar t_g\)、内存、收敛、教师误差、PROCESS 误差和奖励尺度。冻结 `C_ref/l_max/h_s/window`、候选规则和后续预算。

Stage 1 先做 3×128 train episodes；只有预注册改善条件满足才做第 4–5 轮。V7-A/V7-B 报告分开，在线 Flow 若已足够，允许直接得出“不必 PPO”。

> **24H 窗口口径（owner 裁决）**：L7 规模不变（32 Oracle + 128 Frozen-BC），但 24H 窗口内 Stage 1 只做 **2 轮×128**，Mini-PPO 为 **10 iter×B=16 = 160 条轨迹**；Oracle 约束失败 >20% 即停在 L7。

## 10. L8：128 可行性、512 pilot 与统计

### 10.1 规模口径

| 阶段 | 唯一任务 | 学习/评估安排 | 科学用途 |
|---|---:|---|---|
| 8 smoke | 总共 8 | 工程链路，不做六臂 | 物理与记录正确 |
| 32 Oracle | 32 | Oracle + 对应基线，特权分账 | 环境支持 |
| 128 feasibility | 128 | A/B/C/D 单 seed 工程对照；B/C/D 至少在共同 32-task 哨兵上三 seed；V6-BASE 匹配 | 稳定性、成本实测，不作显著性否决 |
| 512 pilot | 512 | A/B/C/D 三 seed 冻结策略配对评估；在线训练另账；V6-BASE 对应 checkpoint | 主比较、三 seed、预算签认 |
| 5K batch | 5,000 | 最多 1 个 RL 冠军+必要 baseline；具体 episodes 在 512 后冻结 | 训练支持域扩展，不是独立泛化测试 |

“三 seed”是同一批反应上的三次模型重复，不增加独立反应数。V7-ORACLE 不参与可部署策略排名。

**计数口径必须冻结（防止 5K 被误读）**：5,000 是**唯一任务/curve 数**，不是 episode 总数。若把六臂×三 seed 全部铺到 5,000 个唯一任务上，仅冻结评估就是 `5,000×18=90,000 episodes`；若再叠加 C/D 各三 seed、`U_max=100`、`B=32` 的在线 PPO，则另加 `2×3×100×32=19,200 episodes`。三类 episode 必须分账，且首轮明确禁止“六臂×三 seed 全 5K”。保守包络（每 episode 48 步×25 MaxIter=1,200 优化迭代槽位，非实际调用数）下，90,000 episodes 已达 **1.08 亿槽位**，足以说明该组合必须先经 512 实测重估。

### 10.2 主比较与门

- **主比较**：V7-D vs V7-B，在 verified/物理成功率非劣下比较全量成本。
- **关键归因**：V7-C vs V7-A（PPO 独立贡献）、V7-C vs V7-D（Flow 增量）、V7-A vs V7-B（在线监督增量）、V6-BASE vs V7-A（物理环境增量）。
- 次要比较采用 Holm 校正；以 canonical reaction group 为独立单位，反应级配对 bootstrap 10,000 draws，种子作为第二层变异来源。
- 至少 2/3 seeds 同向，且无一 seed 出现灾难性安全退化。512→5K 若作为验证性主战役，主成本改善 95% CI 下界应 >0；否则留在 train 侧研究。

### 10.3 训练稳定性停止条件

- NaN/Inf、KL 爆炸、熵崩塌、动作长期饱和、value loss 不可控或三 seed 一致退化；
- 成功率非劣界失败、hard failure 明显上升或全成本持续高于在线 Flow；
- 512 主比较成本改善 95% CI 上限≤0，停止以扩量掩盖无效；
- 未经重新签认不得增加 `U_max`、seed、arm、重试或验证预算。

## 11. L9：本机并行计算压力测试

### 11.1 资源模型

每 ORCA 实例 1 CPU/1 thread，16 个物理核是重 QC 的理论上限，32 逻辑 CPU 不是 32 个等效重计算 slot。GPU 仅单 learner，三 seed 串行。

\[
w_{\rm mem}=\left\lfloor\frac{M_{\rm cap}-M_{\rm base}-M_{\rm learner}-M_{\rm IO}}{M_{\rm worker,p95}}\right\rfloor,
\qquad W_{\rm chosen}=\min(W_{\rm CPU},w_{\rm mem},W_{\rm backend},W_{\rm IO}).
\]

cgroup 必须覆盖 ORCA、`otool_xtb` 及全部 helper；OMP/MKL/OpenBLAS/NumExpr=1。每 worker 独立 scratch、日志、进程组和取消句柄。

### 11.2 分阶段压力矩阵

| 压测级 | 后端与工作 | W 扫描 | 目的 |
|---|---|---|---|
| P0 fake scheduler | ≥200 合成 steps/档 | 1,2,4,8,12,14,16,24,32 | 队列、尾波、取消、记录，不报告 QC 吞吐 |
| P1 real single-step | 固定结构，每档至少 `4W` steps | 1,2,4,8,12,14,16 | 单步耗时、内存、I/O、线程放大 |
| P2 short rollout | B=32、8 步/episode | 4,8,12,14,16 | 尾波、episode 吞吐、失败率 |
| P3 mixed rollout | 64 个代表任务、实际预算 | 1,4,8,12,14；16 边界诊断 | 混合原子数/路径长度下的持续效率 |
| P4 learner+rollout | 3 个 PPO iterations、B=32 | 4,8,12（14/16 条件） | GPU 更新与 QC 并行争用、权重同步 |

W=24/32 仅 P0 或单独过订阅诊断，不进入正式候选。正式 PPO B=32 不变：W=12/14 会有尾波，必须实测，不能通过改 B 掩盖。

### 11.3 采样与重复

- 每档先冷启动一次，再至少 3 次受控重复；W=1 在序列首尾各跑一次以检测热态/缓存漂移。
- 固定任务、初始结构、策略版本、物理版本、预算和输出保留策略；压测不用于模型选择。
- 采样间隔≤2s：CPU 实际利用、每 worker 状态、匿名/页缓存、vmmem、宿主 commit、磁盘空闲/IO、GPU 显存/利用、进程数。
- 汇总 p50/p95/p99 step wall、episodes/h、gradients/h、CPU core-hours、加速比、效率、尾波占比、失败/重试/timeout 和结果完整性。

\[
\mathrm{Speedup}(W)=T_1/T_W,
\qquad \eta(W)=\mathrm{Speedup}(W)/W.
\]

### 11.4 放行阈值

正式 W 取满足以下条件的高吞吐档，而非简单取最大 W：

- 相对上一档吞吐仍增长，P3 持续效率建议 ≥70%；
- p95 step wall 相对 W=1 增幅≤50%，无持续排队失控；
- hard failure/timeout 相对 W=1 增加≤1 pp，所有结果完整；
- 无 Event 2004、无宿主/DSH OOM、无 `oom_kill`、无 swap、无僵尸进程；
- vmmem 稳态≤16 GiB、峰值<20 GiB，重活 commit 余量≥15 GiB；
- 磁盘余量满足本批 WORK/RESULT+trajectories+checkpoint，并预留≥60 GiB；
- GPU 峰值+0.5 GiB 余量不超过当前空闲量。

**立即停止并降档**：commit<12 GiB、vmmem≥20 GiB、Event 2004、重复 GPU OOM、线程失控、scratch 冲突、恢复重复收费、非法结果被接受或预测成本超授权。

### 11.5 初始执行建议

资源释放后，smoke 从 W=1→4；feasibility 以 W=8 为默认候选；W=12/14 只有效率和内存门通过才启用；W=16 仅边界诊断。正式配置记录 `episodes_per_batch=32` 与 `orca_workers=<measured>` 两个独立字段。

## 12. L10：5K 扩展与独立科学验收

### 12.1 5K 数据核验

- 父 `subsets.pool["5k"]`：5,000 唯一 ID、50K 严格前缀、dev/confirm ID 交集 0。
- 父 SHA `c0d2cb2a…f3`；`sha256("\\n".join(ids))`（无末尾换行）`8e6b85f4…bc`。
- 历史同名单为 4,994 canonical groups；Wave 0 用当前 crosswalk 重算并冻结组映射。
- 每 seed 复用 curve/CRG 隔离的 80/20 inner split，名单与 SHA 入 run；禁止按帧拆分。

### 12.2 5K 预算签认

用 512 实测参数重算：在线训练 episodes、冻结评估 episodes、Oracle episodes、梯度/能量/Hessian/OptTS 调用、CPU 核时、wall、磁盘和 GPU。`U_max=100/seed/RL arm` 不得缺省；C/D 若均跑满，单 PPO 采集为 19,200 episodes，不能误写为 5,000。

5K 只扩预注册冠军和必要 baseline；未通过 512 的 arm 不进入。任一失败候选保留，不从 45K 余池替换。

### 12.3 严格验证与外部集

- Top-1/Top-3 使用相同候选预算；xTB→DFT 前执行 preparation；OptTS/Freq/双向 IRC/端点身份复用现有独立链。
- 训练与内层指标不进入外部集调参。V7 evaluation plan 先冻结模型、阈值、成本、worker 和统计规则，再访问获准的 dev/family_holdout。
- dev 589 须披露历史暴露，不称 untouched test；family_holdout 用于家族泛化；confirm 本批不启用，若未来终评须单独授权且一次性执行。
- 主报告为全输入严格成功率、`C_verified`、总 gradients/verified TS、OptTS attempts/verified TS、P90 成本和删失；代理曲线指标为次要证据。

## 13. 产物与报告模板

每阶段独立目录，不覆盖旧 run：

```text
outputs/v7/<campaign>/<stage>/
  run_manifest.json
  resolved_config.json
  preflight.json
  transitions/  teacher_records/  episodes/
  costs.jsonl  resource_samples.csv  attempts.jsonl
  metrics.json  failures.json  censored.json
  oracle_report.json          # L7 only
  parallel_summary.json       # L9 only
  validation_results.jsonl    # L10 only
  report.md  sha256_manifest.json
```

`parallel_summary.json` 至少含每 W 的 episodes、唯一任务、arm/seed、实际步数、梯度调用、wall/CPU、吞吐、效率、P50/P95/P99、内存/commit/GPU、失败与结论。`report.md` 必须区分实测、估算、fake、真实 xTB 和 DFT 证据。

## 14. 22+ 项最终检查清单

### Gate 0 数据与物理

- [ ] 原子映射、电荷、多重度、反应图、RP/参考 mask 一致
- [ ] ORCA/otool_xtb/xTB 二进制 SHA、seed/参数/配置 SHA 冻结；`local_orca/runner.py` 为唯一 ORCA 启动点
- [ ] 真实冻结约束、单位、同帧 EnGrad、有限差分通过
- [ ] 旋转、平移、置换、反 intent 与重采样通过
- [ ] 全尝试成本、版本与 provenance 完整
- [ ] LOC/架构/文档门全绿

### Gate 1 教师与 Oracle

- [ ] 自评分、插值、偏移纠偏、停滞/回退/早停 fixture 通过
- [ ] 因果与全局配准严格分离
- [ ] 32 Oracle 有明确可达性与误差归因
- [ ] 128 BC 的成本/收敛/教师/PROCESS 分布冻结
- [ ] 正式参数不由 dev/family 调得

### Gate 2 RL 工程

- [ ] frozen adapter、零残差、参数隔离和 strict load 通过
- [ ] Gaussian/log-prob/越界拒绝/SCF retry 语义正确
- [ ] GAE、terminated/truncated/censored 与 consumed 正确
- [ ] Actor/Critic/Teacher 无未来泄漏，confirm 未读
- [ ] 三 seed 小批稳定、exact resume、独立 Benchmark 通过
- [ ] fake 100 iterations soak 完成且不冒充科学结果

### Gate 3 资源与科学

- [ ] 真实 W 扫描、持续效率、尾波、宿主资源门通过
- [ ] 128/512 的配对三 seed、全费用与失败分布支持扩量
- [ ] 5K 计数、U_max、episodes 分账、磁盘与总预算签认
- [ ] OptTS/Freq/IRC/端点身份按相同候选预算验证
- [ ] V7-D 相对 V7-B 的收益在独立统计中成立，或如实保留负结果
- [ ] 全部原始轨迹、失败、删失、成本和报告可复核
