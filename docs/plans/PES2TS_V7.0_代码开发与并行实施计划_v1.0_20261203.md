# PES2TS V7.0 代码开发与并行实施计划

> **状态**：Active-Proposed v1.1（文件级开发计划；执行前须完成工作树集成与 Wave 0 签认）
> **层级**：L2 工程执行 / ADR-0037 与 RP-RL Contract v1 的实现映射
> **取代关系**：取代原草案的独立 `pes2ts/{models,physics,teacher,rl,benchmark}` 与新训练器目录建议；科学设计不变
> **上游依赖**：[ADR-0037](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)、[RP-RL 冻结研究方案](PES2TS_V7.0_RP-RL_冻结研究方案_v1.0_20261203.md)、[RP-RL Contract v1](../contracts/PES2TS_RP_RL_Contract_v1.md)、[ADR-0036](../design/decisions/ADR-0036-功能分区与单一训练引擎.md)
> **下游消费者**：四个开发 Agent、本地 ORCA 执行器维护方、独立评测方、代码审查与 CI
> **当前版本**：v1.2 @ 2026-12-05（Day-2 P0：§优势归一化口径、resume 数值容差等价、optimizer weight decay 取配置值；v1.1 @ 2026-12-03：owner 裁决本地 ORCA 执行器 `LocalOrcaRelaxBackend`；ACP-RP-1/2/3 延后、不阻塞 V7.0）

## 1. 实施原则与当前工作树

> **配套**：[代码体系：位置规模与复用依赖](PES2TS_V7.0_代码体系_位置规模与复用依赖_v1.0_20261203.md) 给出实测 LOC、A/B/C/D 复用分类、新文件清单与容量方案；本文件只给工作包与执行顺序。

1. 从同一集成 commit 开工。当前工作树存在未提交的 V6.1 数据、模型、trainer、配置和文档改动，先由 integrator 完成审查/测试/提交，禁止四个 Agent 在其上互相覆盖。
2. 遵守三板块：`pes2ts_core` 禁 torch；`pes2ts_data` 管离线真值/教师/划分；`pes2ts_v5` 是唯一训练评测引擎；`infra` 只做门禁与运维。
3. 遵守单一入口：`python -m pes2ts_v5.runner {train,eval,smoke}`。V7 由 `model.kind` 与 `training.mode` 选择，不新增 `run_v7_*.py`。
4. 所有 `.backward()` / `optimizer.step()` 只在 `pes2ts_v5/training/`。PPO 是现有 trainer 的算法策略扩展，不创建第二框架。
5. 活跃新增文件 ≤350 行；不新增 `v7_*.py`；实验差异写 `config/experiments/*.yaml`。
6. 正式 QC 经 `RelaxBackend` 协议执行。V7.0 高频内环由 `pes2ts_core/integration/local_orca/` 的 `LocalOrcaRelaxBackend` 调用本机 `/opt/orca_6_1_1/orca`（ORCA 6.1.1，owner 2026-12-03 对 R3 的有界例外）；PES2TS 业务层只实现科学请求、证据验证和结果解释，`local_orca/runner.py` 是唯一可启动 ORCA 的模块，不建第二资源调度器；ACP `OrcaConstrainedOpt` 为后续实现。
7. 每个 PR 同步新增 fixture、typed rejection、成本与 provenance；测试替身不得进入生产 backend。

## 2. 冻结的跨模块接口

Wave 0 由 integrator 统一合并，A–D 不得各自改签名。

```python
def select_active_core(
    reaction_graph: ReactionGraph,
    *,
    atom_count: int,
) -> ActiveMask: ...

def build_relax_request(
    state: RPPhysicalStateV1,
    action: RPActionV1,
    config: RPPhysicsConfigV1,
) -> dict: ...

def relax_step(
    state: RPPhysicalStateV1,
    action: RPActionV1,
    *,
    backend: RelaxBackend,
    config: RPPhysicsConfigV1,
) -> RPTransitionRecordV1: ...

def teacher_at_step(
    reference: IRCCurveBundle,
    trajectory_prefix: RPTrajectoryPrefix,
    *,
    alignment: CausalAlignmentConfig,
) -> RPTeacherRecordV1: ...

def score_trajectory(
    trajectory: RPTrajectory,
    reference: IRCCurveBundle,
    *,
    alignment: GlobalAlignmentConfig,
) -> RPCurveScoreV1: ...

def ppo_loss(
    batch: RPOnPolicyBatch,
    *,
    new_policy: RPPolicyOutput,
    values: Tensor,
    config: RPPOConfig,
) -> RPLossBreakdown: ...
```

`RelaxBackend`（`submit/recover/validate`）有两个实现：`LocalOrcaRelaxBackend`（**真实**，`pes2ts_core/integration/local_orca/`，调用 `/opt/orca_6_1_1/orca`）与 `FakeRelaxBackend`（仅测试，证据标 `fake`）；ACP 为后续实现，接入不改签名。上述六个签名由 Wave 0 冻结（登记于 `pes2ts_core/contracts/rp_frozen.py`）。`ppo_loss` 不执行反向；trainer 统一执行反向与 optimizer step。

## 3. 目标目录与文件级所有权

### 3.1 Core：化学、物理合同、环境与非学习教师数学

| 文件 | Owner | 内容 | 关键测试 |
|---|---|---|---|
| `pes2ts_core/contracts/rp_actions.py` | Integrator | State/Action/ActionSpace、schema 常量与 typed error | 动作合同/拒绝 |
| `pes2ts_core/contracts/rp_records.py` | Integrator | Transition/Teacher/Episode/ValidationCost 与序列化摘要 | 合同 round-trip/SHA/拒绝 |
| `pes2ts_core/contracts/rp_relax.py` | Integrator | `build_relax_request`、`RelaxBackend` Protocol（submit/recover/validate）、`RPPhysicsConfigV1` | 协议 round-trip、fake/real 类型区分 |
| `pes2ts_core/contracts/rp_frozen.py` | Integrator | 六个冻结签名登记与 SHA | 签名漂移即失败 |
| `pes2ts_core/g1/active_core.py` | A | 有向键编辑→固定核 mask；0-based position；1-hop 仅独立配置 | 成/断/键级、空核、重复边、置换 |
| `pes2ts_core/generation/planning/rp_shield.py` | A | active mask、0.20 Å 上限、碰撞/合法性；越界拒绝不 clamp | 原动作概率、非法无 QC、非核零动作 |
| `pes2ts_core/generation/planning/rp_environment.py` | A | `relax_step`、父帧、重试、状态机、预算扣减；只依赖 `RelaxBackend` | 全状态/terminated/truncated |
| `pes2ts_core/generation/planning/rp_candidates.py` | A | Candidate Buffer、确定性提交/停滞/回退规则 | q 不单独停止、Top-1 一致 |
| `pes2ts_core/generation/planning/rp_fake_backend.py` | A | `FakeRelaxBackend`：确定性 fake，预设能量/梯度/坐标响应与故障注入；证据标 `fake` | 生产路径拒绝 fake、全故障表 |
| `pes2ts_core/integration/local_orca/request_builder.py` | A | 由 `pes2ts_rp_relax_request_v1` 生成 ORCA 输入（Cartesian 冻结、LooseOpt/MaxIter=25、%pal=1）、幂等 SHA | 原子序/单位/电子态/动作绑定、输入文本 golden |
| `pes2ts_core/integration/local_orca/runner.py` | A | 唯一启动 `/opt/orca_6_1_1/orca` 的模块：argv-only（禁 `shell=True`）、独立进程组、wall timeout、kill 与回收、`truth_guard` 白名单 | 零退出不冒充成功、timeout 后无残留 `orca`/`otool_xtb` |
| `pes2ts_core/integration/local_orca/parser.py` | A | 解析能量、Engrad 梯度、收敛判据、SCF、Q/WBO 可用性、迭代/评估计数 | 错帧、缺梯度、未收敛、成本 null |
| `pes2ts_core/integration/local_orca/validator.py` | A | `LocalOrcaRelaxBackend` + `pes2ts_rp_relax_evidence_v1` 验证（同帧 E/g/XYZ、二进制 SHA） | exit 0≠CONVERGED、错帧、同帧不一致 |
| `pes2ts_core/evaluation/irc_curve.py` | B | 顺序对齐、Cartesian/质量加权弧长、插值 | 自身、重采样、反向 |
| `pes2ts_core/evaluation/causal_alignment.py` | B | 局部前向窗口、跳跃限制、signed 回退 | 只用前缀、禁止未来 |
| `pes2ts_core/evaluation/global_alignment.py` | B | Monotonic DP/DTW，终局调用 | 停滞/回退/提前终止 |
| `pes2ts_core/evaluation/vector_field.py` | B | 切向+纠偏、κ=0.5、active target bound | 平移/旋转、平行偏移 |
| `pes2ts_core/evaluation/curve_metrics.py` | B | S_dir/D_flow/D_spec/coverage/backtrack | 手算、零分母、重采样 |
| `pes2ts_core/integration/validation.py` | D 只复用 | 现有 OptTS/Freq/IRC `ValidationResult`，不复制 | 既有回归 |
| `pes2ts_core/integration/acp/stage_cli.py` | D 只复用 | 现有独立精修/验证链 | 既有 ACP fixtures |

> **ACP-RP-1/2/3 延后说明**：ACP 仓库侧的 `ACP-RP-1`（`OrcaConstrainedOpt`、Cartesian 冻结、LooseOpt/MaxIter、provenance）、`ACP-RP-2`（同帧未投影梯度、Q/WBO 和成本）、`ACP-RP-3`（有界 worker、取消、进程组回收和资源采样）**不再是 V7.0 的阻塞前置**（owner 2026-12-03 裁决，ADR-0037 v1.1 D3）。其中进程组回收、同帧梯度和 provenance 的要求已由 `local_orca/` 的 `runner.py`/`parser.py`/`validator.py` 在 PES2TS 本机原型内承担；ACP 接入时作为 `RelaxBackend` 的另一实现补回，不改 §2 签名。

### 3.2 Data：真值隔离、教师包、5K cohort 与记录读取

| 文件 | Owner | 内容 | 关键测试 |
|---|---|---|---|
| `pes2ts_data/ingest/rp_irc_teacher.py` | B | 经 `truth_bridge` 构建训练侧 IRC Curve Bundle；访问日志/SHA | 未授权/confirm 读前拒绝 |
| `pes2ts_data/readers/rp_teacher.py` | B | 只读标准化教师包，校验参考身份和 bundle SHA | 错误来源/方法/原子序拒绝 |
| `pes2ts_data/splits/rp_cohort.py` | D | 读取 5K 前缀、复用 seed 内层划分、写角色/SHA | 5,000 唯一、dev/confirm 零交集 |
| `pes2ts_data/readers/rp_records.py` | D | 只读 transition/teacher/episode/cost 记录 | schema/SHA/缺字段/删失 |
| `data/manifests/v7_rl_pilot_5k_v1.json` | Integrator | 父 manifest、选择器、计数与 SHA 的轻量指针，不复制 5K ID | 机器可核验 |

`rp_irc_teacher.py` 是唯一允许接触原始 IRC 的 V7 新模块。rollout、Actor、Critic、在线环境不得 import 它或 `truth_bridge`；它们只读已授权的 train teacher bundle。**不复活**已冻结的 `pes2ts_data/builders/`（其 6,077 行已冻结至 tag `archive/data-builders-20261124`）；教师构建代码放现有 `ingest/`，纯读取放 `readers/`。

### 3.3 V5 引擎：Actor、rollout、PPO 与 Benchmark

| 文件 | Owner | 内容 | 关键测试 |
|---|---|---|---|
| `pes2ts_v5/models/rp_rl/actor.py` | C | `eval+no_grad` frozen reference adapter + 零初始化等变残差；部署视图 | 零残差 parity、SO(3)、非核零、冻结参数不在 optimizer |
| `pes2ts_v5/models/rp_rl/distribution.py` | C | masked Gaussian、采样、逐维 log-prob | 手算 ≤1e-6、Shield 边界 |
| `pes2ts_v5/models/rp_rl/critic.py` | C | 冻结池化+特权标量 MLP；独立输入视图 | 未来哨兵、形状、有限梯度 |
| `pes2ts_v5/models/rp_rl/model.py` | C | Actor-Critic 包装、参数组、checkpoint/capability map | 冻结参数、strict load、哈希 |
| `pes2ts_v5/data/rp_views.py` | C | Actor/Critic/Teacher 三分视图构造 | 泄漏哨兵、缓存不串视图 |
| `pes2ts_v5/data/rp_rollout.py` | C | 策略推理→Shield→backend→记录；policy version 固定 | 不在 episode 内更新权重 |
| `pes2ts_v5/data/rp_batch.py` | C | on-policy batch、GAE 输入、minibatch、consumed 标记 | 禁历史 replay、变长轨迹 |
| `pes2ts_v5/data/rp_records.py` | C | 原子写 run 内记录、manifest、resume 索引 | 中断恢复、追加写、SHA |
| `pes2ts_v5/losses/rp_rl.py` | C | PPO clip、value、KL、Flow 及分项日志 | 手算、mask、系数/有限性 |
| `pes2ts_v5/training/gae.py` | C | γ=1、λ=0.95、终局/截断 bootstrap | 四种终止手算 |
| `pes2ts_v5/training/ppo.py` | C | 4-epoch 更新策略、ratio/KL/clip 统计；无独立 optimizer | 当前 batch 4 epoch 后 consumed |
| `pes2ts_v5/training/flow_adaptation.py` | C | 3–5 轮 DAgger 式监督适配策略（非 PPO 样本），返回 loss 与报告 | 只训 residual、冻结 anchor、与 PPO batch 隔离 |
| `pes2ts_v5/training/trainer.py` | Integrator+C | 最小扩展：调用 PPO/Flow loss，统一 backward/step/checkpoint/resume | 既有 V6 parity、exact resume |
| `pes2ts_v5/training/rl_runner.py` | C | runner 内部装配函数，不是 CLI/第二训练循环 | 单一入口、配置哈希 |
| `pes2ts_v5/configs/rl.py` | C | Physics/Actor/PPO/Reward/Rollout/Resource 严格 config | 未知字段/非法组合拒绝 |
| `pes2ts_v5/evaluation/rp_benchmark.py` | D | 六臂同预算评价、反应级配对统计 | 不用训练 reward 选测试结果 |
| `pes2ts_v5/evaluation/rp_cost.py` | D | 全尝试、全阶段成本、零成功处理；复用 `pes2ts_core/flywheel.py::{cost_ledger,aggregate_costs}` | 失败/重试/null/缓存 |
| `pes2ts_v5/evaluation/rp_resources.py` | D | 吞吐、加速比、效率、P50/P95/P99、宿主资源汇总 | W=1 基线、异常分母 |
| `pes2ts_v5/runner.py` | Integrator | 分发 `model.kind=rp_rl`；保持 train/eval/smoke | 旧命令回归 |

### 3.4 配置与测试

- `config/experiments/rp_rl_smoke.yaml`、`rp_rl_oracle.yaml`、`rp_rl_bc.yaml`、`rp_rl_flow.yaml`、`rp_rl_ppo_kl.yaml`、`rp_rl_ppo_flow.yaml`、`rp_rl_stress.yaml`：只描述实验，不写分支逻辑。
- `tests/kernel/test_rp_contract.py`、`test_rp_active_core.py`、`test_rp_teacher.py`、`test_rp_environment.py`。
- `tests/data/test_rp_teacher_ingest.py`、`test_rp_cohort.py`、`test_rp_records.py`。
- `tests/v5/test_rp_actor.py`、`test_rp_distribution.py`、`test_rp_gae.py`、`test_rp_ppo.py`、`test_rp_rollout.py`、`test_rp_benchmark.py`、`test_rp_resources.py`。
- 真实本地 ORCA 测试沿用 `pytest.ini` 的 `orca/xtb/acp` 标记，默认 CI 不调用真算；`local_orca` 的解析器测试用内嵌输出 fixture，不依赖二进制。

## 4. Wave 0–4 详细工作包

### Wave 0 · 契约与集成基线（1 个集成 PR）

| WP | 工作 | 交付/退出条件 |
|---|---|---|
| W0.1 | 审查并集成现有 V6.1 工作树；锁定 commit、模型与数据资产 | 全部门禁有基线；不得覆盖他人未提交修改 |
| W0.2 | **LOC 硬门**：v1.0 基线 `data+v5+infra=25,202/25,500`；owner 已于 2026-12-03 批准 `MAX_ACTIVE_LOC`→**28,000**，Wave 台账 W0 170 / W1 220 / W2 900 / W3 1,170 | `arch_guard` 常量更新为 28,000；累计超 28,000 即停止并报告，不做第二次自动加码；不得把 v5 代码塞进 core 规避 G6 |
| W0.3 | 实现 RP 合同、5K 指针 manifest、四类 fixtures、目录 ownership | A–D 使用同一接口；schema SHA 固定 |
| W0.4 | active mask 对齐与 frozen adapter | RP=ΔE 原子并集；现有 forward-view 还含 CV、Classic 含全部 driver，逐项映射；reference `eval+no_grad` parity |
| W0.5 | 版本与 provenance 模板 | ORCA 6.1.1、otool/xTB、charge/multiplicity、方法、seed、代码和配置 SHA 字段齐全 |
| W0.6 | fake backend 与最小反应 fixture | 不依赖 ORCA 即可测试完整 episode |
| W0.7 | G–V campaign 草案与预算模板 | `V7.0-RP-RL` 唯一 ID；旧 V7-A/B/C 历史名不复用 |

### Wave 1 · 四 Agent 并行（接口冻结后）

| Agent | PR 序列 | 估计工作量 | 不依赖其他方可完成 |
|---|---|---:|---|
| A Physics | A1 active core+Shield；A2 local_orca request/parser/validator；A3 environment/state machine+fake backend；A4 真实 ORCA smoke（8 episodes，含 1 条注入 timeout） | 6–8 人日 | fake 下全部单测；真实 smoke 不再等 ACP |
| B Teacher | B1 curve+alignment；B2 vector field+metrics；B3 teacher ingest/bundle；B4 Oracle scorer | 6–8 人日 | 合成曲线与授权 train 小样本 |
| C RL | C1 Actor/distribution/Critic；C2 views/rollout/batch；C3 GAE/loss/PPO；C4 Flow+trainer 接线 | 8–10 人日 | fake backend 全链路、CPU 单步更新 |
| D Benchmark | D1 cohort/records；D2 cost/resources；D3 六臂 harness；D4 独立验证/统计 | 6–8 人日 | fixture 上盲评与成本/划分审计 |

**集成纪律**：A/B 不修改 `pes2ts_v5/training/trainer.py`；C 不修改 `local_orca/` 与 `contracts/rp_relax.py`；D 不修改 reward、模型或训练目标。integrator 独占 runner/trainer/config 核心合并并审查最终 diff。

### Wave 1 · 24H 窗口规模与熔断

- L6 = 8 条真实 ORCA smoke + 约 32 条轨迹微并发压测（W 扫 1,2,4,8，可选 12）；L7 = 32 Oracle + 128 Frozen-BC；Stage 1 Flow = 2 轮×128；Mini-PPO = 10 iter×B=16 = 160 条轨迹。
- 宿主 preflight（真实 ORCA）：commit 余量 ≥15 GiB；记录 `orca` 与 `otool_xtb` 二进制 SHA。
- 熔断：commit <12 GiB 或 vmmem >20 GiB 或残留 `orca`/`otool_xtb` 进程 → 降 W；>60 s/episode → 计划减半；Oracle 约束失败 >20% → 停在 L7。
- 24H 窗口**不**跑 OptTS+Freq+双向 IRC；只持久化候选几何与证据（L10 解耦）。

### Wave 2 · 物理与教师联调（禁止 PPO）

1. A 提供真实 `LocalOrcaRelaxBackend` 的 `relax_step`；B 提供 IRC bundle 与评分；D 独立复核单位、坐标和成本。
2. 跑 `IRC Oracle → Local ORCA Relax → Flow Scoring`，先 8 条 smoke，再 32 条 Oracle。
3. 交付 `oracle_report.json`、失败分类、约束完整性、EnGrad/有限差分报告、Oracle 可达性与资源分布。
4. 任一原子映射、梯度或约束门失败即停；不得用调 reward 掩盖环境问题。

### Wave 3 · Frozen-BC 与 Flow Adaptation

1. 冻结 V6 参考策略，采集 128 条真实 BC 轨迹；统计 T、K、gradient time、收敛、教师误差、PROCESS 误差和奖励尺度。
2. 冻结 `C_ref/l_max/h_s/window`、候选规则与预算；生成 V7-A 报告。
3. 执行 3 轮×128 条 Stage 1；第 4–5 轮只在预注册条件满足时增加。
4. 产出 V7-B、适配后 KL anchor 与“是否仍需 RL”的裁决。原始 V6 权重不改。

### Wave 4 · PPO 与逐级扩量

```text
for iteration in range(100):
    assert all_rollout_workers.policy_version == current_version
    trajectories = collect_fresh_on_policy(B=32, W=frozen_worker_count)
    teacher = score_causal_prefixes(trajectories)
    terminal = score_complete_trajectories(trajectories)
    batch = compute_gae(teacher, terminal, gamma=1.0, lambda=0.95)
    assert batch.collection_policy_version == current_version
    trainer.update(batch, epochs=4, ppo=True, flow=True, kl=True)
    batch.mark_consumed()
    benchmark.evaluate_frozen_candidate()
    database.append_and_hash(trajectories, batch, update_report)
    checkpoint_new_policy_version()
```

先在 fake backend 做 100 iterations 工程回归，再做 128 条真实单 seed feasibility；512 条三 seed 后才决定 5K finalists。真实 run 每轮必须冻结权重，不能异步混入多个 policy version。

## 5. PPO 实现专项清单

1. **概率**：old/new log-prob 都对同一 raw sampled action、同一 active mask 计算；非核维不参与求和。
2. **Shield**：保存采样与执行两套动作；越界/非有限 typed rejection 且不提交 QC，禁止 clamp；SCF 减半是另计费的后续 attempt；统计 rejection/retry rate。
3. **KL**：锚点是 Stage 1 后冻结策略；明确是 `KL(old_anchor || current)` 还是反向，首轮固定 `anchor || current` 并在分布小样本手算。
4. **优势**：terminated 不 bootstrap；外部 truncated 按预注册规则 V(s_T) bootstrap 或删失，不能与硬失败同写；归一化矩在整 batch 上计算一次并由 minibatch 继承（禁止按 minibatch 归一化，见测试方案 §7.2）。
5. **变长 batch**：按 transition mask 计算 ratio/value/flow，padding 不贡献 loss/log-prob/GAE。
6. **损失尺度**：Flow 除 `K*d0²`，reward 分项和梯度占比逐轮记录；value/actor 使用各自 LR。
7. **冻结参数**：EGNN、reference MOVE、PROCESS 无梯度且 optimizer 不包含；gradient hook 断言。
8. **on-policy**：同一 batch 可 4 epoch，更新后 consumed；任何旧版本样本进入新 iteration 都拒绝。
9. **恢复**：保存 actor/critic/optimizer/RNG/iteration/minibatch 顺序/reward spec/policy version；50+50 与 100 **数值容差内**等价（RNG、optimizer 状态与离散记录严格相等；逐位等价在本 CPU 平台不成立，2026-12-05）。optimizer 的 weight decay 取配置值（0.0），零梯度参数不得漂移。
10. **数值安全**：ratio 使用 `exp(clamp(log_ratio))` 前检查有限值，KL/entropy/grad/loss 全记录；NaN/Inf typed abort，不静默跳过。

## 6. 代码审查与合并顺序

推荐 PR 顺序：

```text
PR00 合同/夹具 → PR01 active-core+Shield → PR02 local_orca request/parser/validator
→ PR03 IRC curve/vector field → PR04 Actor/Critic/distribution
→ PR05 environment+rollout+records → PR06 reward+GAE+PPO
→ PR07 runner/trainer/config 接线 → PR08 Oracle/BC/Flow
→ PR09 独立 Benchmark/压测 → PR10 真实小批与 5K 扩量
```

每个 PR 必须提供：

- 变更接口与父 SHA、owner、影响面、回滚点；
- 新测试及负例，旧 `tests/{kernel,data,v5}` 回归；
- `python infra/governance/arch_guard.py --json`、`docs_consistency --strict`、`check_docs_links.py`、`render_gv_map.py --check`；
- 若触真实 QC：`pes2ts_rp_relax_request_v1`/`evidence_v1`、真实成本、失败与取消记录；否则明确 `new_QC_calls=0`；
- 无 350 行以上新文件、无战役版本文件名、无第二 CLI/反向站点、无历史 import；除 `local_orca/runner.py` 外无任何模块启动 ORCA。

## 7. 完成定义（DoD）

代码完成不等于科学完成，分四级登记：

| 等级 | 证据 |
|---|---|
| `implemented` | 文件接线、类型检查、静态门禁完成 |
| `fixture_passed` | fake backend、数学/概率/记录/恢复测试全绿 |
| `smoke_passed` | 真实本地 ORCA 8 条（含 1 条注入 timeout，无残留进程）、约束/梯度/成本验证通过 |
| 科学评测 | 32 Oracle、128/512 消融、三 seed、独立 OptTS/Freq/IRC 与全成本 |

只有最后一级才能讨论 V7-D 是否优于 V7-B、是否降低 verified-TS 成本；任何阶段失败都保留负结果，不通过修改独立 Benchmark 改善结论。
