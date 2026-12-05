# PES2TS RP-RL Contract v1（V7.0 物理闭环强化学习）

> **状态**：Active-Normative（仅适用于 ADR-0037 的 V7.0 研究原型；实现与真实能力另行验收）
> **层级**：L1 版本化接口合同 / G4.0–G4.1
> **取代关系**：不取代 MoveProcessContract v1；新增 Endpoint→候选提交的 RP-RL episode 合同
> **上游依赖**：[开发宪法](../PES2TS_开发宪法_v1.md)、[ADR-0037](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)、[MoveProcessContract v1](PES2TS_MoveProcessContract_v1.md)
> **下游消费者**：`RelaxBackend` 实现（`LocalOrcaRelaxBackend` 本地 ORCA 6.1.1 现行；ACP `OrcaConstrainedOpt` 后续）、离线 IRC Teacher、rollout/record、PPO trainer、独立 Benchmark
> **当前版本**：v1.2 @ 2026-12-05（owner 裁决 Day-2：§9 Reward schema v2、ORCA 状态字段与 `MAXITER_SOFT` 准入/二级熔断、步数预算修复、数据锁档、真实标定与重放证据；v1.1 @ 2026-12-03：正式证据改由 `RelaxBackend` 实现产出，新增 §3.5 `RelaxBackend` 协议）

## 1. 适用范围与不变量

本合同定义固定反应核、单端点出发、经真实限制性松弛推进的 episodic MDP。任务终点是**提交 TS 候选或达到预算/异常终止**，不是完整 R→TS→P 导航，也不构成 verified TS。

- `CANDIDATE_SUBMIT` 不等于 `No-Move`，不修改 MoveProcessContract 的端点完成语义。
- Actor 不得读取参考 IRC 进度、参考 TS、全参考弧长、未来帧、split/family 或未来轨迹评分。
- 正式物理转移只能来自某个 `RelaxBackend` 实现产出的真实证据（现为本地 `LocalOrcaRelaxBackend`：ORCA 6.1.1；后续 ACP `OrcaConstrainedOpt` 可作为另一实现接入）；`FakeRelaxBackend` 只能用于测试且证据必须显式标记 `fake`，生产路径拒绝 fake。
- `terminated` 表示 MDP 任务终止；`truncated` 表示外部预算/时间/取消截断。两者不得混写，未知结局不得补成功或零奖励。
- 所有动作、重试、失败、回退、精修和验证成本均入账；缺失成本为 `null + reason`。

## 2. 坐标、反应核与物理转移

### 2.1 固定反应核

对有向反应图的成键、断键和键级变化边集合 \(\Delta\mathcal E\)：

\[
\mathcal I_{\mathrm{act}}=\bigcup_{(i,j)\in\Delta\mathcal E}\{i,j\},
\qquad \mathcal I_{\mathrm{act},t}=\mathcal I_{\mathrm{act},0}.
\]

`active_mask[N]` 使用冻结原子顺序的 0-based position，不使用 map-id 作为数组下标。一个 episode 内禁止改变 mask；1-hop 扩展只能作为独立 campaign。V6 forward-view 的 key mask 可额外包含 CV 原子，Classic mask 可包含全部 driver；V7 必须通过显式映射把 reference 均值/分布/动作限制到本合同的 RP mask，所有因果消融使用同一 mask。

坐标分为 \((\mathbf x,\mathbf y)\)。Actor 只提出 \(\Delta\mathbf x\)，环境原子无可学习动作。刚体对齐只用于评分，不用于原始约束完整性检查。

### 2.2 约化势能面

\[
\mathbf y^*(\mathbf x)=\operatorname{local\,argmin}_{\mathbf y}E(\mathbf x,\mathbf y),
\qquad \bar E(\mathbf x)=E(\mathbf x,\mathbf y^*(\mathbf x)).
\]

充分局部收敛且松弛分支光滑时，使用包络关系与 Schur 补解释有效梯度/曲率；`MAXITER_SOFT`、分支切换或环境 Hessian 奇异时不得宣称这些条件已满足。

### 2.3 三种位移与坐标系

| 字段 | 定义 | 用途 |
|---|---|---|
| `delta_cmd` | `xyz_proposed - xyz_before` | Actor/Shield 实际命令 |
| `delta_raw` | `xyz_relaxed_raw - xyz_before` | 原始 ACP 坐标中的物理响应 |
| `delta_eff` | `Align(xyz_relaxed_raw, xyz_before) - xyz_before` | 消除刚体运动后的教师评分 |

约束完整性只在 ACP 原始坐标规范中验证：

\[
\left\|\mathbf R^{\mathrm{raw}}_{t+1,\mathrm{act}}-\tilde{\mathbf R}_{t+1,\mathrm{act}}\right\|_\infty
<\epsilon_{\mathrm{constraint}}.
\]

坐标旋转 \(Q\) 时，所有位移、梯度和教师向量同时执行 \(v\mapsto Qv\)；能量和标量不变。不得比较 Kabsch 后的冻结原子位置来判定原始约束。

## 3. 核心数据类型

以下为逻辑类型；Python 实现应是 frozen dataclass 或等价严格 schema，禁止自由字典跨层传递。

### 3.1 `RPPhysicalStateV1`

| 字段 | 类型/形状 | 单位与说明 |
|---|---|---|
| `reaction_id`, `episode_id`, `step_id` | string, string, int32 | 身份 |
| `atomic_numbers` | `[N] int16` | 冻结原子顺序 |
| `xyz` | `[N,3] float64` | Å；热张量可降 f32，归档保留足够精度 |
| `charge`, `multiplicity` | int, int | 任务电子态 |
| `reaction_graph_ref`, `active_mask` | hash-ref, `[N] bool` | 有向图与固定核 |
| `energy_absolute` | nullable float64 | Hartree；必须绑方法 |
| `energy_relative` | nullable float32 | 相对本 episode 起点，同方法 |
| `gradient` | nullable `[N,3] float32` | Hartree/Bohr，未投影全梯度 |
| `partial_charge` | nullable `[N] float32` | e；缺失时 mask=false，不补零冒充观测 |
| `wiberg_ref` | nullable sparse-edge ref | 无量纲；保留原子对和来源 |
| `process_pred` | struct/null | q、endpoint、ordering 及模型版本 |
| `previous_delta_eff` | nullable `[N,3] float32` | 上一步有效位移 |
| `budget_remaining` | struct | steps、gradient calls、CPU seconds、wall seconds |
| `physics_quality` | struct | CONVERGED/MAXITER_SOFT 等部署可得质量旗标；近似松弛必须显式可见 |
| `physics_version`, `policy_version` | string | 后端与权重身份 |

### 3.2 `RPActionV1`

| 字段 | 类型/形状 | 说明 |
|---|---|---|
| `action_sampled` | `[N,3] float32` | 从旧高斯策略采样的原始动作，非核原子必须为 0 |
| `action_mean_old` | `[N,3] float32` | 采样时旧策略均值 |
| `action_std_old` | `[N,3] float32` | 每个 active Cartesian 分量独立标准差，首轮固定 0.01 Å |
| `old_log_prob` | float32 | 对 `action_sampled`、active mask 和旧分布计算 |
| `action_executed` | nullable `[N,3] float32` | 合法时等于 sampled；非法时 null 且不提交 QC；SCF 减半重试另存 attempt 动作 |
| `shield_intervened`, `shield_code` | bool, string | 合法性检查、拒绝及原因；不允许 clamp 越界动作 |
| `active_mask`, `action_space_sha256` | `[N] bool`, hash | 概率维数和动作空间身份 |

PPO 概率只评估 `action_sampled`。越界/非有限动作必须 typed rejection，不得 clamp 后仍按原高斯计算；合法时 `action_executed=action_sampled`。SCF 减半重试属于环境的后续 attempt，另存动作与成本，不回写本步旧概率。

### 3.3 `pes2ts_rp_relax_request_v1`

| 字段 | 内容 |
|---|---|
| `schema_version` | 常量 `pes2ts_rp_relax_request_v1` |
| `request_id`, `episode_id`, `step_id`, `attempt_id` | 幂等身份 |
| `source` | 元素、 proposed XYZ、charge、multiplicity、atom-order SHA |
| `active_atoms` | 0-based Cartesian 全原子冻结列表 |
| `method` | ORCA/xTB 版本引用、GFN2-xTB、LooseOpt、MaxIter=25、无线程嵌套、无溶剂 |
| `limits` | 每实例 1 CPU/1 thread、wall timeout、输出保留策略 |
| `parent` | 前一接受帧、动作、policy/config/request SHA |

请求只描述科学意图；具体执行（二进制路径、输入生成、进程组、超时、WORK/RESULT 位置）由 `RelaxBackend` 实现决定。禁止 PES2TS 业务代码传入 shell 命令或任意可执行模板；唯一允许启动 ORCA 的模块是 `pes2ts_core/integration/local_orca/runner.py`（argv-only，登记 `truth_guard` 白名单）。

### 3.4 `pes2ts_rp_relax_evidence_v1`

必须包含：请求 SHA、实际引擎/方法/参数、状态、最终原始 XYZ、最终能量、梯度可用性、部分电荷/WBO 可用性、优化收敛判据、SCF 判据、gradient evaluations、energy evaluations、CPU/wall seconds、重试关系、产品 SHA 和错误 `{stage,code,detail,source}`。

`ORCA TERMINATED NORMALLY` 不能单独映射为 `CONVERGED`。最终构型、能量和梯度必须属于同一迭代帧。

### 3.5 `RelaxBackend` 协议

```python
class RelaxBackend(Protocol):
    kind: ClassVar[str]            # "local_orca" | "acp" | "fake"
    def submit(self, request: dict) -> AttemptHandle: ...
    def recover(self, handle: AttemptHandle) -> AttemptHandle: ...
    def validate(self, handle: AttemptHandle, request: dict) -> dict: ...  # -> evidence_v1
```

- `submit`：按 `pes2ts_rp_relax_request_v1` 幂等提交一次松弛 attempt，返回可恢复句柄；`recover`：崩溃/超时后凭句柄取回结果或确认失败，不得重复计算；`validate`：把原始输出整理为 `pes2ts_rp_relax_evidence_v1`，零退出不等于 `CONVERGED`，错帧/缺梯度一律 `PARSER_FAIL`。
- **实现**：`LocalOrcaRelaxBackend`（`pes2ts_core/integration/local_orca/{request_builder,runner,parser,validator}.py`，**真实**，调用本机 `/opt/orca_6_1_1/orca`，ORCA 6.1.1）；`FakeRelaxBackend`（`pes2ts_core/generation/planning/rp_fake_backend.py`，**仅测试**，证据标 `fake`）。ACP `OrcaConstrainedOpt` 为后续实现，接入时不得改动本协议与 §3.3/§3.4 签名。
- 协议与两条 schema 由 Wave 0 冻结；业务层（环境/rollout）只依赖 `RelaxBackend`，不依赖具体实现。

## 4. 信息分区

| 信息 | Actor 在线 | Critic 训练期 | Teacher 离线 | 独立验证 |
|---|---:|---:|---:|---:|
| 当前 XYZ、反应图、active mask | 允许 | 允许 | 允许 | 允许 |
| 当前真实 E/g、q、WBO 及有效 mask | 允许（后端支持后） | 允许 | 允许 | 允许 |
| PROCESS 输出、上一步运动、剩余预算 | 允许 | 允许 | 允许 | 允许 |
| 因果锚点 `causal_progress` | **禁止** | 允许（仅当前/历史） | 生成 | 允许 |
| 当前相对参考路径偏离 `d_t*` | **禁止** | 允许 | 生成 | 允许 |
| 真实 IRC 全弧长、参考 TS、未来帧 | **禁止** | **禁止** | 允许 | 允许 |
| 全局 DP/DTW 锚点、终局评分 | **禁止** | **禁止** | 轨迹完成后 | 允许 |
| OptTS/Freq/IRC 最终结果 | **禁止** | **禁止** | 不入首轮 reward | 允许 |

Critic 的特权信息不得经共享张量、缓存键或归一化统计泄漏到 Actor。Actor/Critic 输入视图分别构建并做哨兵测试。

## 5. 状态机与终止

### 5.1 步级状态

| 状态 | 含义 | 默认控制动作 |
|---|---|---|
| `CONVERGED` | 优化、约束、结构和物理数据均有效 | 接受并推进 |
| `MAXITER_SOFT` | 达 MaxIter 但末态可用 | 接受为近似松弛，软惩罚并记账 |
| `ACTION_ILLEGAL` | 采样动作越界、非有限或离开 A(H) | 不提交 QC，保留父帧并记失败 |
| `CONSTRAINT_FAIL` | 原始核坐标误差超阈值 | 硬终止，保留父帧 |
| `SCF_FAIL` | 电子结构失败 | 同一动作减半后最多重试一次 |
| `GEOMETRY_FAIL` | 碰撞、非法结构或身份破坏 | 硬终止 |
| `TIMEOUT` | 超过单步 wall 预算 | 终止或预算删失，按预注册原因 |
| `PARSER_FAIL` | 缺帧、单位/坐标/梯度不一致 | 工程异常终止，不当化学负例 |

### 5.2 episode 终因

- `CANDIDATE_SUBMIT`：确定性候选规则满足，提交独立精修；不是 verified TS。
- `BUDGET_STOP`：达到 48 步或冻结的梯度/CPU/wall 预算。
- `STAGNATION_STOP`：连续多步有效反应坐标变化低于冻结阈值。
- `PHYSICAL_ABORT`：硬物理失败。
- `FALLBACK_STOP`：进入已验收 Classic/历史候选回退。
- `EXTERNAL_TRUNCATION`：取消、宿主熔断或外部 wall 限制，记 `truncated=true`。

PROCESS 的 q 不得单独触发候选提交；阈值与化学一致性规则须在 V6 开发闭环中校准后填入 campaign config。

## 6. 记录 Schema

### 6.1 `RPTransitionRecordV1`

每条记录包含以下字段组，缺值必须带 mask/reason：

- **身份**：`schema_version/reaction_id/episode_id/step_id/policy_version/physics_version/parent_record_sha256`。
- **结构**：`atomic_numbers/active_mask/xyz_before/action_sampled/action_executed/xyz_proposed/xyz_relaxed_raw/xyz_relaxed_aligned/delta_xyz_effective`。
- **策略**：`action_mean_old/action_std_old/old_log_prob/action_mask/shield_intervened/shield_code`。
- **物理**：`energy_absolute/energy_relative/gradient_raw/gradient_aligned/partial_charge/wiberg/process_pred`。
- **执行**：`orca_status/request_ref/evidence_ref/n_energy_eval/n_gradient_eval/n_orca_iterations/retry_count/cpu_seconds/wall_seconds`。
- **终止**：`terminated/truncated/termination_reason/censored_reason`。
- **奖励引用**：`teacher_record_ref/reward_spec_sha256/reward_total`；奖励分项只存在 Teacher/Reward 旁路，不自动拼入 Actor 张量。

核心数组形状和单位与 §2–§3 一致。`energy_absolute=float64`，坐标/梯度归档建议 float32 以上；任何单位转换只能发生一次并写 provenance。

### 6.2 `RPTeacherRecordV1`

```text
reference_irc_id, reference_arc_length,
causal_progress, causal_progress_signed, global_aligned_progress,
target_displacement[N,3], target_active_action[N,3],
direction_score, flow_error, spectator_error,
reward_direction, reward_progress, reward_cost, reward_failure,
reward_total, terminal_reward,
teacher_version, alignment_version, reference_access_log_ref
```

`global_aligned_progress` 只能在完整轨迹结束后生成。`causal_progress_signed` 允许小幅回退，用于识别单调锚点掩盖的实际倒退。

### 6.3 `RPEpisodeRecordV1`

```text
reaction_id, cohort_id, role, episode_id, seed,
policy_version, physics_version, reward_spec_sha256,
termination_reason, total_steps, total_energy_calls, total_gradient_calls,
total_cpu_seconds, total_wall_seconds,
curve_direction_score, curve_flow_error, curve_coverage, backtracking_distance,
candidate_frames[highest_energy, best_process, low_gradient_near_peak],
selected_candidate_rule, optts_result, frequency_result, irc_result,
verified_target_ts, cost_complete, artifact_sha256
```

未运行精修时结果为 `unattempted`，不得写 failed；外部截断写 `censored_budget` 或相应删失态。

### 6.4 `RPValidationCostV1`

按 reaction 汇总全部 episode、重试、回退、候选、preparation、OptTS、Freq、IRC 和端点优化成本。至少报告 `N_energy/N_gradient/N_Hessian/N_OptTS_trials/CPU core-hours/allocated core-hours/wall seconds`。缓存命中本次成本为零，但保留原始生产者与分摊关系。

## 7. 存储与版本规则

- 逻辑记录落版本化目录：`outputs/v7/runs/<run_id>/trajectories/`；每 run 有 manifest、config、code commit、父 cohort、模型、物理后端和 reward SHA。
- 原始 ACP WORK/RESULT 不搬进模型包；记录保存不可变引用与产品 SHA。
- PPO 当前 on-policy batch 有 `collection_policy_version`，更新后标记 `consumed`，不得进入下一轮 on-policy 采样。
- 历史轨迹可长期归档供后续 Offline RL，但不得混入当前 PPO 更新。
- schema 变更只新增版本；不得原地改写已归档记录。

## 8. 合同级验收

1. 非核原子动作、action mean/std 和执行位移严格为零；越界输入 typed rejection。
2. 对采样动作手算高斯 log-prob，与实现误差 ≤`1e-6`；Shield 后仍保存原概率。
3. 旋转/平移/原子置换、单位、Kabsch 和约束完整性测试通过。
4. Actor 视图注入任何参考未来量即失败；Critic 注入未来轨迹亦失败。
5. 每个终态、重试、截断、缺失成本和 invalid parser 都有可复算 fixture。
6. `confirm` 请求在数据读取前拒绝；所有真值教师访问经 `pes2ts_data/truth_bridge.py` 审计。

## 9. Day-2 修订（v1.2，owner 裁决 2026-12-05）

> 仅追加，不改写 §1–§8 的冻结语义；实现落点：`pes2ts_core/evaluation/curve_metrics.py`（`step_reward` / `terminal_reward`）、`pes2ts_core/generation/planning/rp_environment.py`（`rp_environment_v2`）、`pes2ts_v5/configs/rl.py`（`RPRewardConfig` v2）。

### 9.1 Reward schema v2（防投机）

`r_t = w_p·(p_{t+1} − p_t) − w_perp·(‖dq_perp‖² / l_ref²) − w_d·min(d_path² / d_ref², 4.0) − r_phys − c_step`，终局另加 `terminal_reward`：

- `p_{t+1} − p_t`：**有符号**局部窗口锚点增量（后退为负；禁用历史最大值，禁用无窗口全局最近邻）。
- `dq_perp`：活性核步位移中正交于该步教师向量 `v*` 的分量（`v*` 自带回到路径的横向分量）。
- `d_path`：新锚点处与参考路径的对齐 RMSD；`r_phys`：`MAXITER_SOFT` 步为 `maxiter_soft_penalty`，否则 0。
- 独立 cosine 方向奖励**移除**（`w_direction = 0`，构造时拒绝非零值）；`direction_score` / `reward_direction` 仅为监控量。
- 终局：`PHYSICAL_ABORT`（含软熔断溢出）加 `−physical_abort_penalty`；`success_bonus` 仅在存在明确验证 TS 判据时启用，V7.0 无（=0）。截断/删失不加终局项。
- 冻结权重：`w_p = 10.0`、`w_perp = 0.10`、`w_d = 0.05`、`c_step = 0.02`、`maxiter_soft_penalty = 0.10`、`physical_abort_penalty = 10.0`（owner 允许的 −5/−8/−10 中取最大，依据 §9.5 真实标定）。
- 冻结尺度（`config/registry/rp_reward_scales_v1.json`，来源：train split 上 320 条 Frozen-BC 真实转移、7,174 个 `CONVERGED` 步；`normalize_reward_online = false`）：`l_max = 0.08 Å`（owner）、`l_ref = 0.1535408972020069 Å`（P50 活性核有效步长）、`d_ref = 0.47718275492367995 Å`（P50 路径距离）、`c_ref = 6.0`（P50 每步梯度调用）。内核测试断言配置默认值与该文件逐项相等。

### 9.2 ORCA 状态字段与 `MAXITER_SOFT` 准入

- 证据新增显式字段：`process_exit_ok`（退出码 0 **且** 正常结束横幅）、`electronic_converged`、`geometry_converged`、`maxiter_reached`、`constraint_satisfied`（原始帧冻结原子漂移 < ε）、`frozen_drift_a`。收敛判定不得仅凭 `ORCA TERMINATED NORMALLY`。
- `MaxIter` 退出帧仅当同时满足：能量/坐标/梯度有限、SCF 收敛、冻结原子最大漂移 `≤ 0.020 Å`、自由原子残余 RMS 梯度 `≤ 0.002 Eh/bohr` 且最大分量 `≤ 0.008 Eh/bohr`、无严重原子碰撞（最小原子间距 `< 0.5 Å` 为碰撞）时，记为 `MAXITER_SOFT` 并以 `−0.10` 继续推进；漂移超限 → `CONSTRAINT_FAIL`，其余不满足 → `GEOMETRY_FAIL`，均 `PHYSICAL_ABORT`。`CONVERGED` 帧仍按严格 ε 判约束。
- 轻量二级熔断：单条轨迹内连续 `≥ 2` 个或累计 `≥ 5` 个 `MAXITER_SOFT` 步立即 `PHYSICAL_ABORT`（计入终局惩罚）。
- 过渡记录新增可选 `physics_detail`（硬失败的 typed 细节）；episode 记录 `candidate_frames.maxiter_soft_steps`。

### 9.3 修复：episode 步数预算

`collect_episode` 原把**剩余**预算步数当作上限，48 步预算实际在 24 步即 `BUDGET_STOP`；Day-2 修正为 `steps_used >= rollout.max_steps`（CPU/墙钟/梯度调用耗尽仍为删失 `censored_budget`）。

### 9.4 数据锁档

训练集锁定为 `config/registry/rp_teacher_train_subset_v1.json`（2,671 个具备完整教师的反应，全部属 `interaction_train`，与 `confirm` 零交集；内部分割 seed 17：PPO 训练 2,543 / 配对评估 128）。文件 sha256 进入 `RPRunConfig.teacher_subset_sha256`（配置哈希）与 run manifest；运行中遇到缺教师的反应抛 `TEACHER_MISSING`，严禁静默 0 奖励。

### 9.5 真实标定与重放证据（只读）

- 六条虚拟轨迹（`outputs/v7/day2/virtual_trajectories_v2.json`）：Oracle +5.44 > 半步 +2.24 > 碎步 −0.95 ≈ 往返 −0.96；错误分支 −16.98；路径上 3 Å 跳跃 +0.07 < 六个诚实步 +0.88；路径外跳跃 −38.2；提前 `PHYSICAL_ABORT` −8.87 < 同状态正常推进 +5.44 与原地不动 +0.37。
- 真实 BC 标定（`outputs/v7/day2/reward_calibration_bc320.json`）：`dq_perp` 项占奖励绝对量 67%（BC 参考策略步方向与 `v*` 近正交，方向分 0.017），单步奖励 P50 = −0.09，episode 回报中位 −4.27；BC 回报劣于 −5/−8/−10 的 episode 占 51%/36%/29%——**`physical_abort_penalty` 即使取 −10 也不能在左尾主导提前终止**，已按授权取最大值并在报告中标注为 owner 复议项（建议降 `w_perp` 或对 perp 项设上限）。
- 旧失败步真实重放（68 步，ORCA 6.1.1 GFN2-xTB，`outputs/v7/day2/replay/maxiter_soft_replay.json`）：旧 `CONSTRAINT_FAIL` 36 步 → 14 `MAXITER_SOFT`（救助 39%）、6 `GEOMETRY_FAIL`、16 仍硬失败；旧 `MAXITER_SOFT` 24 步 → 20 保持、4 因残余梯度超限转 `GEOMETRY_FAIL`；`CONVERGED` 对照 8/8 不变；无 NaN，接受帧最小原子间距 0.60 Å。仍硬失败的 16 步均为 **几何已收敛但冻结原子漂移 1.25e-4–1.7e-3 Å（刚超 ε = 1e-4）**，不在 `MAXITER` 路径上，按本节规则保持硬失败——列为 owner 复议项（是否对 `CONVERGED` 帧统一采用 0.020 Å 漂移容差）。
