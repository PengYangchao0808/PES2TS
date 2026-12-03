# PES2TS V7.0 代码体系：开发位置、规模、复用与依赖整合

> **状态**：Active-Proposed v1.0（代码结构与复用裁决；执行前须完成 Wave 0 集成与 owner 容量签认）
> **层级**：L2 工程架构 / ADR-0037 与 RP-RL Contract v1 的实现前置
> **取代关系**：细化和补充 [V7.0 代码开发与并行实施计划](PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md) 的落点、规模与依赖；不改科学设计与版本边界
> **上游依赖**：[ADR-0037](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)、[ADR-0036](../design/decisions/ADR-0036-功能分区与单一训练引擎.md)、[RP-RL 冻结研究方案](PES2TS_V7.0_RP-RL_冻结研究方案_v1.0_20261203.md)、[逐层测试方案](PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md)
> **下游消费者**：四个开发 Agent、代码审查、owner 容量裁决、Wave 0–4 执行
> **当前版本**：v1.1 @ 2026-12-03（owner 裁决：`MAX_ACTIVE_LOC` 28,000 已批准并按 Wave 记账；ORCA 执行改为 `pes2ts_core/integration/local_orca/` 的 `LocalOrcaRelaxBackend`；实测基线：`arch_guard` 129 文件 / 25,202 LOC）

## 0. 一页结论

1. **开发位置不变**：继续三板块。化学/物理合同、环境状态机、Shield、`local_orca` 本地执行器与教师数学在 `pes2ts_core`（禁 torch）；真值读取与教师包在 `pes2ts_data`；Actor/Critic/rollout/PPO/评测在 `pes2ts_v5`。不新增 `pes2ts/{models,physics,teacher,rl,benchmark}` 顶层目录。
2. **可复用资产比预想多**：`pes2ts_core/generation/planning/` 已有一套 numpy-only 的 direct-MDP、环境壳、候选合法性与行为策略（约 3,200 行），但**未被接线、无测试**；V7 以“认领 + 接线 + 补测试”的方式复用，而不是重写。
3. **新增规模**：规划新增约 **4,360 行**（core ≈1,900、data ≈390、v5 ≈2,070 含 runner/trainer 小改），其中受 `data+v5+infra` 预算约束的约 **2,460 行**；v1.0 基线仅余 298 行，故走 owner 容量裁决。
4. **容量裁决（已批准）**：owner 于 2026-12-03 一次性把 `MAX_ACTIVE_LOC` 从 25,500 提到 **28,000（+2,500）**，按 Wave 记账 **W0 170 / W1 220 / W2 900 / W3 1,170**（合计 2,460，缓冲 ≈338）；禁止把 v5 代码塞进 `pes2ts_core` 规避 G6；若累计超 28,000，停止并报告，不做第二次自动加码。
5. **复用率**：若不复用 dormant planning/ACP/教师工具，按从零重写估计需 5,500+ 行；复用后约 4,360 行，**节省约 20%**。其中教师数学与 ACP 传输模式复用最显著；模型/PPO 仍须新写策略与优势代码。

## 1. 现状测量（2026-12-03 实测）

| 区域 | 受 G6 预算 | 文件数 | LOC | 说明 |
|---|---:|---:|---:|---|
| `pes2ts_data` | 是 | — | — | 数据与真值层 |
| `pes2ts_v5` | 是 | — | — | 唯一训练/评测引擎 |
| `infra` | 是 | — | — | 只做门禁与运维 |
| **合计（活跃预算）** | 是 | **129** | **25,202** | 上限 25,500，余 **298** |
| `pes2ts_core` | 否 | 约 180 | 约 7.2 万 | 禁 torch；`pesn/` 已移出；不计入 G6，但不得借其规避预算 |
| 单文件上限 | 是 | — | 350 | 8 个 grandfathered 旧文件例外，新文件一律 ≤350 |

活跃区最大文件（均为既有 grandfathered 或接近上限）：`pes2ts_v5/training/trainer.py` 1,311、`pes2ts_data/splits/policy.py` 522、`pes2ts_v5/data/trajectories.py` 501、`pes2ts_v5/models/registry.py` 498、`pes2ts_v5/runner.py` 396、`pes2ts_v5/training/callbacks.py` 360。**新代码不得再加进这些文件；只允许小改接线。**

## 2. 复用资产清单

复用分四类：**A 直接 import**、**B 适配/包装**、**C 仅作模式参考**、**D 禁止复用**。表中 `dormant` 表示当前无活跃调用、无测试，认领时必须先补 fixture。

### 2.1 A 类：直接 import（不改原文件）

| 既有模块 | LOC | 关键符号 | V7 用途 |
|---|---:|---|---|
| `pes2ts_core/utils/hashing.py` | 小 | `stable_json_dumps`, `sha256_bytes` | 所有记录/请求/证据的规范摘要 |
| `pes2ts_core/contracts/core.py` | 559 | `make_document`, `dumps_document`, `ContractError` | 需要封存文档时复用；RP 记录也可用纯 dataclass + 本模块摘要 |
| `pes2ts_core/flywheel.py` | 199 | `cost_ledger`, `aggregate_costs` | `RPValidationCostV1` 聚合，禁止另造成本口径 |
| `pes2ts_core/g1/reaction_edit_graph.py` | 294 | 键编辑图构造/查询 | `select_active_core` 的上游图来源 |
| `pes2ts_core/g1/truth_alignment.py` | 602 | IRC 布局/对齐分析 | 离线教师对齐的几何工具（方向/映射另验） |
| `pes2ts_core/integration/acp/cli_backend.py` | 小 | `ACPCLIBackend`（claim/receipt/log/timeout） | `local_orca/runner.py` 的执行纪律模式参考 |
| `pes2ts_core/integration/validation.py` | 242 | `build_validation_result` | L10 严格验证，禁止复制（24H 窗口不跑，候选+证据先持久化） |
| `pes2ts_core/integration/acp/stage_cli.py` | 429 | OptTS/Freq/IRC 链 | L10 独立精修链 |
| `pes2ts_core/integration/acp/stage_results.py` | 472 | 证据校验 | L10 证据校验 |
| `pes2ts_core/utils/truth_guard.py` | 402 | subprocess/truth 审查白名单 | `local_orca/runner.py` 必须登记 `SUBPROCESS_IMPORT_ALLOWLIST`（唯一允许启动 ORCA 的模块） |
| `pes2ts_data/truth_bridge.py` | 70 | `load_irc_frames`, `load_ts_geometry` | 唯一 R1 读取入口 |
| `pes2ts_data/splits/policy.py` | 522 | `assert_sealed`, `assert_no_family_leak` | 5K cohort 与 sealed/confirm 门 |
| `pes2ts_data/readers/idx_v2.py` | 234 | `IdxV2Reader` | 训练帧读取 |
| `pes2ts_v5/models/dual_decoder/coarse_encoder.py` | 225 | `CoarseEncoder.load`, `state_dict_sha256` | 冻结 reference 基座 |
| `pes2ts_v5/models/dual_decoder/latent_bridge.py` | 106 | `LatentBridge.build_context` | 冻结 reference |
| `pes2ts_v5/models/dual_decoder/contracts.py` | 81 | `DecoderContextV1`, `DualDecoderError` | reference 输出合同 |
| `pes2ts_v5/models/dual_decoder/residual_mlp.py` | 171 | `ResidualMLPMoveDecoder`（M1） | reference MOVE 均值 |
| `pes2ts_v5/models/dual_decoder/graph_gnn.py` | 330 | `ProcessLatentGraphGNN`（P3） | frozen PROCESS 诊断 |
| `pes2ts_v5/data/graph_batch.py` | 199 | `GraphBatch` 构造 | rollout 批输入 |
| `pes2ts_v5/data/decoder_cache.py` | 240 | `CacheIdentity`, `FrameRecord`, `PacketCache` | reference 前向缓存 |
| `pes2ts_v5/training/callbacks.py` | 360 | `CheckpointBest`, `CostLedger`, `ProvenanceLedger` | PPO run 的 checkpoint/成本/溯源 |
| `pes2ts_v5/evaluation/frame_terms.py` | 235 | `EvalFrame`, `frame_terms`, `fixed_coverage_at_k`, `soft_cosine` | 冻结逐帧指标口径，禁止重写 |
| `pes2ts_v5/evaluation/dual_decoder.py` | 283 | `evaluate_dual_decoder`, 配对 bootstrap | 指标聚合/统计模式 |
| `pes2ts_v5/training/trainer.py` | 1,311 | `V5Trainer._backward`, `_optimizer_step` | **唯一反向/优化落点**；PPO 只新增策略分支 |

### 2.2 B 类：适配/包装（核心复用点）

| 既有模块 | LOC | 关键符号 | V7 适配方式 |
|---|---:|---|---|
| `pes2ts_core/contracts/control.py` | 816 | `ResidualControlSpec`, `ControlContext`, `ControlInput` | 借鉴“冻结上界 + 合法动作 typed rejection”的构造；`RPActionSpace` 以 Cartesian 位移上界重建，不直接照搬 driver 语义 |
| `pes2ts_core/contracts/direct.py` | 427 | `DirectState/Action/Transition/RewardSpec` | 作为 RP 四类记录的字段蓝本；避免与 `RP-RL Contract v1` 冲突，RP 记录独立版本 |
| `pes2ts_core/generation/planning/direct_mdp.py` | 460 | `advance_direct_state`, `DirectObservation`, `bonded_mask`, `classify_pre_execution`, `has_catastrophic_overlap`, `goal_potential` | **dormant**：认领其几何检查/终止优先级/删失语义；约束松弛的 terminal 语义重写 |
| `pes2ts_core/generation/planning/direct_environment.py` | 286 | `DirectEnvironment`, `ObservationSource`, `FakeObservationSource` | **dormant**：包装为 `RPEnvironment`，把 ObservationSource 换成 `RelaxBackend`（`LocalOrcaRelaxBackend` 真实 / `FakeRelaxBackend` 测试） |
| `pes2ts_core/generation/planning/policy_adapter.py` | 727 | `CandidatePolicyConfig`, `RuleZeroPolicy`, `EpsilonExplorePolicy`, `QGreedyPolicy` | **dormant**：复用候选去重/合法性/行为策略作为基线；PPO 策略另写 |
| `pes2ts_core/generation/planning/chemical_control.py` | 308 | `ChemicalControl` | 复用 driver/active 原子语义，与 RP mask 做显式对照 |
| `pes2ts_core/integration/acp/xtb_constraints_request.py` | 224 | 请求构造/校验模式 | 模式参考；V7 需 Cartesian 全原子冻结的**新 schema**，不复用其 distance-driver 必填 |
| `pes2ts_core/integration/acp/xtb_constraints_transport.py` | 331 | 幂等 attempt/receipt/结果校验 | **仅模式参考**；实际执行由 `local_orca/runner.py` + `validator.py` 承担，ACP `OrcaConstrainedOpt` 延后 |
| `pes2ts_core/integration/acp/orca_gradient_request.py` / `transport.py` | 168 / 476 | ORCA 单点请求/传输 | **仅模式参考**；ORCA 版本、输入模板与命令纪律供 `local_orca/request_builder.py` 借鉴 |
| `pes2ts_core/integration/acp/direct_observation.py` | 149 | `DirectGradientObservation`（ACP 观测源） | 约束松弛观测源的形状蓝本（后端换为 `RelaxBackend`） |
| `pes2ts_v5/data/forward_view_build.py` | 190 | key mask / CV 原子 | 与 RP mask 对照，不做主合同 |
| `pes2ts_v5/data/qc_features.py` | 241 | E/Fp/Fk/Fe 派生 | 在线 QC 观测接入；`eg11/x0` 禁在线 |
| `pes2ts_v5/data/curve_strata.py` | 176 | `StrataBatch`, `draw_curve_batch`, `curve_batch_positions`, `v53mp_pool_split`, `BatchScheduleHasher` | 5K inner split 与批构造 |
| `pes2ts_v5/data/dual_decoder_batches.py` | 225 | `draw_train_batch`, `schedule` | 复用为 reference 推理批构造，不用于 PPO 更新 |
| `pes2ts_v5/losses/dual_decoder.py` | 202 | MOVE/PROCESS 损失 | 仅作 BC/参考模型诊断；PPO 另写 `losses/rp_rl.py` |
| `pes2ts_v5/configs/schema.py` / `model_config.py` | 313 / 200 | `ExperimentConfig`, `ModelConfig` | 扩展 `kind=rp_rl`、`training.mode`、`RPPOConfig` |
| `pes2ts_v5/models/registry.py` | 498 | `build_model_from_config`, `is_dual_decoder_config` | 注册 RP 模型，不复制构造器 |
| `pes2ts_v5/runner.py` | 396 | `run_train/run_eval/run_smoke` | 仅加分发，不新增 CLI |
| `pes2ts_v5/training/dual_decoder_runner.py` | 205 | 装配参考 | 新 `rl_runner.py` 仿其装配职责，不复制训练循环 |

### 2.3 C 类：仅模式参考

- `pes2ts_core/generation/planning/control_step.py`（1,431，dormant）：宏步状态与恢复思想的参考；不直接接线，避免把 1,400 行未验证逻辑变成 V7 依赖。
- `pes2ts_core/generation/planning/policy_adapter.py` 中的 Q_proxy 选择策略：仅用于“行为基线/对比”，不得当作 PPO 价值函数。
- `pes2ts_core/generation/campaign*.py`、`native_campaign.py`：成本/回放报告样式参考。
- `archive/`、`pes2ts_core/pesn/`、`tests/legacy/`：只读历史，禁止 import。

### 2.4 D 类：禁止复用

| 对象 | 原因 |
|---|---|
| `archive/**`、`pes2ts_core/pesn/**`、`tests/legacy/**` | 冻结分支；活跃代码 import 会被 arch_guard G3/G4 拦截 |
| `DualDecoderTrainer.train()` 主体 | V6.1 监督训练循环；PPO 不是监督 epoch，不能套用 |
| `pes2ts_v5/data/trajectories.py`（V5.5 synthetic 路径） | 合成轨迹/序列批，与 idx_v2 真实帧、RP episode 无关 |
| `XtbConstrainedOpt` 请求 schema | 只支持 distance driver + 部分冻结；V7 需要 Cartesian 全原子冻结，必须新 schema |
| `direct_mdp` 的 reward/terminals | 面向 unconstrained in-place MDP 的代理奖励；V7 语义不同，只复用结构不复用系数 |
| `pes2ts_core/generation/planning/control_step.py` 全量接线 | 1,431 行未验证状态机；首轮只读参考 |
| 任何历史 `v7_*.py` / 第二 CLI / 第二 trainer | 违反 ADR-0036 硬门 |

## 3. 新增代码结构化清单（文件级）

规模为**规划上限估计**（含 docstring、类型与校验）；实现后以实测替换。新文件一律 ≤350 行。

### 3.1 `pes2ts_core`（约 1,900 行；不计 G6，但逐 PR 登记）

| 文件 | 行 | 公开符号 | 依赖（旧） | 测试 |
|---|---:|---|---|---|
| `contracts/rp_actions.py` | 170 | `RPPhysicalStateV1`, `RPActionV1`, `RPActionSpace`, `RPActionError` | contracts/core 摘要风格、ResidualControlSpec 模式 | `tests/kernel/test_rp_actions.py` |
| `contracts/rp_records.py` | 200 | `RPTransitionRecordV1`, `RPTeacherRecordV1`, `RPEpisodeRecordV1`, `RPValidationCostV1` | hashing、flywheel 成本字段 | `test_rp_records.py` |
| `contracts/rp_relax.py` | 60 | `build_relax_request`、`RelaxBackend` Protocol（submit/recover/validate） | hashing；`cli_backend` 身份/摘要模式 | `test_rp_relax_contract.py` |
| `g1/active_core.py` | 70 | `select_active_core` | `g1/reaction_edit_graph.py` | `test_rp_active_core.py` |
| `contracts/rp_frozen.py` | 40 | Wave 0 六个冻结签名登记 | — | `test_rp_frozen_signatures.py` |
| `generation/planning/rp_shield.py` | 120 | `RPChemicalShield`, `ShieldDecision` | `direct_mdp.bonded_mask` 模式、`policy_adapter` 合法性模式 | `test_rp_shield.py` |
| `generation/planning/rp_environment.py` | 210 | `RPEnvironment`, `relax_step`、状态机、预算 | 包装 `direct_environment` 形状；只依赖 `RelaxBackend` | `test_rp_environment.py` |
| `generation/planning/rp_fake_backend.py` | 90 | `FakeRelaxBackend`（仅测试，证据标 `fake`） | 合成能量/梯度；故障注入 | `test_rp_fake_backend.py` |
| `generation/planning/rp_candidates.py` | 80 | `RPCandidateBuffer`, `select_candidate` | `policy_adapter` 候选去重模式 | `test_rp_candidates.py` |
| `integration/local_orca/request_builder.py` | ~140 | `build_orca_input`, `build_rp_relax_request` | `acp/orca_gradient_request` 模板模式；不复用 xTB schema | `test_local_orca_request.py` |
| `integration/local_orca/runner.py` | ~200 | `run_orca_attempt`（唯一可启动 `/opt/orca_6_1_1/orca` 的模块；argv-only、进程组、超时、回收） | `cli_backend` claim/receipt/timeout；`truth_guard` 白名单 | `test_local_orca_runner.py`（fake 二进制） |
| `integration/local_orca/parser.py` | ~150 | `parse_energy_engrad`, `parse_convergence`, `parse_charges_wbo` | `stage_results` 同帧纪律 | `test_local_orca_parser.py`（内嵌输出 fixture） |
| `integration/local_orca/validator.py` | ~170 | `LocalOrcaRelaxBackend`, `validate_rp_relax_evidence` | `stage_results` 校验纪律 | `test_local_orca_validator.py`（fake 输出） |
| `evaluation/irc_curve.py` | 150 | `IRCCurve`, `load/normalize/interpolate` | `g1/truth_alignment` | `test_rp_irc_curve.py` |
| `evaluation/causal_alignment.py` | 110 | `CausalAnchor`, `align_prefix` | 无（纯 numpy） | `test_rp_alignment.py` |
| `evaluation/global_alignment.py` | 100 | `monotonic_dp_align` | 无 | 同上 |
| `evaluation/vector_field.py` | 90 | `teacher_field` | 无 | `test_rp_vector_field.py` |
| `evaluation/curve_metrics.py` | 90 | `curve_scores` | 无 | `test_rp_metrics.py` |

> 说明：教师数学放 `pes2ts_core/evaluation/` 是**纯 numpy 只读计算**，不读真值；真值访问仍只在 `pes2ts_data`。这不是借 core 规避预算——core 侧代码量与 data/v5 侧必须分开报告，且 core 新模块同样过 ruff/AST 门。

### 3.2 `pes2ts_data`（约 390 行；计入 G6）

| 文件 | 行 | 公开符号 | 依赖（旧） | 测试 |
|---|---:|---|---|---|
| `ingest/rp_irc_teacher.py` | 150 | `build_teacher_bundle` | `truth_bridge`、core `irc_curve/vector_field`、`splits/policy` | `tests/data/test_rp_teacher_ingest.py` |
| `readers/rp_teacher.py` | 70 | `RPTeacherReader` | 无 | `tests/data/test_rp_records.py` |
| `readers/rp_records.py` | 90 | `RPRunReader` | 无 | 同上 |
| `splits/rp_cohort.py` | 80 | `load_pilot_cohort`, `inner_split` | `splits/policy`、`data/manifests/v53mp_split_50k_ids_v1.json` | `tests/data/test_rp_cohort.py` |

### 3.3 `pes2ts_v5`（约 2,070 行；含 runner/trainer 小改 90；计入 G6）

| 文件 | 行 | 公开符号 | 依赖（旧） | 测试 |
|---|---:|---|---|---|
| `models/rp_rl/actor.py` | 130 | `RPPolicy`, `FrozenReferenceMove` | `CoarseEncoder`, `LatentBridge`, M1, `DecoderContextV1` | `tests/v5/test_rp_actor.py` |
| `models/rp_rl/distribution.py` | 80 | `MaskedGaussian` | 无 | `test_rp_distribution.py` |
| `models/rp_rl/critic.py` | 80 | `RPCritic` | 冻结 encoder 池化 | `test_rp_critic.py` |
| `models/rp_rl/model.py` | 110 | `RPActorCritic`, `describe` | registry 注册 | `test_rp_model.py` |
| `data/rp_views.py` | 100 | `build_actor_view`, `build_critic_view`, `assert_no_future` | `GraphBatch`, `qc_features` | `test_rp_views.py`（泄漏哨兵） |
| `data/rp_rollout.py` | 170 | `collect_episode`, `RolloutWorkerProtocol` | `decoder_cache`, `dual_decoder_batches` 批构造 | `test_rp_rollout.py`（fake） |
| `data/rp_batch.py` | 130 | `RPOnPolicyBatch`, `build_batch`, `mark_consumed` | `_util.append_jsonl` | `test_rp_batch.py` |
| `data/rp_records.py` | 90 | `RPRunStore`（原子追加/SHA/resume 索引） | `_util`, hashing | `test_rp_store.py` |
| `losses/rp_rl.py` | 100 | `ppo_loss`, `flow_loss`, `kl_loss` | `losses/registry` 注册 | `test_rp_loss.py` |
| `training/gae.py` | 60 | `compute_gae` | 无 | `test_rp_gae.py` |
| `training/ppo.py` | 140 | `PPOUpdatePlan`, `run_ppo_update` | `trainer._backward/_optimizer_step` | `test_rp_ppo.py` |
| `training/flow_adaptation.py` | 80 | `flow_adapt_round` | `trainer` 监督 update | `test_rp_flow.py` |
| `training/rl_runner.py` | 130 | `run_rp_train/eval/smoke`（被 runner 调用） | `runner` 分发、callbacks | `test_runner_smoke.py` 扩展 |
| `configs/rl.py` | 150 | `RPPhysicsConfig`, `RPPPOConfig`, `RPRewardConfig`, `RPRolloutConfig` | pydantic schema | `test_config_schema.py` 扩展 |
| `evaluation/rp_benchmark.py` | 160 | `evaluate_arm`, `paired_curve_bootstrap` | `frame_terms` | `test_rp_benchmark.py` |
| `evaluation/rp_cost.py` | 90 | `aggregate_run_cost`, `verified_cost` | `flywheel` | `test_rp_cost.py` |
| `evaluation/rp_resources.py` | 110 | `summarize_parallel`, `speedup` | 无 | `test_rp_resources.py` |
| `evaluation/physical_validation.py` | 70 | `run_physical_validation` | `stage_cli`, `validation` | `test_rp_validation.py`（fake ACP） |
| `runner.py`（小改） | +35 | 分发 `kind=rp_rl` | 既有 | 回归 |
| `trainer.py`（小改） | +55 | PPO 分支、参数组、resume 字段 | 既有 | `test_trainer_contract.py` 扩展 |

> 注意：`trainer.py` 已 1,311 行且为 grandfathered。新增分支必须放在**新文件** `training/ppo.py` / `training/flow_adaptation.py`，trainer 只加分发与参数组，不得把 PPO 逻辑塞进 1,311 行文件。

## 4. 新→旧依赖矩阵（按模块）

| 新模块 | 直接依赖的旧模块 | 不依赖（避免耦合） |
|---|---|---|
| `contracts/rp_actions.py` | `utils/hashing`, `contracts/core`（可选） | 不 import torch、不 import v5 |
| `contracts/rp_records.py` | `utils/hashing`, `flywheel`（仅字段语义） | 不 import truth、不 import ACP |
| `g1/active_core.py` | `g1/reaction_edit_graph` | 不 import `chemical_control`（避免两套 driver 语义混用） |
| `rp_shield.py` | `direct_mdp`（bonded_mask）、`policy_adapter`（模式） | 不 import v5、不 import truth |
| `rp_environment.py` | `direct_environment`（Shell 形状）、`rp_shield`、`rp_candidates`、`contracts/rp_relax.RelaxBackend` | 不 import torch；不直接启动 ORCA（只经 backend） |
| `local_orca/*` | `cli_backend`、`utils/hashing`、`truth_guard` 白名单、`acp/orca_gradient_request` 模板模式 | 不 import `cccp`、不 import `pes2ts_v5`、不被 v5 直接 import |
| `rp_fake_backend.py` | `contracts/rp_relax` | 不被 `pes2ts_v5` 生产路径 import |
| `irc_curve` 等教师数学 | `g1/truth_alignment`（仅几何工具） | 不 import truth_bridge（真值读取在 data 层） |
| `rp_irc_teacher.py` | `truth_bridge`, core 教师数学, `splits/policy` | 不 import v5 |
| `rp_actor.py` | `coarse_encoder`, `latent_bridge`, `residual_mlp`, M1 权重加载 | 不导入 V6.1 监督 trainer |
| `rp_views/rollout/batch` | `graph_batch`, `qc_features`, `decoder_cache` | 不读 truth、不读 teacher 包以外的未来量 |
| `rp_loss/ppo/gae` | `trainer._backward/_optimizer_step`, `_util` | 不新建 optimizer、不新建训练循环 |
| `rp_benchmark/cost` | `frame_terms`, `flywheel` | 不 import trainer 选择逻辑（防止用训练目标选测试结果） |
| `physical_validation` | `stage_cli`, `stage_results`, `validation` | 不复刻 OptTS/Freq/IRC 实现 |

## 5. 依赖分层（文字版）

```text
                    ┌──────────────────────────── pes2ts_v5 (torch) ───────────────────────────┐
                    │ runner → rl_runner → rp_rollout → rp_views → rp_actor/critic               │
                    │                          └→ rp_batch → gae → ppo → trainer(唯一反向) │
                    │ evaluation/rp_benchmark, rp_cost, rp_resources, physical_validation        │
                    └───────────────▲──────────────────────────────▲───────────────────────────┘
                                    │ 读教师包/记录（只读）          │ 读 reference checkpoint
                    ┌───────────────┴──────────── pes2ts_data ───────┴───────────────────────────┐
                    │ rp_irc_teacher (truth_bridge 唯一入口) → core 教师数学                      │
                    │ rp_teacher/rp_records/rp_cohort readers                                     │
                    └───────────────▲────────────────────────────────────────────────────────────┘
                                    │ 纯 numpy 调用
                    ┌───────────────┴──────────── pes2ts_core (禁 torch) ────────────────────────┐
                     │ rp_actions/rp_records/rp_relax/rp_frozen 合同；active_core；rp_shield/rp_environment       │
                     │ rp_candidates；rp_fake_backend；irc_curve/…/curve_metrics；local_orca:           │
                     │ request_builder/runner/parser/validator = LocalOrcaRelaxBackend（唯一可启动 ORCA）│
                     │ 复用：reaction_edit_graph、truth_alignment、direct_mdp/env、cli_backend、  │
                     │        flywheel、stage_cli/stage_results/validation                        │
```

依赖方向单向：`v5 → data → core`；`infra` 不 import 业务；`archive` 只读。反向依赖由 `arch_guard.py` G3 拦截。

## 6. 容量计划（LOC）

### 6.1 需求与缺口

| 项目 | 行 |
|---|---:|
| core 新增 | 1,900 |
| data 新增 | 390 |
| v5 新增（含 runner/trainer 小改 90） | 2,070 |
| **合计新增** | **4,360** |
| 受 G6 约束（data+v5） | 2,460 |
| v1.0 基线余量（上限 25,500） | 298 |
| **owner 已批准上限 28,000 后余量** | **≈ 2,798（缺口已消除）** |

### 6.2 方案比较

| 方案 | 做法 | 优点 | 风险 |
|---|---|---|---|
| A（**已批准**，2026-12-03 owner 裁决） | `MAX_ACTIVE_LOC` 25,500 → **28,000（+2,500）**，分 Wave 记账 | 一次裁决、余量约 338；不扭曲架构 | 预算跳升需书面理由与台账（本文件 + ADR-0037 v1.1 即台账） |
| B | 分两次 +1,000 / +1,000 | 增量小 | 两次 ADR/审批 churn，且仍紧张 |
| C | 把 v5 代码塞进 core | 不占预算 | 违反“core 禁 torch”与板块职责，**禁止**（裁决明文） |
| D | 删除 V5.6 序列架构或 V6.1 数据适配以腾空间 | 释放容量 | 破坏既有 V5/V6 计划，**不建议** |

**采用 A**，并附三条约束：

1. Wave 0 只做重构与集成（净增约 170，见 §6.3），先让 V6.1 工作树稳定；
2. 每个 Wave 结束报告 `data+v5` 实际 LOC 与新增文件数，累计不得超 28,000；
3. 若 W3 前已用尽余量，停止新增功能，优先复用/裁剪，不做自动二次加码。

### 6.3 分 Wave 预算（上限 28,000，owner 裁决台账）

| Wave | core 新增 | data 新增 | v5 新增 | 受 G6 累计新增（裁决值） | 备注 |
|---|---:|---:|---:|---:|---|
| W0 合同/集成 | 370 | 170 | 0 | **170** | rp_actions/rp_records/rp_relax/rp_frozen、cohort、records 读取 |
| W1 物理/教师 | 990 | 220 | 0 | **390**（220 新增） | active core、shield、环境、local_orca、教师 ingest |
| W2 模型/环境 | 540 | 0 | 900 | **1,290**（900 新增） | 教师数学、frozen adapter、rollout 骨架 |
| W3 RL/评测 | 0 | 0 | 1,170 | **2,460**（1,170 新增） | PPO、Flow、Benchmark、压测、验证 |
| 合计 | 1,900 | 390 | 2,070 | 2,460 | 28,000−25,202−2,460≈338 缓冲 |

## 7. 与旧代码的整合顺序（每步可独立验收）

1. **合同与 cohort**：新增 `rp_actions/rp_records`、`rp_cohort`、5K 指针；复用 `splits/policy` 的 sealed 门。验收：schema round-trip、5K 前缀/零交集、无 truth 读取。
2. **反应核与 Shield**：`active_core` + `rp_shield`；对照 `ChemicalControl`/forward-view mask。验收：mask 三表一致、越界拒绝、非核零动作。
3. **本地 ORCA 约束松弛**：`contracts/rp_relax`（`RelaxBackend` 协议）+ `integration/local_orca/{request_builder,runner,parser,validator}`（`LocalOrcaRelaxBackend`）+ `rp_fake_backend`；复用 `cli_backend` 纪律，`local_orca/runner.py` 登记 subprocess 白名单。验收：fake 全状态、幂等、成本完整、8 条真实 smoke。
4. **教师**：core 教师数学 + data ingest；复用 `truth_alignment` 几何与 `truth_bridge`。验收：自评分/重采样/偏移/停滞/回退 fixture。
5. **冻结 reference**：`coarse_encoder/latent_bridge/M1/P3` + `eval+no_grad` adapter；`DecoderContextV1` 复用。验收：parity、零残差、非核零。
6. **环境与记录**：`rp_environment`（认领 `direct_environment` 形状）+ `rp_records` store；复用 `_util.append_jsonl`。验收：状态机、resume、成本、删失。
7. **rollout/PPO**：`rp_views/rollout/batch`、`gae/ppo/flow`；只经 `trainer._backward/_optimizer_step`。验收：概率/GAE/on-policy/resume。
8. **Benchmark/压测/验证**：`rp_benchmark/rp_cost/rp_resources` + `physical_validation`；复用 `frame_terms/flywheel/stage_cli`。验收：六臂、全费用、W 扫描、OptTS/Freq/IRC。

**每步都必须先补它所认领的 dormant core 模块测试**（`direct_mdp/direct_environment/policy_adapter` 当前无测试），否则“复用”只是把未验证代码带入新链路。

## 8. 冲突与去重决策

| 冲突点 | 决策 |
|---|---|
| 原草案 `pes2ts/physics|teacher|rl|benchmark` 顶层目录 | **不建**；映射到三板块（见 §3） |
| 新 `orca_runner.py` / 并行 worker | **不建 `pes2ts/physics/orca_runner.py`**；V7.0 由 `pes2ts_core/integration/local_orca/` 的 `LocalOrcaRelaxBackend` 执行（owner 2026-12-03 裁决），ACP 为后续实现；并行 worker 复用 `rp_rollout`/`rp_resources`，不建第二调度器 |
| 新 `ppo_trainer.py` 训练循环 | **不建**；`training/ppo.py` 只产出损失/更新计划，执行走唯一 trainer |
| 新 `v7_*.py` 文件名 | **禁止**；用 `rp_*` 中性名 |
| `trajectory_buffer.py` | 用 `data/rp_batch.py`，只在当前 on-policy batch 内复用 4 epochs |
| `gae.py` | 放 `training/gae.py`（owner 裁决定名；v1.1 由 `advantages.py` 更名） |
| 与 `contracts/control.py` 重叠 | 不复用其 driver 语义；新 `RPActionSpace`，但沿用 typed rejection 风格 |
| 与 `contracts/direct.py` 重叠 | 新 `RP*` 记录；不把 RP 字段塞进 427 行 direct.py |
| 与 V6.1 `DecoderContextV1` 重叠 | 冻结 reference 直接复用；Actor/Critic 视图在 `rp_views` 上重建 |
| 测试文件命名 | `tests/{kernel,data,v5}/test_rp_*.py`；不新建 `tests/rp/` 顶层 |
| 文档/台账 | 本文件 + ADR-0037 + 三件套；新增文件进 `docs/README.md` 与台账 |

## 9. 风险登记

| 风险 | 影响 | 缓解 |
|---|---|---|
| dormant planning 代码未测试 | 复用即引入缺陷 | 认领前补 fixture；先 fake 后真实；不直接接线 1,431 行 `control_step` |
| `trainer.py` 1,311 行接近可维护上限 | 改动风险高 | 只加分发/参数组；PPO 逻辑放新文件；本轮不重构 trainer 主体 |
| LOC 上限 28,000 已批准，但缓冲仅约 338 | W3 前即耗尽 | 按 Wave 台账（170/220/900/1,170）逐 PR 报 LOC；超 28,000 停止并报告，不加码 |
| 三套 mask 语义 | 非核动作/冻结均值错位 | Wave 0 三表对照（`PES2TS_RP_RL_MaskCrosswalk_v1.md`）+ 每 episode 断言 |
| `DecoderContextV1` 宽度与 RP 视图不一致 | 加载/前向失败 | 冻结 reference 用原视图；RP Actor 只读 `key_v` 等已声明字段 |
| 本地 ORCA 执行器风险（进程组回收、WSL 跨边界 kill、exit 0 ≠ 收敛） | 僵尸/残留 `orca`/`otool_xtb` 进程；未收敛被误当 CONVERGED；宿主资源失控 | `runner.py` 独立进程组 + 超时 kill + 回收断言；`parser.py` 以收敛判据而非 exit code 判 CONVERGED；L6 注入 1 条 timeout 验证无残留；preflight 残留进程即降 W |
| 5K 全量成本 | 资源与时间超支 | 128/512 实测后签认；5K 只扩冠军 |
| 测试替身进入生产 | 科学结论失真 | `RelaxBackend` 类型区分 fake/real；报告标 `fake`；生产路径拒绝 fake |

## 10. 验收与门禁

- 每个 PR：`arch_guard.py --json`（G1–G6 全 0）、`docs_consistency --strict`、`check_docs_links`、`render_gv_map --check`、`pytest -q tests/{kernel,data,v5}`。
- 新文件 ≤350 行；新文件 LOC 与 §6 预算表逐项对账；超预算即停。
- 每个新模块必须同时提交：typed rejection、fixture、失败路径、成本/provenance 字段。
- 认领的 dormant 模块（`direct_mdp`、`direct_environment`、`policy_adapter`）在首次被 V7 import 的 PR 中补测试，否则该 PR 不得合并。
- 真实本地 ORCA 测试用 `orca` 标记，默认 CI 不跑；结果单独目录，不得写入训练默认路径。

## 11. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0 | 2026-12-03 | 首次成文：现状测量（129 文件/25,202 LOC/余 298）、A/B/C/D 复用分类、文件级新增清单（约 4,360 行）、新→旧依赖矩阵、容量方案（推荐 28,000）、8 步整合顺序、冲突去重、风险与门禁。 |
| v1.1 | 2026-12-03 | Owner 裁决同步：§0/§6 `MAX_ACTIVE_LOC` 28,000 **已批准**并按 Wave 记账（W0 170 / W1 220 / W2 900 / W3 1,170）；§2.2/§3.1/§4/§5/§7/§8/§9 将 `integration/acp/rp_relax_*.py` 三文件替换为 `integration/local_orca/{request_builder,runner,parser,validator}.py`（`LocalOrcaRelaxBackend`，调用 `/opt/orca_6_1_1/orca`）；`g1/rp_active_core.py`→`g1/active_core.py`；`training/advantages.py`→`training/gae.py`；新增 Wave 0 合同文件 `rp_relax.py`/`rp_frozen.py` 与 `rp_fake_backend.py`；风险行改为本地执行器风险；L10 验证与 24H 窗口解耦。 |
