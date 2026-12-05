# PES2TS 文档修订台账（协同性）

## 2026-12-05 增量登记：V7.0 Day-2 最终报告 — 过夜 Pilot No-Go 与五项 owner 裁决项

- **新增** [PES2TS V7.0 Day-2 24H Pilot 实证报告](../reports/PES2TS_V7.0_Day2_24H_Pilot实证报告_20261205.md)（**Evidence-ReadOnly**，由 `outputs/v7/day2/tools/make_report.py` 从 JSON 证据生成；原件 `outputs/v7/day2/V7_DAY2_24H_PILOT_REPORT.md`）：commit 链 `f0f6a09`→`2449fae`；LOC 30,052→**29,764**（红线 30,200 未触碰）；四项治理 + 704 passed ×3。
- **Phase 3 接线（c13b07b / f283049 / 2449fae）**：`model.policy_init` / `critic_init` 仅加载 actor / critic 权重；`ppo.actor_lr = 0` 为 Stage A 预热（actor 逐位冻结，梯度仍测）；BC 锚点（初始 actor 深拷贝，`coef_bc`）；第二 KL 护栏 `max_joint_kl`（超限步跳过并计数）；按 episode 槽位播种的配对评估；`PES2TS_RP_OUTPUTS_ROOT`（WSL 本地盘）；smoke 件移至 `training/rp_smoke.py`。顺带修复 `RPTransitionRecordV1.to_payload` 中 `physics_detail` 不可达的死代码。
- **真实运行（本地 ORCA 6.1.1，W=4）**：Stage 0 Frozen-BC 128 基线——`causal_progress_last` 0.391 [0.335, 0.448]，`PHYSICAL_ABORT` 46.1%（GEOMETRY_FAIL 43 / CONSTRAINT_FAIL 9 / 软熔断溢出 7），6.7 s/episode；Stage A Critic Warmup 200 ep——actor 逐位冻结，critic 在 batch 内拟合但不泛化，**explained_variance 末 5 轮 +0.0007（门限 0.10）→ 门禁 A 未通过**（回报方差 83.9% 来自「是否物理失败」）；同时宿主 commit 余量 5.36–6.62 GiB 触发 `HOST_COMMIT` 熔断（跑前空闲 10.2 GiB，桌面应用占 ~60 GiB）。按红线停机：**Stage B 与 Phase 4 未启动**，无残留进程、scratch 清空，证据归档。
- **owner 裁决项**：① `MAXITER_SOFT` 残余梯度限值对 LooseOpt·MaxIter 25 过严（失败帧中位 RMS 0.0037，2× 限值可通过 62%）；② CONVERGED 帧 ε=1e-4 Å 数值级越界即硬失败（旧失败 16/36）；③ `w_perp=0.10` 占奖励绝对量 67%，−10 仍在左尾留套利；④ critic 预热规模不足；⑤ 宿主 commit 余量 / WSL 页缓存归还。
- **登记**：`docs/README.md` 证据表新增本报告行。

## 2026-12-05 增量登记：V7.0 Day-2 Phase 2 — 防投机 Reward v2、MAXITER_SOFT 熔断与数据锁档

- **Reward schema v2**（[合同 v1.2 §9.1](../contracts/PES2TS_RP_RL_Contract_v1.md)）：移除独立 cosine 方向奖励（`w_direction=0` 构造时拒绝非零）；`r_t = 10·Δp_signed − 0.10·‖dq_perp‖²/l_ref² − 0.05·min(d_path²/d_ref²,4) − r_phys − 0.02`，终局 `PHYSICAL_ABORT` 加 `−10`。`Δp` 取**有符号**局部窗口锚点增量（后退为负），教师记录新增可选 `d_path/reward_perp/reward_path`，过渡记录新增可选 `physics_detail`。
- **冻结尺度**（`config/registry/rp_reward_scales_v1.json`，train split 上 320 条真实 Frozen-BC 转移、7,174 个 `CONVERGED` 步；`normalize_reward_online=false`）：`l_max=0.08 Å`（owner）、`l_ref=0.1535408972020069 Å`（P50 活性核步长）、`d_ref=0.47718275492367995 Å`（P50 路径距离）、`c_ref=6.0`（P50 梯度调用/步）。内核测试逐项断言配置默认值等于该文件。
- **六条虚拟轨迹**（真实 `step_reward`，`outputs/v7/day2/virtual_trajectories_v2.json`）：Oracle +5.44 > 半步 +2.24 > 碎步 −0.95 ≈ 往返 −0.96；错误分支 −16.98；3 Å 路径跳跃 +0.07 < 六个诚实步 +0.88；路径外跳跃 −38.2；提前终止 −8.87 < 正常推进 +5.44。
- **`physical_abort_penalty` 取 −10（授权上限）**：真实 BC 标定（`outputs/v7/day2/reward_calibration_bc320.json`）显示 `dq_perp` 项占奖励绝对量 67%（BC 参考策略步方向与教师向量近正交，方向分 0.017），BC 回报中位 −4.27、劣于 −5/−8/−10 的 episode 占 51%/36%/29%——即使 −10 也不能在左尾杜绝提前终止套利。**列为 owner 复议项**：建议下调 `w_perp` 或为 perp 项设上限；Stage B 的 `PHYSICAL_ABORT` 率门禁作为护栏。
- **MAXITER_SOFT**（合同 §9.2）：证据新增 `process_exit_ok/electronic_converged/geometry_converged/maxiter_reached/constraint_satisfied/frozen_drift_a`；`MaxIter` 退出帧按漂移 ≤0.020 Å、自由原子 RMS ≤0.002 / 最大 ≤0.008 Eh/bohr、无碰撞判软准入（−0.10 继续）；连续 ≥2 或累计 ≥5 软步即 `PHYSICAL_ABORT`；环境版本 `rp_environment_v2`；ORCA scratch 迁至 `/dev/shm/pes2ts_v7_scratch`，线程环境变量补 `NUMEXPR_NUM_THREADS=1`。
- **旧失败真实重放**（68 步，ORCA 6.1.1，81 s）：旧 `CONSTRAINT_FAIL` 36 步 → 14 软准入 / 6 `GEOMETRY_FAIL` / 16 仍硬失败；旧 `MAXITER_SOFT` 24 步 → 20 保持 / 4 转硬失败；`CONVERGED` 对照 8/8；无 NaN，最小原子间距 0.60 Å。仍失败的 16 步均为**几何收敛但漂移 1.25e-4–1.7e-3 Å（刚超 ε=1e-4）**——不在 `MAXITER` 路径，按规则保持硬失败，列为 **owner 复议项**（是否对 `CONVERGED` 帧统一 0.020 Å 容差）。此前 "17% BC PHYSICAL_ABORT 源于 MAXITER 路径" 的归因需据此修正：约一半是收敛帧的数值级约束越界。
- **数据锁档**：`config/registry/rp_teacher_train_subset_v1.json`（2,671 反应，全部 `interaction_train`，`confirm` 零交集；seed 17 内部分割：PPO 2,543 / 评估 128），sha256 `70581bf9…cb17a` 进入配置哈希与 run manifest；缺教师反应抛 `TEACHER_MISSING`。
- **顺带修复**：`collect_episode` 用剩余预算步数作上限，48 步预算实际 24 步即 `BUDGET_STOP`（此前真实轨迹 ≈24 步/episode 的原因）；改为 `max_steps`。fake 工程链路改用 `CohortFakeTeacher`。
- **门禁**：四项治理 + 701 passed；LOC 29,607（≤ 29,800）。文档：合同 v1.2（§9）、测试方案 v1.3（§7.2）。

## 2026-12-05 增量登记：V7.0 Day-2 Phase 1 — P0 "Actor 零更新" 根因修复与 L4 差分门禁

- **根因（实证；更正 T+16h 报告的推测）**：[T+16h 报告](../reports/PES2TS_V7.0_24H执行报告_20261203.md) 把 Mini-PPO "ratio≡1、approx_kl≡0" 归为 "runner 分发路径特有缺陷（未解决）"——**该推测不成立**。对真实 mini-PPO 检查点取证：`actor.head.*` 10 轮内恒为精确 0；AdamW 状态中 actor 组的 `exp_avg`/`exp_avg_sq` 经 15,280 步全为 0（策略梯度每一步恰为 0）；`actor.fc1/norm` 仅按 (1−lr·wd)^n≈0.986 衰减——AdamW 默认 `weight_decay=1e-2` 未取 `TrainConfig.weight_decay=0.0`，这正是 `policy_version` 每轮变化、掩盖停滞的来源。触发条件：commit `d558095` 为异构分子把 `minibatch_size` 设为 1，而 `ppo_loss` 按 minibatch 归一化优势，单样本的中心化优势恒为 0。当时的 "进程内直接调用对照" 用的是默认 minibatch（8），差异来自 minibatch 粒度而非分发路径。
- **修复**：`RPOnPolicyBatch` 记录整个 rollout batch 的优势矩（`build_batch` 计算一次，minibatch 继承），`ppo_loss` 按整 batch 归一化；`RPTrainer` 显式传 `weight_decay=配置值`；`RPActorCritic.train()` 始终保持冻结参考为 `eval()`；fake 工程链路引入 `CohortFakeTeacher`（此前 fake 训练路径无教师，优势恒为 0）。
- **一级监控**：`history[i]["update"]` 新增 `policy_version_before/after`、`actor_param_delta`、`critic_param_delta`、`actor_grad_norm_mean/max`、`actor_zero_grad_steps`；`ppo.summary()` 新增 `ratio_std`、`explained_variance`、`advantage_std_raw`、`n_valid`；`run_rp_train(abort_on_actor_stall=N)` 在连续 N 轮 actor 未动时以 `abort_reason="ACTOR_STALL"` 收尾。
- **L4 门禁**（`tests/v5/test_rp_l4_closed_loop.py`，8 项）：runner 全链路（`run_train`）在 P0 触发配置上 `actor_param_delta>0`；固定 buffer 上 runner 与直接路径两次 PPO 更新后参数 `allclose(1e-4, 1e-6)`；冻结参数与 buffer 逐位不变；单样本 minibatch 优势信号非零；零信号不漂移并触发熔断；非空转的 5+5 resume 数值容差等价。原 L4 用例只断言 "任一可训练参数发生变化"，被 weight decay 漂移满足，因而未能发现 P0。
- **文档**：[测试与压测方案 v1.2](PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md)（§7.2 优势归一化口径 + L4 差分门禁；resume 口径）；[代码开发计划 v1.2](PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md)（优势/恢复条目）。T+16h 报告为只读证据，其 "runner 路径缺陷未解决" 结论以本条为准。

## 2026-12-05 增量登记：V7.0 Day-2 Phase 0 代码瘦身（G6 区 LOC 30,052 → 29,370）

- **范围**：仅冗余/死代码与簿记，**无行为变更**；G6 区（`pes2ts_data`+`pes2ts_v5`+`infra`）Python LOC **30,052 → 29,370**（−684；Day-2 验收门禁 0 要求 ≤ 29,500，硬红线 30,200 未动）。
- **构成（如实拆分）**：① 死代码/零引用辅助 −66（`apply_normalization`、`_ptr_from_counts`、`detach_reference_sha`、`A0ShardCohortSource._draw_curve_coherent`、`V5Trainer._val_batches/_apply_ema`、`MaskedGaussian.std_is_fixed/reverse_kl`、`SplitPolicy.evaluation_split_names`）；② 19 个同构 typed-error 类收敛到 `pes2ts_core.contracts.core.TypedContractError` mixin（区内 −65；类名、基类型、`.code/.detail` 不变）；③ 移除 V5.6 兼容别名 `pes2ts_v5/screening.py`（薄封装，−93；唯一入口 `python -m pes2ts_v5.runner sweep`，ADR-0036 §3 修订）；④ **簿记/纯格式**：12 个纯 re-export facade 的 `__all__` 改为派生（逐文件以全新解释器校验集合完全相等，−252）与 14 个文件的逐行 `__all__` 打包为 ≤100 列（−184，名称列表不变，可回退）；⑤ 过期/重复说明文字 −18（`arch_guard` 过期的 25,000 上限与逐条修订史注释、`_contract_specs` 重复的分层说明）。
- **边界**：未删任何在用能力；`StandardBatch` 兼容垫片与仅测试引用的休眠读取器（`IdxV2Dataset`、`KeyAtomStreamView` 流式方法、`label_cache`/`light_index` 等）保留，列为 owner 裁决候选；门禁/测试结果见 Day-2 报告。
- **ADR-0036 v1.1**：§3 迁移表 `scripts/v5/run_screening.py` 行标注别名移除并升版本（`docs/README.md` 无该 ADR 逐条索引行，无需改动）。
- **测试稳健性（随 Phase 0 提交）**：`tests/v5/test_rp_rl_runner.py::test_exact_resume_5_plus_5_equals_10` 原断言 5+5 续训与 10 轮直跑**逐位相等**，在全量套件中间歇失败（≈10–20%）。定位结论：本机 CPU 栈上 torch 向量化核受内存对齐/线程次序影响，两次同输入运行存在 1e-13–1e-7 漂移，且 SGD(lr=1.0) 饱和更新会把该噪声放大到 PPO 统计量（单线程亦然）——**逐位可回放在本平台不成立**。改为：RNG/optimizer/离散记录（batch id、minibatch 索引、终止原因）严格相等；首个续训轮数值 tight（rel 1e-4），后续轮离散严格 + 数值 rel 2e-2；参数 rel 1e-3。25/25 次复跑通过。此前报告中 "exact-resume" 的表述应按此口径理解。

## 2026-12-03 增量登记：V7.0 24H 执行报告（T+16h）

- **新增** [PES2TS V7.0 24H 执行报告](../reports/PES2TS_V7.0_24H执行报告_20261203.md)（**Evidence-ReadOnly**）：commit 链 `299a27f`→`b200004`→Wave 1 合流→PR07→最终；LOC 终态 30,052/30,200；四门禁与 687 测试全绿；L0–L7 清单（fake/real）；四份核心报告指标（`outputs/v7/l6|l7|stage1|ppo/*.json`）；Day 2 预算（512 ≈1.3 h，3,200 PPO ≈7.5–9 h，W\*=1）与 Go/No-Go（**PPO No-Go**：runner 路径 actor 零更新缺陷未解；512 冻结消融有条件 Go）。
- **边界**：真实 ORCA 744 条轨迹（本地 6.1.1 GFN2-xTB）；未读 confirm；未跑 L10；所有 RL 数字为单 seed 工程诊断。
- **登记**：`docs/README.md` 证据与运维表新增本报告行。

## 2026-12-03 增量登记：PR07 接线与 LOC 终态重设（29,500 → 30,200 硬停，owner 批准）

- **PR07 接线（commit `1406b16`）**：唯一 runner `python -m pes2ts_v5.runner {train,eval,smoke}` 按 `model.kind == "rp_rl"` 分发到 `pes2ts_v5/training/rp_dispatch.py`；`RPTrainer` 继承 `V5Trainer`，反向/optimizer step 仍只在 `trainer.py`，optimizer 仅含 actor/critic 参数组；W 有界线程池采集与 B 解耦；教师适配器接 Agent B 的因果教师；schema 增 `training.mode/rl` 与 `rp_rl_extras`（`EvalConfig` 与 YAML loader 拆至 `configs/eval_config.py`、`configs/io.py` 以守住 350 行）。
- **LOC**：PR07 后实测 29,619（超 29,500 上限 119）；剩余必需新增为 5K 输入适配器（≈300）与环境去重（≤60）。owner 裁决**最终**重设 `MAX_ACTIVE_LOC` = **30,200**，此后 G6 区任何改动必须净增 ≤0。
- **工程冒烟**：`runner smoke --config config/experiments/rp_rl_smoke.yaml`（fake）3 iteration 全链路通过（rollout → GAE → PPO plan → consumed → checkpoint）。

## 2026-12-03 增量登记：Wave 1–2 合流与 LOC 二次重设（28,000 → 29,500，owner 批准）

- **合流实测**：D 1,184 + B 270 + C 2,601 = 新增 4,055 行（规划 W1 220 + W2 900 = 1,110），`data+v5+infra` 合计 **29,260**，超 28,000 硬上限 1,260 行；按熔断规则停止扩写并汇报。
- **owner 裁决**：一次性重设 `MAX_ACTIVE_LOC` 28,000 → **29,500**（`arch_guard.py` 与 baseline 同步）；实际 Wave 台账 W0 3 / W1 1,454 / W2 2,601；仅剩 PR07 接线（约 +200）为后续 G6 新增；超 29,500 即停。
- **合流内容**：A（`g1/active_core.py`、`rp_shield/rp_environment/rp_env_wrapper/rp_candidates.py`、`integration/local_orca/{request_builder,runner,parser,orca_files,validator}.py`，真实 ORCA 6.1.1 冒烟通过：`! GFN2-XTB EnGrad Opt LooseOpt`，冻结语法 `{ C <i> C }`）；B（`evaluation/{irc_curve,causal_alignment,global_alignment,vector_field,curve_metrics}.py`、`ingest/rp_irc_teacher.py`、`readers/rp_teacher.py`）；C（`models/rp_rl/*`、`data/rp_*`、`losses/rp_rl.py`、`training/{gae,ppo,flow_adaptation,rl_runner}.py`、`configs/rl.py`）；D（`splits/rp_cohort.py`、`readers/rp_records.py`、`evaluation/{rp_benchmark,rp_cost,rp_resources}.py`、`config/experiments/rp_rl_*.yaml`）。
- **合同增补（Integrator）**：`RPTransitionRecordV1.cost_source` 显式字段；`RPValidationCostV1` 不完整成本允许 None；YAML 物理参数对齐冻结合同（ε=1e-4、max_attempts=2、keep_output=failure_only、ORCA 6.1.1），campaign 级键移至顶层 `campaign:`。

## 2026-12-03 增量登记：Owner 裁决变更（本地 ORCA 执行器 + LOC 28,000）与 Wave 0 落档

- **裁决来源**：仓库所有者 2026-12-03 正式裁决，变更 V7.0（RP-RL）执行边界；基线 commit `299a27f`。
- **ADR-0037 v1.1**（[链接](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)）：D3 变更——保持 PES2TS 独立性，**移除**外部 ACP（`OrcaConstrainedOpt` / ACP-RP-1/2/3）作为 V7.0 阻塞前置；高频内环 `relax_step` 由 `pes2ts_core/integration/local_orca/` 的轻量本地执行器 `LocalOrcaRelaxBackend`（`request_builder.py` / `runner.py` / `parser.py` / `validator.py`，各 ≤350 行）调用本机 `/opt/orca_6_1_1/orca`（ORCA 6.1.1，WSL Ubuntu）；`RelaxBackend` 协议与 `pes2ts_rp_relax_request_v1` / `pes2ts_rp_relax_evidence_v1` 签名不变，ACP 可后续作为另一实现接入。此为 owner 批准、仅限本机 V7.0 研究原型的宪法 R3 有界例外；ADR-0036 三板块、core 禁 torch 与其余红线不变。最终 L10 验证解耦：24H 窗口不跑 OptTS+Freq+双向 IRC，只持久化候选几何与证据。
- **LOC 扩容批准**：G6 约束区（`pes2ts_data` + `pes2ts_v5` + `infra`）`MAX_ACTIVE_LOC` 一次性 25,500 → **28,000**（+2,500），按 Wave 记账 W0 170 / W1 220 / W2 900 / W3 1,170；禁止把 v5 代码塞进 `pes2ts_core` 规避 G6；累计超 28,000 即停止报告，无第二次自动加码。`infra/governance/arch_guard.py` 常量同步为 28,000（代码侧，非本台账编辑）。
- **Contract v1.1**（[链接](../contracts/PES2TS_RP_RL_Contract_v1.md)）：§1 正式物理转移改由 `RelaxBackend` 实现产出（`LocalOrcaRelaxBackend` 现行，ACP 后续；fake 必须标记）；§3.3 执行由后端决定；新增 §3.5 `RelaxBackend` 协议（submit/recover/validate；实现 `LocalOrcaRelaxBackend` 真实、`FakeRelaxBackend` 仅测试）。
- **代码体系 v1.1**（[链接](PES2TS_V7.0_代码体系_位置规模与复用依赖_v1.0_20261203.md)）：§0 LOC 28,000 已批准与 Wave 台账；§2.2 ACP 行改为仅模式参考；§3.1 `g1/rp_active_core.py`→`g1/active_core.py`，`integration/acp/rp_relax_*.py` 三行替换为 `integration/local_orca/{request_builder,runner,parser,validator}.py`（~140/~200/~150/~170）；§3.3 `training/advantages.py`→`training/gae.py`；§8/§9 改为本地 ORCA 执行器边界与风险；§6 以 28,000 为基准。
- **开发计划 v1.1**（[链接](PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md)）：§1 第 6 条改为 `RelaxBackend` 边界；§2 两实现说明与六签名冻结；§3.1 owner A 的 local_orca 四文件；ACP-RP-1/2/3 改为延后说明（不阻塞 V7.0）；Wave 1 新增 24H 窗口规模与熔断。
- **测试方案 v1.1**（[链接](PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md)）：新增 §0.1 四条熔断（commit<12 GiB / vmmem>20 GiB / 残留 orca·otool_xtb → 降 W；>60 s/episode → 减半；Oracle 约束失败>20% → 停 L7）；§2.2 唯一 ORCA 启动模块为 `local_orca/runner.py`（`SUBPROCESS_IMPORT_ALLOWLIST`，argv-only，禁 `shell=True`）；§8 L6 改为本地 ORCA smoke（W=1×2 → W=4×6 含 1 条注入 timeout）、preflight commit ≥15 GiB、记录 `orca`/`otool_xtb` 二进制 SHA；新增 §8.3 微并发压测（~32 条，W=1,2,4,8，W=12 仅 commit>18 GiB）；§9 注明 24H 内 Stage 1 = 2 轮×128、Mini-PPO = 10 iter×B=16。
- **Wave 0 新增产物登记**：`pes2ts_core/contracts/rp_actions.py`、`rp_records.py`、`rp_relax.py`、`rp_frozen.py`；`pes2ts_core/generation/planning/rp_fake_backend.py`；`data/manifests/v7_rl_pilot_5k_v1.json`；[PES2TS RP-RL Mask Crosswalk v1](../contracts/PES2TS_RP_RL_MaskCrosswalk_v1.md)（三套 mask 显式对照：RP active core vs V6 forward-view key mask vs Classic driver mask）。
- **六个冻结签名（Wave 0）**：`select_active_core`、`build_relax_request`、`relax_step`、`teacher_at_step`、`score_trajectory`、`ppo_loss`（`pes2ts_core/contracts/rp_frozen.py::assert_frozen_signature` 机器校验）。
- **5K cohort 复核结论（`data/manifests/v7_rl_pilot_5k_v1.json`）**：5,000 唯一 ID、50K 严格前缀、dev/confirm 交集 0、父 SHA `c0d2cb2a…f3`、ids SHA `8e6b85f4…bc` 全部复算通过；**当前 crosswalk 下 canonical reaction groups = 5,000（`crg_id == curve_id`），历史记录 4,994 不可复现**，统计单位按 5,000 组登记并注明 4,994 为陈旧值；seed 17 内层 80/20 切分 4,000/1,000（`v53mp_pool_split`，curve 级隔离，因 crg 1:1 故 CRG 隔离成立）。
- **文件落点更正**：活跃核模块 `pes2ts_core/g1/active_core.py`（非 `rp_active_core.py`）；GAE 模块 `pes2ts_v5/training/gae.py`（非 `advantages.py`）；Agent A 拥有 `local_orca/` 与物理；B 拥有 IRC 教师；C 拥有 RL 引擎；D 拥有 cohort/cost/benchmark。
- **同步**：`docs/README.md` 四条 V7.0 行描述改为本地 ORCA 执行器，并在 RP-RL Contract 行后新增 Mask Crosswalk 行。
- **边界**：本条只登记文档与裁决；V7.0 能力仍 `unknown`，`new_QC_calls=0`。

## 2026-12-03 增量登记：V7.0 代码体系（位置、规模、复用与依赖整合）

- **新增** [PES2TS V7.0 代码体系：位置规模与复用依赖](PES2TS_V7.0_代码体系_位置规模与复用依赖_v1.0_20261203.md)（**Active-Proposed**）：实测活跃区 129 文件 / **25,202 LOC** / 上限 25,500（余 298，单文件 350）；A/B/C/D 四类复用清单（A 直接 import、B 适配、C 仅参考、D 禁止）；指出 `pes2ts_core/generation/planning/` 的 `direct_mdp`/`direct_environment`/`policy_adapter` 约 3,200 行为 **dormant（未接线、无测试）**，V7 以“认领+补测试”复用；文件级新增约 **4,360 行**（core 1,900 / data 390 / v5 2,070 含小改 90），受 G6 约束 2,460 行；容量方案推荐 owner 一次性 25,500→**28,000** 并分 Wave 台账；给出新→旧依赖矩阵、分层依赖图、8 步整合顺序、冲突去重与风险登记。
- **同步**：`docs/README.md` 现行计划表新增本文件行；V7.0 代码开发计划 §1 增加本文件指针。

## 2026-12-03 增量登记：V7.0 RP-RL 物理闭环方案固化（ADR + 合同 + 研究/代码/测试三件套）

- **新增 ADR** [ADR-0037 V7.0 RP-RL 物理闭环与首批 5K 实验](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)（**Accepted**）：冻结 V7.0 唯一研究变量（固定反应核+ACP 限制性松弛+Residual MOVE RL）、ACP `OrcaConstrainedOpt` 执行边界、独立 RP-RL episode 语义、5K 数据角色（RL 交互/开发集合，非独立测试集）、逐级压测与 V6 前置门；取代全阶段方案 v2.0 的 V7.0–V7.3 版本分工。
- **新增合同** [PES2TS RP-RL Contract v1](../contracts/PES2TS_RP_RL_Contract_v1.md)（**Active-Normative**，仅 V7.0 研究原型）：约化势能面与三种位移、`pes2ts_rp_relax_request_v1` / `evidence_v1`、action 概率与非法动作 typed rejection、四类记录（Transition/Teacher/Episode/ValidationCost）、Actor/Critic/Teacher 信息分区、状态机与 terminated/truncated 语义。
- **新增研究方案** [PES2TS V7.0 RP-RL 冻结研究方案](PES2TS_V7.0_RP-RL_冻结研究方案_v1.0_20261203.md)（**Frozen-Preregistered**）：单侧 IRC 全曲线教师（κ=0.5，切向+纠偏）、因果/全局配准分离、零初始化等变残差高斯策略、特权 Critic、PPO+KL+Flow 损失与超参、Oracle/六臂消融、5K cohort 身份与成本模型（5K 全量单遍约 180 万梯度调用/250 CPU 核时的草案估算）、版本边界。
- **新增代码计划** [PES2TS V7.0 代码开发与并行实施计划](PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md)（**Active-Proposed**）：把原草案独立 `physics/rl/benchmark` 目录映射到 `pes2ts_core`/`pes2ts_data`/`pes2ts_v5` 三板块，冻结四个跨模块接口、文件级 owner 与 Wave 0–4、PPO 十项实现断言、PR 顺序与四级 DoD；明确不新增第二 CLI/训练器/直启 ORCA；W0 前置 LOC 预算（当前约 25,202/25,500）与 frozen adapter/mask 对齐。
- **新增测试方案** [PES2TS V7.0 逐层测试与 5K 并行压测方案](PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md)（**Frozen-Preregistered**）：L0–L10 逐层门、真实 ORCA 8-episode smoke 与 EnGrad/有限差分、32 Oracle、128/512 三 seed 扩量门、本机 W=1/2/4/8/12/14/16 压力矩阵与 70% 效率/资源停止线、5K 预算签认与独立 OptTS/Freq/IRC 验收。
- **关键事实核验**：5K 名单为 50K 的严格前缀（5,000 唯一 ID，`sha256("\n".join(ids))` = `8e6b85f4…bc`；父 manifest `c0d2cb2a…f3`），与 dev 589/confirm 2,000 交集为 0；历史记录 4,994 canonical groups，Wave 0 须按当前 crosswalk 复核；本机实际 ORCA 为 6.1.1（`/opt/orca_6_1_1/orca`），方案按实测版本锁定。
- **评审修正已入文**：PPO 整轮冻结旧策略、越界拒绝不 clamp、SCF 减半作为环境 attempt、Stage 1 为 DAgger 式监督（非 PPO on-policy）、σ 为每 Cartesian 分量、固定 σ 无 entropy 梯度、frozen `eval+no_grad` adapter、RP/forward-view/Classic mask 对齐、在线能量参考禁用 `eg11/x0`、`integration/validation.py` 的 DFT preparation 仍为 absent。
- **边界**：本轮只新增/同步文档，未改代码、未启动真实 ORCA/PPO、未读取 confirm/真值、`new_QC_calls=0`；V7.0 能力仍 `unknown`，G–V campaign 注册与预算签认属 Wave 0。

## 2026-11-24 增量登记：V6.1 开发与实验执行方案

- 新增 [V6.1 开发设计文档](PES2TS_V6.1_开发设计文档_v1.0_20261124.md) 和 [V6.1 开发与训练执行清单](PES2TS_V6.1_开发与训练执行清单_v1.0_20261124.md)，状态均为 **Active-Proposed**。登记 50k 池有效 xTB 帧交集、WBO/部分电荷缺口、固定双轨架构的 11 组零重算路线及条件式 13 组路线。评测资产补齐与访问按设计门禁放行。同步 `docs/README.md`。

## 2026-11-24 增量登记：科学叙事与论文技术总纲 v1 入库（科研叙事母版）

- **新增** [PES2TS 科学叙事与论文技术总纲 v1](../design/PES2TS_科学叙事与论文技术总纲_v1_20261124.md)（**Active-Proposed**，L2 执行层 / 科学叙事与对外表达）。定位：论文、组会/答辩报告与对外介绍的**科学主线母版**；不引入新规范、不升级任何能力声明。
- **背景纠偏**：此前的修订版把「科研叙事」写成了「法务审计报告」（满篇免责声明与仓库核查细节，主线被切碎）。本文件确立写作纪律——**工程审计归工程审计（留在 ADR/报告中）；发文章与作报告必须围绕一条科学主线展开**；审稿人防御性细节下沉 Methods/Limitations/SI。
- **内容骨架**：① 一句话定位（低级别受限势能面上的逆向 IRC 参数化 / Grimme-D3 式轻量、通用、泛函无关 TS 初猜引擎）；② 八节点逻辑链 + 六行一页汇报骨架；③ §3 三层理论推导（跨理论级别几何稳健性误差界、绝热消去与 Schur 补降维/惯性不变性、正向 IRC 适定 vs 逆向 IRC 病态的对比与参数化）；④ §4 `MOVE`+`PROCESS` 物理双指标与 EGNN + 解耦残差两阶段架构；⑤ §5 数据来源、图论约束化与 `family_holdout`/`confirm` 防泄漏原则；⑥ §6 单端点闭环工作流与 BC→RL 演进；⑦ §7 论文五张核心图表；⑧ §8 近/中/远期计划；⑨ §9 报告 vs. 论文使用建议；⑩ §10 工程依据索引（证据与执行细节按索引回仓库文档，不进正文）。
- **口径纪律**：叙事中的定量主张只引用已冻结报告——V5.3-MP（PROCESS 随数据提升、MOVE 趋于饱和）、V5.4.2（`no_backbone_winner`，A0 matched baseline 留任）、V5.4.3（M1 `rmse_zero` +4.77%、P3 endpoint AUPRC +0.283、dev AUPRC 0.437→0.901）；跨战役范围不同，明确不做因果外推。
- **登记**：`docs/README.md`「现行计划与设计」新增本文件行；本台账增量。
- **v1.1（同日补全）**：§3 由三层概要升级为**论文第 2 章完整正文**（1,210 行），并入统一理论命题与三项核心假设：① §3.1 跨理论级别几何稳健性（微扰驻点响应方程、一阶偏移界、Hessian 谱分解、Weyl/Davis–Kahan 拓扑保持、OptTS 收敛吸引域与误差预算 $\epsilon_{\mathrm{nav}}+g_*/\mu_*<r_{\mathrm{OptTS}}$）；② §3.2 化学约束低维有效 PES（键编辑矩阵与反应中心 $K$、条件弛豫流形 $\mathcal{M}_{\mathrm{rel}}$ 与嵌入 $\boldsymbol\Phi$、环境响应 Jacobian、Schur 补 + Sylvester 惯性 + 命题 1 鞍点指数保持、诱导度量 $\mathbf{G}=\mathbf{J}_\Phi^{\mathrm T}\mathbf{J}_\Phi$、切空间投影 $\mathbf{P}_T$ 与 IRC 保真指标 $\eta_{\mathrm{IRC}}$）；③ §3.3 逆向 IRC 病态性（$e^{\mathbf H_Rt}$ 指数放大与条件数、Hadamard 三条件、图论正则化 $\Delta\mathbf z\in\mathcal A_G$、环境弛豫稳定化误差界、条件向量场参数化、MOVE/PROCESS 定义与动力学相容 $\mathcal L_{\mathrm{cons}}$、Grönwall 路径误差界、完整闭环式 $\mathbf X_{t+1}=\mathcal R_{\mathrm L}[\mathbf X_t+\mathcal P_K^{\mathrm T}\pi^{\mathrm{MOVE}}]$）；④ §3.4 三假设实验协议（实验 I 分层理论级别 L0–L4 + 模态重叠 $S_{\mathrm{mode}}$；实验 II Oracle-H/L、Graph-Scan 对照 + 压缩率 $\rho_K$/覆盖率 $C_K$；实验 III 逐层对照 + $\mathrm{TSR}(B)$ 与 $C_{\mathrm{TS}}$）；⑤ §3.5 三层统一框架；⑥ §3.6 适用范围与扩展边界；⑦ §3.7 九条参考文献与本章结论。同步：§0 使用建议、§1.1 统一理论命题、§7 实验 I–III ↔ 论文 Figure 映射更新；`docs/README.md` 本文件行升级为 v1.1 描述；标题版本记 v1.1。
- **v1.2（同日再补全）**：§4/§5 由概要升级为**论文第 3/4 章完整正文**（合计新增约 1,900 行）。§4（论文第 3 章，两阶段解耦模型架构）：输入输出张量与 MOVE/PROCESS 物理对称性；EGNN + 反应事件图编码与手性 SO(3) 特征；不变内积/门控的等变方向基残差 MOVE 解码器；事件图 PROCESS 解码器；复合损失（位移 Huber/幅度/方向余弦/键距离/强方向/dead-zone）与零位移退化修正；多任务梯度冲突与两阶段训练/零残差初始化；统一参数预算下的候选架构筛选协议与多目标约束；V5.3-MP（C 臂三档规模）与 V5.4.3（M1 37,272 参数、P3 36,210 参数、+4.77%/+0.283、dev 0.437→0.901）实证锚点。§5（论文第 4 章，数据与图论约束工程）：Reaction-QM 多理论级别数据；规范化/原子映射/键编辑事件图/关键原子集合；有向首次接触教师（d0=0.08 Å、cap 0.20 Å，合同冻结口径）与 PROCESS 教师；量纲与跨级别能量参考；CRG 与反应家族防泄漏划分、嵌套训练池；离线教师/在线推理信息隔离；第 3–4 章总结表与 R1–R8 补充文献。同步：标题/README 行记 v1.2；§7 增加第 3–4 章图表与正文五图分工说明；§10 增加规模/指标锚点行。
- **v1.3（同日三补全）**：§6/§7/§8 由概要升级为**论文第 5/6/7 章完整正文**，新增 §9–§12（Scope & Limitations / Conclusion / 中英文摘要 / R9–R20 补充文献），尾部索引与修订记录顺延为 §13–§15（合计新增约 1,200 行）。§6（第 5 章）：单端点闭环五步与软/硬约束环境弛豫、闭环状态式、TS 候选截取评分、OptTS+虚频+双向 IRC 验真、**Algorithm 1**（含 PathComplete/TSVerified 双成功事件与预算口径）、D3 式成本分解与跨泛函接口（式 5.1–5.13）。§7（第 6 章）：统一评价体系（式 6.1–6.7）、五张主图的假设/设计/布局草案/验收判据（式 6.8–6.12）、Track A/B 与生成式基线对照、三个真实机理案例；明确"预期/建议"均为实验设计。§8（第 7 章）：BC 目标、CMDP 定义与真实 PES 转移、成本感知奖励、IQL 策略目标与在线闭环、自适应 K、三阶段路线与 V5/V6/V7。同步：标题/README 记 v1.3；§0.3 论文取材、§1.2 节点 8 指针、旧 §10 引用统一改为 §14、§14 增加第 5–7 章协议锚点（明确 TSR/端到端实验"待执行"、confirm 仅 ID 名单）。

## 2026-11-24 增量登记：三板块收口（停手线实测）

- **清场**：`archive/`、`tests/legacy/`、`pes2ts_core/pesn/` 移出 master（冷存分支 `frozen/v4-v54-history`）；`pes2ts_data/builders`（6,077 行，输出已建仓登记）冻结至 tag `archive/data-builders-20261124`；活跃代码降至 **15,123 行**（arch_guard 预算内）。
- **接线**：`pes2ts_data` 契约 v2（BaseBatch/SequenceBatch/GraphBatch）+ readers v1.0.0 + 唯一 R1 桥 `truth_bridge.py`；引擎接入 `idx_v2:<path>` 真实数据源，真实数据 1 epoch 训练通过（SequenceBatch v2.0.0 validated）。
- **治理**：宪法 v2.10（三板块所有权 + 历史冻结增量）；`AGENT.md` 81 行；CODE_MAP v3 标 Historical 停更；arch_guard v2（G1–G6，0 tolerance/8 grandfathered）；docs 冻结链接 WARN 策略。
- **证据**：见 [执行记录 §14](../reports/PES2TS_代码分区重构执行记录_v1_20261123.md)；本地 CPU 全量 2151 passed / 4 平台差异失败；远端冷存与 WSL GPU 验证待 owner/管理员。

## 2026-11-24 增量登记：三板块清场与治理最小化（宪法 v2.10 + AGENT v4.0 + 冻结策略）

- **清场（master，提交 `45797cc`）**：`archive/`、`tests/legacy/`、`pes2ts_core/pesn/` 移出 master（764 文件，+428/−313,708 行）；完整历史保存在只读分支 **`frozen/v4-v54-history`** 与 tag **`archive/pre-v55-legacy-20261123`**、**`archive/v5x-reorg-20261123`**（历史不可变、符合 P1，不是删除证据）。`pes2ts_core/pesn/contracts/` 迁至 `pes2ts_core/contracts/`；活数据依赖迁至 `pes2ts_data/readers/`；唯一 R1 桥 = `pes2ts_data/truth_bridge.py`（`pes2ts_core/utils/truth_guard.py` allowlist 登记，门禁机器 `pes2ts_data/_truth_gate.py`）。
- **宪法 v2.10 最小增量**：[PES2TS 开发宪法 v1](../PES2TS_开发宪法_v1.md) 顶部新增 2026-11-24 增量行 + §15 记录：三板块所有权（`pes2ts_core` 化学/物理内核禁 torch；`pes2ts_data` 数据&真值层；`pes2ts_v5` 唯一训练/评测引擎；`infra` 仅门禁运维）、历史冻结、`pes2ts_core/pesn/` 冻结/删除后 §2.3/§2.6 的"pesn 唯一预测器代码根"条款仅对新开发失效；R1–R6 不变。
- **AGENT.md 重写（v4.0，≤150 行）**：[AGENT.md](../../AGENT.md) 改为三板块 + 唯一命令入口（`python -m pes2ts_v5.runner {train,eval,sweep,smoke}` + 门禁）+ 四条工程红线（禁第二 trainer/`.backward()` 站点、禁战役版本号 `.py`、活跃文件 ≤350 行、禁自造框架/脚本）+ No-Read/No-Write 仅指向冻结分支（不在工作树）+ 指向 ADR-0036 / 宪法 v2.10；明确宪法优先。
- **CODE_MAP v3 停更**：[CODE_MAP v3](../design/PES2TS_CODE_MAP_v3_20261123.md) 标 **Historical**：三板块后目录树 + `infra/governance/arch_guard.py` 为活地图，本文件仅作 2026-11-23 时点快照（不重构正文）。
- **链接门禁冻结策略**：`infra/governance/check_docs_links.py` 对解析到 `archive/`、`tests/legacy/`、`pes2ts_core/pesn/`、`scripts/`、`config/campaigns/` 的历史链接输出 WARN（`frozen-history: see branch frozen/v4-v54-history`）而非 ERROR；其余路径保持严格 0 error。
- **登记**：本台账增量；`docs/README.md` 宪法行 v2.10 / AGENT v4.0 / CODE_MAP 行 Historical + 新增「三板块清场（2026-11-24）」节；执行记录追加 §12 清场与冷存。清场后文档门实测：`docs_consistency --strict` CLEAN（155 文件 0 violation）、`check_docs_links` 0 error（167 docs，23 条 frozen-history 容忍）、`render_gv_map --check` current、`pytest -q tests/kernel` 44 passed。

## 2026-11-23 增量登记：开发进度报告 v1（宪法 × 最新方案 × 仓库现状）

- **新增** [PES2TS 开发进度报告 v1](../reports/PES2TS_开发进度报告_v1_20261123.md)（**Evidence-ReadOnly**）：按三轴（G 能力 / V 战役 / 数据+代码就绪度）汇总——G0 具备、G1 大部分、G2 部分（24 例 13 complete/9 partial/2 rejected，validated=0）、G3.P 已训练但 sealed/整族评测未冻结、G3.0–G4 未启动；registry 26 战役（12 executed/5 proposed/9 archived）+ 计划 14 战役（V5.5→V7.3，0 执行）；里程碑 M0 达成/M1 部分/M2–M8 未开始；datastore ACTIVE 与 114.95 GiB 回收实测；治理漂移 G-01…G-12（宪法 vs 五区、AGENT 矛盾、R1 真值桥未迁移、registry 落后等）；重构工作包 R1–R7 与 owner 决策 8 项。
- **同步修正**：回退宪法 v2.8 历史增量段中本轮误改的门禁命令路径（`infra/governance/…` → 原文 `scripts/agent_ops/…`），保持历史记录原样；该问题作为 G-04 记入进度报告，待宪法 v2.10 增量正式登记。
- **登记**：`docs/README.md`「证据与运维」表新增本报告行；本台账增量。

## 2026-11-23 增量登记：代码情况报告 v2（重组后代码事实更新）

- **新增** [PES2TS 代码情况报告 v2](../reports/PES2TS_代码情况报告_v2_20261123.md)（**Active-Reference**，重组后口径，取代 v1）：五区账本（跟踪 1,685 文件 / 1,027 `.py` / 452,175 行；Zone2+3+4 新代码面 22,431 行、Zone1 底座 71,545 行、archive 111,728 行、tests/legacy 98,334 行）、四层契约实现度（含 `idx_v2` 已实现未接线、`stregnn_v2` typed blocked、`physics_residual` 显式未实现）、健康度（活跃三区 ruff 0 / F821 0、467 个 ≥100 行函数分布、TODO 17）、测试分层（日常 2,129 passed、`tests/v5` 100、`tests/data` 58、`tests/kernel` 38、legacy 全量 6,389 tests/31 POSIX-only 收集错误）、五门禁与 R1–R6 复审、owner 决策 O-1…O-4 与工程待办 E-1…E-7、调整指南与复现附录。
- **更新** [PES2TS 代码探查报告 v1](../reports/PES2TS_代码探查报告_v1_20261123.md)：加"已被 v2 取代"头注（保留历史证据，不覆写正文）。
- **登记**：`docs/README.md`「证据与运维」表新增 v2 行、v1 行改标历史。

## 2026-11-23 增量登记：五功能区重构知识化（CODE_MAP v3 + 执行记录 v1 + 审计日志轮转）

- **新增** [PES2TS 代码地图 v3](../design/PES2TS_CODE_MAP_v3_20261123.md)（**Active-Reference**；取代 [v2](../design/PES2TS_CODE_MAP_v2_20261018.md)，v2 保留为历史）：五功能区 `pes2ts_core`/`pes2ts_data`/`pes2ts_v5`/`infra`/`archive`、唯一训练引擎与 runner CLI、任务→入口表、`pes2ts_core/pesn/**` FROZEN；v2 的 78 条 `.py` 引用本次复核为 39 可解析 / 39 不可解析，收敛为 **28 个 NOT_IMPLEMENTED + 2 个历史名**（不再作为"丢失代码"）。
- **新增** [代码分区重构执行记录 v1](../reports/PES2TS_代码分区重构执行记录_v1_20261123.md)（**Evidence-ReadOnly**）：迁移提交 `ccd31f2`（**575 重命名 + 50 修改 + 14 新增 + 0 删除**）；五区/单向依赖矩阵/逐树迁移表（含 `scripts/` 根 **66 个一次性脚本**——任务简报口径 64，已按 git 实测修正；`scripts/local/` 11 个未版本化脚本按 sha256 退役）；`StandardBatch`、R6 split firewall、datastore registry、模型/损失 registry、config schema、单一 trainer+callbacks、runner CLI、`arch_guard` 五门证据；门禁实跑结果与未做清单（G–V 语义待决、legacy POSIX/依赖限制、GPU/WSL 全量 pytest 待补）。
- **新增** `infra/runtime/log_rotate.py`：R1 审计日志 `data/manifests/truth_access_log.jsonl`（326,877,347 B）的按大小轮转工具——`path -> .1`、`.1 -> .2`… 原子重命名，**绝不原地截断、绝不删除**；链满拒绝（`CHAIN_FULL`）；`--dry-run` 只报告；cron/任务计划程序调用，库代码不得 import。
- **登记**：`docs/README.md`「现行计划与设计」新增 v3 行（v2 标注历史）+「证据与运维」新增执行记录行；`docs/archive_tree/00_global/authority_map.md`「代码地图」行改指 v3；本台账增量。

## 2026-11-23 增量登记：代码探查报告 v1（清点、合规审计与归档建议）

- **新增** [PES2TS 代码探查报告 v1](../reports/PES2TS_代码探查报告_v1_20261123.md)（**Active-Reference**，只读清点，不改代码/规范）。
- **清点**：991 个 Python 文件 / 443,792 行（版本化 981）；`pes2ts_core` 365 / 162,756（`pesn` 185 / 91,073）、`tests` 345 / 148,231、`scripts` 225 / 123,791、`pes2ts_v5` 42 / 4,358；配置 10 战役 yaml + 13 模板 + 11 pesn + 2 v5；CI 两档（base 无 torch / pesn 全量）。
- **健康度**：ruff 847 项（F401 266 / E702 174 / F841 118 / F821 45，其中 42 条为 `from __future__ import annotations` 下的 `Final` 注解噪声）；≥100 行函数 462 个；TODO/FIXME 17；缺模块 docstring 15；`__pycache__` 62 个；`scripts/local/` 11 个 git-ignored 一次性脚本（清理候选）。
- **合规审计**：R1–R6 机制在位；P1–P5 合规；受保护目录（generation/integration/ranking/evaluation）与 V4 dual_ts 文件自 2026-10-18 未改（P1 合规）。**门禁实跑 1 红 3 绿**：`truth_guard` FAIL（4 处 `torch.eval()` 被判 DYNAMIC_EXEC_RISK，误报但门禁真红）；docs CLEAN / links 0 error / gv-map PASS / registry tests 26 passed。
- **遗留识别**：40 个「生产代码未导入」模块（2 例外 + 13 V4 冻结 + 25 V5.4.x/规划备用；全仓真死模块仅 1 个 `dual_ts_legacy_labels`）；`CODE_MAP` 78 个 `.py` 引用中 39 个 planned 未实现，且未收录 `pes2ts_v5/`、`scripts/datastore/`、`scripts/infra/`；G–V 注册表 V6/V7 仍 archived 旧语义、V5.4/V5.4.3 状态漂移。
- **归档建议**：A 保留（主干/受保护/V5 骨架/tests）/ B 冻结（V4 与 V5.4.x，59+47 文件）/ C 移入 archive（`archive/v5x_scripts/agent_ops` 66 文件 60.8k 行、`archive/v5x_scripts/campaigns` 31 文件 26.9k 行、10 战役 yaml + 13 模板）/ D 清理（缓存、`scripts/local`）。执行顺序：修红灯 → 更新 CODE_MAP/注册表 → 归档移动（不改逻辑）→ 清工作区 → 台账/档案树登记。
- **登记**：`docs/README.md`「证据与运维」表新增本报告行；本台账增量。

## 2026-11-23 增量登记：数据资产清盘与统一数据仓执行（方案 v1.1 §11）

- **新增章节**：[本地数据资产整合与数据工程方案 v1.1](PES2TS_本地数据资产整合与数据工程方案_v1_20261123.md) 追加 **§11 执行记录**（清盘账本、数据仓验收、三处假设冲突裁决、<50 GiB 路径、管理员清单）。
- **已执行（有墓碑/账本留痕）**：只读标签 `archive/pre-v55-legacy-20261123`（本地，推送待 SSH host key）；`outputs/` 34 个历史战役（130 万文件）单文件留痕后清盘 **70.19 GiB**；xTB 归档 **16.85 GiB**；WSL `fragments/` **51 GiB**；xTB `run/logs`（288 万小文件）**13.90 GiB**；xTB `manifest/shards` + `run/results` JSONL **14.02 GiB**（无损入 `xtb_points.parquet`）。**Windows 合计回收 ≈114.95 GiB**，E: 可用 93.44 → 220.11 GiB。
- **统一数据仓 `/pes2ts_datastore`（WSL ext4）建成，状态 ACTIVE**：`master_split`（66,195×23，sha `701018a1…`）、`frame_crosswalk`（7,342,581×15，sha `674773a9…`，全量几何 0 mismatch）、`xtb_row_ledger`（2,877,830 逐行去留）、`excluded_ledger`（2,812 条，34,882 点缺口全平）、`xtb_points`（2,877,830×19，含 `scf_log_sha256`）、geometry/DFT/g1 通道（g1 summary 199,217×238，sha `ad6db043…`）；registry 见 `01_master_index/datastore_registry.json`。
- **三处与方案假设不符（待 owner 裁决，§11.3）**：D-1 `export` 与 `export_contracts_v1` 非重复（原始 vs 脱敏）；D-2 六表 CSV/light-index/labels-cache 是 `key_atom_dataset_v3.py` 活依赖，回收 67 GiB 前需先移植 reader；D-3 20k 为 50k 真子集（26,038⊆64,195）但仍被 `r3_v53mp_scale_paired_ci.py` 引用。
- **待管理员**：`fstrim` 已完成（711.7 GiB trimmed）且 WSL 已 shutdown，但 `ext4.vhdx` 仍 358.2 GiB，需 **管理员 diskpart compact**（§11.4）；页面文件迁 D: + C: 清盘（B1）仍需管理员+重启。**当前未达 <50 GiB 目标**：需完成 vhdx compact + D-3 + D-2 三步（§11.4 路径）。

## 2026-11-23 增量登记：本地数据资产整合与数据工程方案 v1 入库

- **新增** [PES2TS 本地数据资产整合与数据工程方案 v1](PES2TS_本地数据资产整合与数据工程方案_v1_20261123.md)（**Active-Proposed**；数据侧执行方案，不改研究设计与训练矩阵）。
- **资产盘点（2026-11-23 实测，容量单位 GiB）**：Windows 仓库数据资产 ≈139.5 GiB（`data` 69.2 + `outputs` 70.2 + 代码/文档 0.09）；其中 `data/raw` 48.5 GiB（xTB 解压包 31.5 + 归档 16.85 + Reaction-QM CSV 0.13）、`data/ground_truth` 11.3 GiB、`data/interim` 9.1 GiB/1,363,075 文件、`data/manifests` 0.3 GiB/47 文件；WSL 建库数据 182 GiB（50k 128 + 20k 54，`ext4.vhdx` 358.2 GiB）；磁盘 E: 余 93.5 GiB、C: 余 24.9 GiB。
- **核心产出**：① 五类资产账本与容量预算；② L0–L4 划分链 + 四类测试集口径复核；③ **能量/梯度五通道登记表**（DFT 节点能/DFT 帧力/xTB 单点 E·g/G2 扫描能/精化单点能），明确禁止跨方法绝对能量相减；④ **xTB 数据集三层接入工程**（`pes2ts_v5/data/xtb_singlepoints.py` 包级 reader/index → `scripts/v55/build_xtb_g1_view.py` 帧级对齐视图 → V5 G1 消费者/V6 适配器），含配置契约、4 个测试与接入 PR 六条验收证据；⑤ V5/V6 落位矩阵（V5.6-B/V5.7-B G1 对照 + V6.2 SFT 预热；不进 V5.5 主表/测试集/在线回路）；⑥ M1–M11 矛盾裁决 + H1–H5 待所有者签认；⑦ D0–D5 分阶段执行路线。
- **口径裁决（M5）**：xTB"单点数"统一为 **2,877,830 行**（= 成功 2,877,433 + 失败 397）；2,912,712 为名义上限；`34,486,722` 实为 `Σ n_points` 记账值（≈12×行数−短分支缺口 47,238），**不得再当单点数引用**；后续修正注册 JSON 注释。
- **最大技术缺口**：xTB `reaction_id/direction/frame_index` 与 V5 `idx_v2` 的 `curve_id/node_index` 无现成 crosswalk，必须先建并冻结 `frame_key ↔ (curve_id, node_index)` 映射（D1）。
- **待所有者裁决**：① 2,877,830 口径确认并修正注册 JSON；② 是否补 dev 589 的 xTB 单点（否则 V5.6-B G1 对照无法在 dev 复现）；③ `pre_relaxed_v1` 是否二次计算；④ `C_valid` 是否预注册为 V6 主指标；⑤ 五接口 ADR-0036。
- **同步动作**：`docs/README.md` 现行计划表 + 本台账 + `authority_map.md` 登记；训练大纲 §7.1 关系表补本文件指针。
- **执行前置**：宿主 commit 余量 ≈10.8 GB 仍未达重活前置（B1）；D1/D2 可在 Windows 侧完成，不阻塞于宿主整改。

## 2026-11-23 增量登记：V5 后续阶段训练大纲 v1（工作盘点 + 训练执行层）入库

- **新增** [PES2TS V5 后续阶段训练大纲 v1](PES2TS_V5后续阶段训练大纲_v1_20261123.md)（**Active**；V5.5–V5.8 执行层）。
- **工作盘点（截至 2026-11-23）**：① 文档基线齐备（v2.0 路线 / v2.1 研究设计 / WSL 稳定方案 / 训练划分标准）；② V5.6 工程骨架已入 git（commit `4fbf773`：14 架构 + 统一 Encoder/Heads + trainer/sweep + 6 个评估模块，合成 smoke M01/M04 通过，0.1M 档 Core 参数量 99,614–101,120、相对误差 ≤1.2%）；③ 数据底座确认为 `idx_v2`（64,195 曲线 / 128,390 intent / 7,342,581 帧 / 14,685,162 决策）；④ 新增 xTB 单点标签集 `train_fit`（120,222 反应 / 240,444 分支 / 34,486,722 点，校验 PASS，commit `34f2296`）；⑤ 缺口：`tests/v5`、`V5_CODE_MAP`、真实 `idx_v2` 冒烟、V5.5 契约与审计报告未交付；宿主 commit 余量 ≈10.8 GB 仍不满足重活前置。
- **大纲要点**：V5.5 四层数据/三头标签/四测试集冻结口径；V5.6-A（14×1 seed，35% 分层子集 ≈17.5k 曲线，G0）→ V5.6-B（8×3 seeds，完整 pool，三公平轴 + CfC vs Time-aware GRU 强制对照）→ V5.7-A 四组消融 + Δs → V5.7-B T1–T5/R0/R1/三图 → V5.8 规模/CPU/一主一对照冻结；122 run 预算与 ≤~87 h GPU 序贯初估（待 M3 校准）；每阶段 Go/No-Go 与产物登记。
- **稳定性前置**：训练必须按 `docs/infra/PES2TS_WSL稳定运行与内存治理方案_v1_20261122.md` 执行（preflight → `wsl_guarded_run.sh --mem 16G` → 阶段末回收/关机）；宿主整改（页面文件迁 D: 24–32 GB + C: 清盘）为 M3 前置。
- **同步动作**：`docs/README.md` 现行计划表 + 本台账 + `docs/archive_tree/00_global/authority_map.md` 登记；v2.1 方案 §8 增加执行层指针并补记 idx_v2 / xTB / V5.6 骨架三项资产；V5.6 代码基线 commit `4fbf773`。
- **待所有者裁决**：① 是否认可本大纲作为 V5.5–V5.8 执行基线；② 四测试集在 50k 资产上的构造方案（Scaffold/Size-OOD 需新增派生脚本）；③ V5.6-A 是否以 35% family 分层子集启动（而非全 pool）；④ 宿主整改时间窗。

## 2026-11-22 增量登记：WSL 稳定运行与内存治理方案 v1（宿主提交内存 OOM 事故治理）入库

- **新增** [PES2TS WSL 稳定运行与内存治理方案 v1](../infra/PES2TS_WSL稳定运行与内存治理方案_v1_20261122.md)（**Active**，立即生效）。
- **背景事故**：2026-11-22 01:02:11 与 11:32:33，DSH 桌面端 renderer 两次 `Desktop renderer exited: oom` 退出，导致智能体轮次中止。硬证据：WSL `vmmemWSL` 30 天内 6 次冲到 21–30 GB；两次崩溃分别与 Windows 低虚拟内存事件 2004 同秒/11 秒内；宿主 commit 限额仅 ≈72.6 GB（页面文件 9.6 GB 位于仅剩 22.4 GB 的 C: 盘）；崩溃前正在对 19.9 GB `irc_edge.csv`、9.9 GB `labels_cache_v53mp.npz`、24 GB `sample_view.csv` 做全量读取。
- **根因**：不是模型/智能体逻辑错误，也不是休眠/断电/蓝屏；是"WSL 内存膨胀 → 宿主 commit 耗尽 → Chromium 渲染进程 OOM"的跨层失败。
- **方案要点（四层防线）**：F1 配置（维持 `config/wslconfig.recommended.ini` 的 36 GB reviewed floor / swap=0 / gradual，数据审计日可选 `dropcache` 严格档）；F2 宿主编排（页面文件迁 D: 固定 24–32 GB、C: 清盘、5 分钟巡检、CRIT 熔断）；F3 Guest 执行（重活必须走 `scripts/infra/wsl_guarded_run.sh` cgroup `MemoryMax`，禁止全量读大文件，阶段末 `wsl_reclaim.sh`）；F4 会话/编排（后台跑+日志落盘、工具输出限幅、阶段末 `wsl --shutdown`、会话拆分）。
- **新增脚本**：`scripts/infra/wsl_stability_check.ps1`（宿主 preflight：commit/pagefile/vmmem/磁盘/VHDX/Event 2004，exit 0/1/2）、`scripts/infra/wsl_guarded_run.sh`（systemd cgroup 受限运行，默认委托既有 `cgroup_scope.sh`）、`scripts/infra/wsl_reclaim.sh`（guest sync+drop_caches）。**复用既有** `scripts/infra/cgroup_scope.sh`、`host_commit_monitor.ps1`、`thread_caps.sh`（S4 infra plan §5.1/§5.5 产物）。
- **配置增补**：`config/wslconfig.recommended.ini` 追加 v2 稳定性增补段（reviewed 值不变；写入本次事故、操作协议与严格档说明）；其原引用的已退役 `docs/infra/wsl_memory_governance.md` 改指本方案。
- **待管理员执行（Windows + 重启）**：① 页面文件迁 D: 固定 24–32 GB；② C: 清盘至 ≥30 GB；③ 每 5 分钟巡检计划任务（可选 `-AutoShutdown` 熔断）。
- **索引**：已登记 `docs/README.md`"证据与运维"表（替换原已退役的 `wsl_memory_governance.md` 行）。

## 2026-11-22 增量登记：V5 深度模型架构 Benchmark 方案 v2.1（V5 详细实验路线）入库

- **新增** [PES2TS V5 深度模型架构 Benchmark：完整阶段性实验方案（v2.1）](PES2TS_V5_深度模型架构Benchmark方案_v2.1_20261122.md)（**Active-Proposed**；文档日期 2026-11-22，按治理入库）。
- **核心变更（相对 v2.0 的 V5 章）**：V5 从"6 架构/三网络对照"升级为**五大范式 14 类网络的 Architecture Benchmark**（M01–M14：Stateless MLP / Window-MLP / Causal TCN / GRU / Time-aware GRU / LSTM / xLSTM / CfC / LTC / Latent Neural ODE / Tiny Causal Transformer / Diagonal Selective SSM / S4D / Mamba-2 Small）；新增**三层公平对照**（参数量/训练预算/部署 CPU）、**四测试集协议**（ID / Scaffold-OOD / Family-OOD / Size-OOD）、**G0/G1 输入模式分离**、**两层筛选机制**（14→8→4）、**R0/R1 双 Rollout 赛道**、**122 次训练预算表**与三张核心图（Pareto/Rollout/非均匀采样）。
- **数学定义修正**：明确 IRC 不能提供"最优步长/启动 OptTS 时点"监督；V5 学习目标拆为 `Move`（局部方向与指定路径间隔位移）/`Process`（阶段与参考 TS 邻域）/`Trust`（离线风险代理），最优步长/回退/成功率留待 V6 真实闭环标定；Move 采用 **Residual Behavior Cloning**（`v̂ = v_C + f_θ(S_t)`，`Δq̂ = Δs·v̂`）。
- **取代边界**：**细化并取代** `PES2TS_V5-V7_全阶段研发与Benchmark方案_v2.0_20261121.md` 的 **V5 章（V5.5–V5.8 全部内容）**；v2.0 的 V6/V7 部分继续有效；v3.0 反应意图条件化主线、`ADR-0026` 帧契约、`MoveProcessContract v1` 语义不变；不改变 G0–G4 与 R1–R6。
- **仓库落地映射（§8）**：复用 `data/manifests/v5/frame_contract.json`（ADR-0026）、`v53mp_cohort_20k/50k_ids`、`/pes2ts_data/v53mp_50k_data`（r3 6 表 + 251 shards）、WSL `pes2ts-gpu` 环境；V5.3–V5.4 路线降为历史基线；目标工程结构为新建 `pes2ts_v5/`（与 `pes2ts_core` 并列）。
- **需另立 ADR 的触发点**：五接口冻结（建议 ADR-0036）、V5.5 轨迹级数据集与四测试集划分协议（建议 ADR-0037）、动态反应坐标入合同、`C_valid` 成为验收口径。
- **待所有者裁决**：① 是否正式采纳 v2.1 作为 V5.5–V5.8 唯一执行路线；② 是否新建 `pes2ts_v5/` 包；③ V5.5 是否以现有 50k 表 + 旧 frame contract 为唯一输入起点；④ 是否以 14 架构 × 1 seed 初筛作为 V5.6-A 第一个正式批次。
- **索引**：已登记 `docs/README.md`"现行计划与设计"表（v2.0 行同步标注 V5 章已被 v2.1 取代）。

## 2026-11-22 增量登记：V5–V7 全阶段研发与 Benchmark 方案 v2.0（路线重规划）入库

- **新增** [PES2TS V5–V7 全阶段研发与 Benchmark 方案（修订版 v2.0）](PES2TS_V5-V7_全阶段研发与Benchmark方案_v2.0_20261121.md)（**Active-Proposed**；文档日期 2026-11-21，2026-11-22 按治理入库）。
- **核心变更（相对 V5–V7 v3.0 的 V5.5–V5.8 规划）**：三阶段严格解耦——**V5 只做纯离线架构 Benchmark**（MLP/Window-MLP/GRU/CfC/Selective SSM/Tiny Causal Transformer，18+9=27 次训练）；**V6 做真实 xTB 闭环与监督校准**（安全层、Closed-loop Pilot 20–30 反应、SFT 三轮、Physical Benchmark 与 `C_valid`）；**V7 做 RL 成本优化**（预算约束 MDP、分层奖励、受限策略、自适应反应坐标 Fixed-k/Step-RL/Subspace-RL/Joint-RL）。原 V5.7（物理约束优化）与 V5.8（DFT 验证）**迁入 V6**；新增 H5-A/B/C 三假设、V5.7 三类离线测试与防未来信息泄漏约束、V5.8 三层筛选与"一主一对照"冻结交付、12 项里程碑与 Go/No-Go、五个冻结接口（ReactionSpec/Observation/ActionProposal/StepResult/TSValidation）与 ACP3 对接、P0–P3 近期优先级。
- **取代边界**：仅修订 `PES2TS_V5-V7_反应意图条件化与低维生长方案_v3.0_20261020.md` 的 V5.5–V5.8 路线与验收部分；v3.0 的 V5 反应意图条件化主线、`ADR-0030`/`ADR-0031`、`MoveProcessContract v1` 语义不变。不改变 G0–G4 阶段边界与 R1–R6 红线。
- **需另立 ADR 的触发点**：五接口冻结（建议 ADR-0036）、动态反应坐标进入正式任务合同（`MoveProcessContract` 换版）、`C_valid` 成为正式验收口径。
- **待所有者裁决**：① 是否正式采纳本 v2.0 路线；② 五接口是否冻结并立 ADR-0036；③ V5.5 数据工程是否以本方案 P0 清单为唯一输入；④ `C_valid` 是否预注册为 V6 主指标。
- **索引**：已登记 `docs/README.md`"现行计划与设计"表；本文档与 `PES2TS_V5-V7_反应意图条件化与低维生长方案_v3.0_20261020.md` 并列，后者 V5.5–V5.8 规划部分以本文档为准。

## 2026-11-22 增量登记：文档清理执行（standard 档 D1+D2；退役 107 份 + 档案树落成）

- **治理前置（同日完成）**：新增 [ADR-0035 文档生命周期与退役政策](../design/decisions/ADR-0035-文档生命周期与退役政策.md)（Accepted）；修订 [AGENT.md](../../AGENT.md) §9.4 增加"可退役"例外与 §9.6 文档生命周期；本台账新增"退役"动作。
- **档案树落成**：`docs/archive_tree/` **32 份**（7 期 / 17 条目 + 横切层 X0 + 索引/模板/变更/证据/元数据），内容来自 `doc_cleanup/20261121/ARCHIVE_TREE.md` 成稿（17 条目全部落盘，含 N01–N21 负结果总表）；`docs/README.md` 同步重写为 4 入口短索引（v2.0）。
- **执行规模**：**退役 107 份**（D1 低风险 56 + D2 中风险 51）；另暂缓：`MERGE_INTO` 8 份（需先并入目标）、`GATE_CONFIG_MUST_CHANGE` 15 份（aggressive 档，需同 PR 改门禁配置）、`docs/reports/PES2TS_V52R_输入充分性决策记录_20261021.md`（被 `g_v_map` 引用，保留）。核心保留集 **101 份**（含 34 ADR 全留）。
- **安全机制**：删除前 commit `76ab46c` 为基线；tag `pre-doc-purge-20261121`；bundle `PES2TS-pre-doc-purge-20261121.bundle`（23.2 MB，verify OK）；tar `PES2TS-docs-20261121.tar.gz`（2.7 MB）；恢复演练 5/5 通过。逐条流水见 [RETIRE_LOG.md](../infra/doc_cleanup/20261121/RETIRE_LOG.md)（107 行，含原路径/档案条目/恢复锚点）。
- **链接与索引**：自动改写 143 处指向被退役文件的 markdown 链接（38 个文件）→ 改指档案树条目；`docs/README.md` 重写为短索引；`docs_consistency --strict` **0 violation**、`check_docs_links` **0 error / 132 warning**（较基线 172 减少 40，来自已退役报告中的历史绝对路径）、`render_gv_map --check` current、registry **26 passed**。
- **边界**：未执行 aggressive 档（不动 15 条门禁钉死路径，未改 `docs_consistency_config.json` / `g_v_map.yaml` / CI）；未删除 `docs/agent_runs/state/gates/**`、`artifacts/**/model_card.md`、`docs/archive/**` manifest；未改写任何保留文档的正文（仅链接与索引）。

## 2026-11-21 增量登记：开发档案树与文档清理方案 v1.0（系统性瘦身提案）

- **新增** [PES2TS 开发档案树与文档清理方案 v1.0](../infra/PES2TS_开发档案树与文档清理方案_v1_20261121.md)（**Active-Proposed；提案 + 执行方案**）。背景：仓库所有者判断"大量开发文档已无保留价值"，要求系统性清理并归档为开发档案树；本方案是其可执行化。**扩展** [归档方案 v2.0](../infra/PES2TS_开发文档规范化归档方案_v2_20261121.md)，并**部分变更**其 §7.3"删除红线"（仅对过程性文档开放"可恢复退役"，SSOT/合同/ADR/模型卡/门禁证据仍永不删除）。
- **两部分产出**：①**开发档案树** `docs/archive_tree/`（**7 期 / 17 条目 / 1 横切层，共 32 份**），记录每期核心思路/关键决策/量化成果/**负结果**/证据指针；②**核心文档集 44 个受管单元（≈98 份文件）** + owner 制 + 双周 30 分钟同步 + 讨论→文档五类落点判定树 + 48h 落档 + 季度档案刷新。
- **清理规模（三档，ADR 全留裁决后）**：`safe` 删 **63**；**`standard`（推荐）删 116 / 留 137**（活跃面 180 → ≈102，含新建档案树 32；`docs/` 体积 4.74 MiB → ≤1.5 MiB）；`aggressive` 删 **152 / 留 101**。**ADR-0001…0034 全留**（档案树决策链与门禁 required_files 依据）；需先抽结论 **88 条**，门禁配置同 PR 受审变更 **15 条**。逐条候选与安全性见 [doc_cleanup/20261121/](../infra/doc_cleanup/20261121/README.md)。
- **执行顺序**：Phase 0 治理修订（**前置**：新增 ADR-0035 文档生命周期与退役政策 + `AGENT.md` §9.4 例外 + 台账"退役"动作 + 门禁配置预改）→ Phase 1 保护性快照（`git tag pre-doc-purge-20261121` + `git bundle` + docs tar + 恢复演练）→ Phase 2 档案树落成 → Phase 3 D1/D2/D3 三批删除（每批独立 PR，门禁全绿）→ Phase 4 索引/门禁收敛（`docs/README` 收为 4 入口短索引 + G5）→ Phase 5 维护机制启动。
- **安全机制**：删除前必须完成"结论抽取 → 档案条目评审 → tag/bundle 恢复演练"；52 条门禁钉死路径中，D1/D2 不碰、D3 才同 PR 改 `docs_consistency_config.json`/`g_v_map.yaml` 并重渲染 G–V 文档；任一阶段可 `git reset --hard <tag>` 回滚。
- **执行状态（本次）**：**未删除/未移动任何既有文件**；仅新增本方案与配套材料，并在 `docs/README.md` 登记。**Phase 0 治理修订与 C1–C8 八项裁决待所有者签认**。

## 2026-11-21 增量登记：开发文档规范化归档方案 v2.0 + 全量文档审计

- **新增** [PES2TS 开发文档规范化归档方案 v2.0](../infra/PES2TS_开发文档规范化归档方案_v2_20261121.md)（**Active-Proposed；规范性方案**）。定位：面向**全部开发文档**（253 条记录）的分类法 + 状态机 + 命名/元数据/目录规范 + 归档判定与处置映射 + 分批执行手册 + 索引三件套与 **G5 门禁规格**。**扩展并部分取代** [仓库归档与清理方案 v1](../infra/PES2TS_仓库归档与清理方案_v1_20261120.md) 的"文档"部分（其 §3-B1/B3、§4-P2/P3）；不取代其脚本/缓存/推送 checklist 部分；服从 `docs/archive/README.md`、`docs/superseded/README.md`、`AGENT.md` §9、宪法 §0/§12/§14。
- **全量审计证据目录** `docs/infra/doc_audit/20261121/`（**Evidence-ReadOnly**）：全量清单 `doc_inventory.csv`（**审计启动时点快照**：253 条 / 4.97 MB / 55,452 行；249 已跟踪 + 本轮新增 4 条未跟踪；审计目录自身后续新增的 7 份证据 md 按证据目录规则管理、不纳入处置映射，见方案 §3.1 口径声明）、处置映射 `DISPOSITION.csv`、现行约束基线 `GOVERNANCE_CONSTRAINTS.md`（30 条规则 G-xx、52 条硬钉死路径、12 项冲突 C-01…C-12、22 条禁止破坏项 D-01…D-22）、异常清单 `ANOMALIES.md`（32 条精编：P0 2 / P1 10 / P2 20；机械候选 60 条见 `anomalies.csv`）、家族清单 `FAMILIES.md`（21 家族/53 成员）、分类桶 `classification_mapping.csv`（253 条全覆盖）、处置建议 `RECOMMENDATIONS.md`（可立即归位 0 / 加横幅 7 / 需裁决 19）、迁移批次手册 `BATCH_PLAN.md`、独立复核 `VERIFICATION_REPORT.md`；审计脚本 `collect_inventory.py` / `anomaly_scan.py` / `families_scan.py` / `make_classification.py` / `build_disposition.py` / `validate_mapping.py` 可复跑（口径见该目录 `README.md`）。
- **体检结论（2026-11-21 实测）**：`docs/**/*.md` **216** 份（活跃 180 / archive 36）；顶部有状态块 **167/216**（活跃面 42 份缺失）；状态取值归一化后 **17 个归并桶 / 40+ 原始值**（官方图例仅 5 值）；状态头书写格式 **5 变体**；索引覆盖：`docs/README.md` 133 / 台账 100 / **双缺 40**（reports 19、agent_runs 12、plans 4、superseded 4、infra 1）；版本家族 **21 组 / 53 成员**（6 组需所有者裁决）；门禁钉死 **52 条**（31 docs + 8 根 md + 13 非文档；按 historical 17 / required_files 27 / root_scope 9 / g_v_map 43 条引用去重合并计；另 1 条软登记 `R3_RESULT_SUMMARY.md`）。
- **根因判断**：不是"文档太多"，而是**状态未成为契约**——宪法 §12.4 要求的状态头/单权威/索引校验**从未进入 CI**（`ci.yml` 仅 G–V map、链接、registry、pytest），故 12 项冲突在 `docs_consistency --strict` CLEAN 基线下长期并存（C-09）。方案给出 G5 门禁规格与 M4a/M4b 两步接入计划。
- **执行状态（本次）**：**未移动/删除任何既有文件、未改门禁配置、未改 `docs/reports/**`、未改 `g_v_map.yaml` 与冻结件**。B0 中"本方案登记索引 + 台账 + 审计证据落盘"已完成；B0-5~B0-13、B1′、B2 待所有者批准；状态矛盾与治理选择列入方案 §14（12 个议题）与 `BATCH_PLAN.md` §5（19 条文档级裁决）待裁决。
- **门禁结果**：见 `docs/infra/doc_audit/20261121/baseline_gate_outputs.txt` 与 `VERIFICATION_REPORT.md`（新增本方案与审计目录后复跑 4 门；`scanned`/`checked` 数量增加属预期，violation/error 必须为 0，warning 不高于基线 172）。

## 2026-11-20 增量登记：划分名单发布（修复"仓库不含反应名单"）

- **触发**：队友复刻时发现仓库里没有任何反应 ID 名单（此前只有**计数型** manifest）。核实属实：`data/manifests/split_manifest.json` 仅 8.4 KB（counts/audit，无 id 列表），真正的名单全在 `outputs/**`（整目录 gitignored）与 WSL。
- **已发布（逐字节副本，随库入库）**——共 **15.2 MB**，索引 [`data/manifests/split_registry_v1.json`](../../data/manifests/split_registry_v1.json)（含每份的 sha256 / 计数 / 来源路径 / 再生成命令）：

  | 文件 | 大小 | 内容 | sha256 前缀 |
  |---|---:|---|---|
  | `data/manifests/split_ids_g0_v1.csv` | 4.16 MB | L0 官方 `reaction_id,split`，199,168 行（train 159,355 / valid 19,904 / test 19,909） | `07bdbedc…` |
  | `data/manifests/pesn_irc_split_ids_v1.json` | 2.90 MB | L1 `pesn_irc_split_v1`：train_fit 121,363 / train_dev 15,161 / train_calibration 15,159 + family_holdout 9,573 | `802f6243…` |
  | `data/manifests/v53mp_cohort_20k_ids_v1.json` | 1.32 MB | 20K 建库 cohort：pool 26,000 / dev 600 / confirm 2,000 | `83e72e9a…` |
  | `data/manifests/v53mp_cohort_50k_ids_v1.json` | 3.11 MB | 50K 建库 cohort：pool 65,000 / dev 600 / confirm 2,000 | `b65fa4c9…` |
  | `data/manifests/v53mp_split_50k_ids_v1.json` | 3.72 MB | `v53mp_split_v1`：pool tiers 2k/5k/20k/50k、dev 589、confirm 2,000、`curve_folds` 66,195 | `c0d2cb2a…` |

- **链条校验（可机械复核）**：两个 cohort 的 `parent_split_sha256` 与 50K manifest 的 `parents.g3p1_split.sha256` **均等于 L1 的 `802f6243…`**；50K manifest 另记录 `pool_qualified 60,073 / pool_frozen 50,000 / pool_overflow 15,000`。
- **封存纪律不变**：confirm 只发布 **id 列表**（manifest 自身 `rules` 即如此规定），从未建表/读取，因此**不构成解封**；文档 §4 仍禁止据此建表或评估。
- **策略更新**：[data/README.md](../../data/README.md) 把 `data/manifests/*ids*` 登记为**明确例外**（超 1 MB 目标是有意的：该划分无法从仓库内任何其它文件重建），并规定"只做逐字节副本、改动须同 commit 更新 registry 的 SHA"。
- **仍未入库**：六表本体（WSL `/pes2ts_data/v53mp_50k_data`，`du -sh` 实测 **128 GB**）与 dev pack/idx；仍需按划分文档 §6.5 清单内部传输。
- **文档同步**：[划分与数据来源方案](PES2TS_训练测试集划分标准_v1_20261120.md) 升 **v1.1**（§1/§6.4/§6.4b/§8-2/§9/§10 改判）、`docs/README.md` 条目更新。

## 2026-11-20 增量登记：CI 红灯修复（G–V map 外部路径）+ MIT LICENSE

- **修 CI 既有红灯**（自 2026-10-31 起 `master` 每次 run 都失败，本次推送实测同样在第 5 步 `G–V map check` 挂）：根因是 `config/registry/g_v_map.yaml` 中 `V5.4.1/V5.4.2.data_manifest` 记录的是 WSL 绝对路径 `/pes2ts_data/v53mp_50k_data/split_manifest_v53mp.json`，而 `pes2ts_core/gv_registry.py` 对所有 `config/data_manifest/evidence` 一律要求 `(root / value).exists()`，该路径在 Windows 与 GitHub ubuntu runner 上都不存在。
- **修复（选型经仓库所有者确认）**：`gv_registry.py` 新增 `_is_external_path()`——**仓库外**（POSIX 绝对、Windows 盘符/UNC、或 resolve 后逃出 repo）路径只作 provenance 记录、**不强制存在**；**仓库内相对路径仍严格校验**（缺失照样 `GVMapError`）。`validate_gv_map` docstring 同步说明。
- **测试同步**：`tests/test_gv_registry.py` 中 V5.4.1 的断言由"data_manifest 必须是库内文件"改为"evidence 必须在库内、data_manifest 可为外部位置"；新增 `test_external_data_manifest_is_recorded_but_not_required` 与 `test_missing_relative_data_manifest_still_raises` 两例（防止把宽松扩散到相对路径）。
- **验证**：`python infra/governance/render_gv_map.py --check` → **exit 0**（"G–V mapping doc is current"）；`pytest -q tests/test_gv_registry.py tests/test_config_env.py` → **26 passed**（修复前为 4 failed / 20 passed）。**未改 `g_v_map.yaml` 的任何数值/状态**，V5.4.1/V5.4.2 的 provenance 字符串原样保留。
- **LICENSE**：新增根 `LICENSE`（**MIT**，Copyright (c) 2026 PengYangchao0808），根 `README.md` 末尾加 `## License` 段指向该文件。此前仓库**无任何许可文件**，公开仓库下等于"保留所有权利"。
- 边界：本次只改 `gv_registry.py` 的路径判定 + 一个测试文件 + LICENSE/README 两处文档；未触碰 split 数据、冻结件、`docs/reports/**`、预注册配置与门禁名单。

## 2026-11-20 增量登记：归档执行（docs/superseded 建立 + 4 份已取代文档迁入 + 5 个零引用脚本归档）

- 新建 **`docs/superseded/`**（含 [README](../superseded/README.md)）：明确定位为"**已取代文档存放区**"，与 `docs/archive/`（版本快照，禁止搬入过时文档）严格区分；收录规则、命名、三件套动作（修链接 / 本目录索引 / 台账登记）写在该 README。
- **迁入 4 份**（均为**自身顶部已声明 Superseded**、且全库 0 引用）：`单端点IRC生成控制器_产品设计_v1`、`_v2`（取代者=产品设计 v3）、`V5.1-R3_端点对称特征与损失重训方案_v1`、`_v2`（取代者=R3 v3）。正文未改，仅把同目录 v3 链接改为 `../plans/…`，保证 `check_docs_links.py` 仍 0 error。
- **未迁入**：`V5.1-R3_数据库特征损失三位一体修复方案_v1`（仍登记为 Proposed 执行细化，自身未声明取代 → 留 `docs/plans/`）；`V5-V7 v2.0`、`PES-N v1.2`、`V5.0-V5.2 冲刺`、`V5.1-R2`、`30h R3` 五份（在 `docs_consistency` 的 `historical` 名单，移动即断门禁 → 留原地）。
- **脚本归档**：`aggregate_v41_matrix`、`compare_a45_vs_a50`、`freeze_smoke_selection_v2`、`project_direct_amax`、`summarize_direct_prep` 5 个**零引用** V4 脚本 `git mv` 到 `archive/v4/v4/`（该目录 .py 由 16 → 21）；`archive/v5x_scripts/README_scripts_convention.md` 目录表同步。**保留在根**的 V4 脚本（如 `run_v42_campaign`、`eval_v42_protocols`、`freeze_v42_splits`、`diagnose_v41_*`）因被 `tests/legacy/pesn/test_v41_diagnostics.py` 等测试引用，**不动**。
- **本地缓存**：`.pytest_cache`、`.ruff_cache`、`scripts/__pycache__` 已清理（均不入库）；`.slim/` 属本地工具目录，保留。
- **门禁结果**：`check_docs_links.py` = **0 error / 173 warning（182 docs）**；`docs_consistency.py --strict` = **CLEAN**；`render_gv_map.py --check` 失败于**既有环境问题**（`campaigns.V5.4.2.data_manifest` 指向 WSL 路径 `/pes2ts_data/v53mp_50k_data/split_manifest_v53mp.json`，本机不存在；与本次改动无关）。
- 边界：**未删除任何证据**、未改 `docs/reports/**`、未改 `docs_consistency_config.json`、未改 `g_v_map.yaml`、未触碰冻结件与 checkpoint。

## 2026-11-20 增量登记：仓库归档与清理方案（推 GitHub 前；操作性，非规范）

- 新增 [PES2TS 仓库归档与清理方案 v1](../infra/PES2TS_仓库归档与清理方案_v1_20261120.md)（**Operational，非规范**；落位 `docs/infra/`，与 `wsl_memory_governance.md` 同区）：静态体检 + A/B/C 三档清单 + P0–P5 五步执行与回滚 + 推送前 10 项 checklist + 风险表 + 5 项待人工确认。
- **体检结论**：`data/`（12.15 GB）与 `outputs/`（GB 级，含 `g2t_campaign_*` ≈1.3 GB）已被 `.gitignore` 挡住，入库面的真实体积在 `docs/`+`scripts/`+`config/`；`.gitattributes` 已存在；**`LICENSE` 缺失**；远端为 SSH 形式 `git@github.com:PengYangchao0808/PES2TS.git`，本地两条分支 `master` / `sync/20261018`；CI（`.github/workflows/ci.yml`）在 PR 与 push(master) 上跑 `render_gv_map --check` + `check_docs_links.py` + registry tests + 两档 pytest。
- **A 档（清本地，不进历史）**：`__pycache__`（scripts 下约 30 个 `.pyc`）、`.pytest_cache/.ruff_cache/.mypy_cache`、`.omo/.slim/.*-check-*/.review_tmp_*`、`scripts/local/**`；`data|outputs|ground_truth` 保留本地不动。
- **B 档（只移不删）**：①`docs/plans` 5 份多版本残留（单端点 IRC 产品设计 v1/v2、V5.1-R3 端点对称 v1/v2、V5.1-R3 三位一体 v1）→ 新建 `docs/superseded/`（**不得**放入 `docs/archive/`，后者是版本快照且明文禁止当墓地）；②`scripts/` 根约 18 个 V4 一次性脚本 → `archive/v4/v4/`；③根目录 7 份战役 memo → 推荐**折中**：不移动，只在 `docs/agent_runs/README.md` 加索引（因其 5 份在 `historical`、7 份在 `root_scope`，移动须同 PR 改门禁配置）。
- **C 档（不动）**：`docs/reports/**`（只读证据）、`docs/archive/**`、`docs/contracts/**`、`docs/design/decisions/ADR-*`、`config/**`、`tests/**`、`examples/**`、`docs/agent_runs/state/gates/*.json`（门禁证据，非垃圾）、根 `README.md`/`AGENT.md`/`.gitignore`/`.gitattributes`/`requirements.txt`/`bin/`/`pes2ts_core/`。
- **门禁数字（写入本方案，便于复核）**：`docs_consistency_config.json` 的 `historical` = **17 条**（其中 plans 5 条、contracts 4 条、ADR 3 条、根 memo 5 条）、`required_files` = **27 条**；`docs/agent_runs/` 在 `token_exempt_prefixes` 内（已被承认为运营记录）。
- **边界**：本方案**未执行任何删除或移动**，未改 `.gitignore`、未改门禁配置、未触碰冻结件与报告；执行与复核由仓库所有者按 P0–P5 分批完成。

## 2026-11-20 增量登记：训练/测试集划分与数据来源方案（合并版，说明性汇总，非规范）

- 新增 [PES2TS 训练测试集划分与数据来源方案 v1（合并版）](PES2TS_训练测试集划分标准_v1_20261120.md)（**Descriptive，非规范**）：一份文档覆盖"怎么划分"与"数据从哪来"，供队友同步与下载。
- **划分链（L0–L4）**：L0 G0 官方 split（train 159,355 / valid 19,904 / test 19,909，`leak_status=clean`、`max_similarity=0.8571`）→ L1 `pesn_irc_split_v1`（train_fit 121,363 / train_dev 15,161 / train_calibration 15,159 + family_holdout 9,573 + 冲突隔离 2）→ L2 V5 冲刺 fit50 5 折（fold 3/4 封存，历史）→ L3 战役 cohort + `split_manifest_v53mp.json`（`v53mp_split_v1`：pool 50,000 嵌套 tier 2k⊂5k⊂20k⊂50k / dev 589 / confirm 2,000 仅列名 / fold=`位置%3`、confirm=4）→ L4 `v53mp_pool_split`（池内按曲线 20% inner-val，只用于选 checkpoint 与校准 `tau_end`）。
- **数据来源**：Zenodo 记录 18551029（DOI `10.5281/zenodo.18551029`，rev1，modified 2025-09-01）六文件 **12,145,874,640 B ≈ 12.15 GB**，逐文件 Zenodo MD5 + 本地 sha256 + `https://zenodo.org/api/records/18551029/files/<name>/content`；`g0 fetch` 的 `.part-<pid>` → MD5 → `os.replace` 语义、幂等跳过、全通过才写 `source_manifest.json`、任一不符退出码 3；`GFN2_xTB.h5`（~21 GB）刻意跳过（G2 本地重算）；`g0 quarantine` 把 2 个真值 HDF5 搬入 `data/ground_truth/sources/`、提取 `ts.parquet`/`irc_index.parquet`、IRC 帧永不复制。
- **同步可用性（本文件新增的判断）**：`outputs/**` 整体 gitignored，`data/` 仅入库 `manifests/*.json`（含 `v5/*.json`）——因此 **L1 `pesn_irc_split.json`、L3 cohort、`split_manifest_v53mp.json`、sidecar 全是本地资产**，队友只能"重生成 + 对数字"或"向持有者索取"（manifest 仅约 1.4 MB，实测 1,466,480 B，`sha256 142af7c1…`）；50K 六表无发布渠道。文中给出**可获得性矩阵**、传大表的最小可复现集合（六表 + split manifest + `curve_family.csv` + `data_manifest.json` + sidecars + dev pack，不含 confirm）、sidecar 校验格式、环境与**从零复现 12 步**。
- **待对齐缺口（9 项）**：无规范位（升格须走 ADR）、划分真身几乎不入库（建议指定内部制品位）、split manifest 三代命名、fold 跨代读法、父 valid/test 与 family_holdout 最终评测协议未冻结、计数口径澄清（151,683 为父 train 子集；差值 7,672 落在 holdout/exposure/冲突隔离；`family_holdout 9,573` 来自全库分组抽样，不可与三子集相加）、dev 候选 600→建库 589 差额无逐条原因、50K 六表无渠道且体积未登记（应补 `du -sh`）、dev pack 双身份（`4d84b611…` / `4f6c1e95…`）。
- **边界**：本轮只新增说明文档并登记索引；**未改动任何冻结件（split manifest / cohort / 六表 / checkpoint）、未下载数据、未训练、未读 dev/confirm、QC=0**；本文件不产生规范效力，规范冲突仍以[宪法](../PES2TS_开发宪法_v1.md)为准。

## 2026-11-06 增量登记：V5.4.3 全阶段执行完毕（Executed-Frozen；双轨冠军确证）

- 新增执行报告 [PES2TS_V543_双Decoder_50K_实施与训练报告_20261106](../reports/PES2TS_V543_双Decoder_50K_实施与训练报告_20261106.md)：WP0–WP9 全部完成；18-run 矩阵（682,200 updates）全部 done；H3 双轨确证（M1 move_rmse +4.77%、P3 process_auprc +0.283/process_q +0.351，Holm 后 p=0.0001 级）；T7 dev 一次性访问已使用并封存（ledger 恰 1 行）；QC=0、confirm 全程未读、docs 门与 gv-map 门 CLEAN、终版 bundle 208 文件 verify ok。
- 状态变化：主方案与 WP 清单保持 `Frozen-Preregistered v1.0`（按预注册执行完毕，不改文）；ADR-0034 保持 Proposed（v1.1 补记在册）。
- 代码与产物：`pes2ts_core/pesn/models/v543/`、`offline/{training,data,evaluation}/v543_*.py`、`archive/v5x_scripts/agent_ops/v543_*.py`、配套测试全部落地；训练产物位于 `outputs/pesn/v543_dual_decoder_50k/`（gitignored）与 repo 根 `audit/dev_rollout_access_ledger.jsonl`（dev 一次性账本，随库提交）。

## 2026-11-02 增量登记：V5.4.3 WP0 治理落地与预注册签认（ADR-0034；方案转 Frozen-Preregistered）

- 新增 [ADR-0034 V5.4.3 双 Decoder 基准与 DecoderContextV1](../design/decisions/ADR-0034-V5.4.3-双Decoder与DecoderContextV1.md)（**Proposed**；D1–D8 已签认，2026-11-02）：按主方案附录 D 的 10 节目录成文——背景与问题（V542 交接、A0 留任、Decoder 问题）/ 决策（固定 Encoder + 参数自由 Bridge + 两 Track 独立残差；五组件与唯一数据流；五条冻结边界；零残差初始化；Controller 非学习语义；F1–F8 八处修正；Decoder Registry 协议）/ 数据合同（`DecoderContextV1` 字段/单位/对称性/形状约束、`MoveContextV1`/`ProcessContextV1` 强制互斥、`key_v` 8 通道、`pair_s` 48 维、key-key 邻接 `Ek ≤ 2·(P + 4K)` 与 token 布局、禁读清单与运行时审计、缓存键、A0 零残差 parity 等式）/ 训练合同（M0–M5、P0–P5、P4-C 注册表与参数匹配 36K ±5% = 34,200–37,800、单候选硬上限 40,000、整模 129,619/带内最大 133,219/硬上限 150,000；37,900 flat + 400 warmup、LR 3e-4、AdamW、wd 1e-4、clip 1.0、fp32、batch 8×4=32、`v541_curve_stratified_v1`、每 100 updates 验证、inner-val cap 8,192、seeds 17/29/43；`L_M = L_atom + 0.5L_pair + 0.02L_cos`、`L_P = 0.5L_ranking + 0.5L_q + 0.012385049119773344L_endpoint`、独立 `process_frame_mask`；梯度隔离；S0-A/B/C → S1 → S2）/ 评估合同（新指标表、`fixed_coverage_direction@3` 正式定义、H0–H3、统计合同 10,000 draws + Holm + `(1+#{…})/10001` p 值、q 有效性规则、dev 一次性与 confirm 永封）/ 预注册与治理（D1–D8 全部签认 + 三条运行授权、18-run 矩阵 7+7+≤4 = 682,200 updates、seed 策略与 screen score、资源边界与熔断）/ 与 V542/V541/合同的关系（不改旧文件、复用 `load_a0_strict`、禁 `strict=False`）/ 不能声称的结论 / R1–R10 风险与回退 / 变更记录。
- **D1–D8 签认**：签认人 = 仓库所有者（经 DSH 编排会话明确指令），日期 2026-11-02，建议值**全部采用**（F1–F8 全接受、新 fixed-coverage、q MAE/ordering 为主、36K ±5%、MOVE 损失沿用 V542、37,900 flat + 400 warmup、18-run + 两 seed 筛选 + 三 seed 终审、T7 仅 dev 一次性 + confirm 永封）。
- **三条运行授权（2026-11-02）**：① 自主连续推进——WP3 go/no-go 等治理门由编排 agent 内部核验后自主通过，重大异常或需签认事项暂停上报；② 正式训练 smoke 先行——每条 Track 短程 smoke 通过后直接排队启动正式 run；③ confirm 永封、QC=0、dev 仅 T7 一次性访问、`strict=False` 禁用、禁 `torch.compile`。
- **状态变化**：主方案 [PES2TS_V5.4.3_双Decoder_50K_全面开发与训练方案_v1.0](PES2TS_V5.4.3_双Decoder_50K_全面开发与训练方案_v1.0_20261102.md) 与 [WP 执行清单 v1.0](PES2TS_V5.4.3_WP执行清单_v1.0_20261102.md) 均由 `Active-Proposed v1.0` 转 **`Frozen-Preregistered v1.0`**；主方案头部新增签认记录行，WP 清单 §0 的 D1–D8 勾选框全部勾选并填写签认人/日期（签认人：仓库所有者 / DSH 编排会话；日期：2026-11-02）。
- **registry 与配置**：按本台账 2026-11-02 条既定规则（「registry 暂不新增 `V5.4.3`，WP0 签认后才登记」）——签认已完成，`config/registry/g_v_map.yaml` 的 `V5.4.3` 条目（status `proposed`）、`archive/v5x_configs/campaigns/pes2ts_v543_dual_decoder_50k.yaml` 与 `archive/v5x_scripts/agent_ops/v543_config_schema.py` 由**并行 lane 创建**，本 lane 只登记指向、不落地代码/配置。
- 边界：本 lane 只改 docs 五处（ADR-0034 新建、主方案状态行、WP 清单签认栏、本台账、`docs/README.md`）；未创建代码文件，未改 `config/`、`scripts/`、`tests/`、`pes2ts_core/`；未启动训练/QC、未读 dev/confirm、`new_QC_calls=0`、`confirm_read=false`；V542/V541 冻结件与 `outputs/` 历史未动；不宣称训练完成或任何候选科学收益。

## 2026-11-02 增量登记：V5.4.3 双 Decoder 50K 全面方案（Active-Proposed；未执行）

- 新增主方案 [PES2TS_V5.4.3_双Decoder_50K_全面开发与训练方案_v1.0_20261102](PES2TS_V5.4.3_双Decoder_50K_全面开发与训练方案_v1.0_20261102.md)：固定 A0 Encoder + 参数自由 `DecoderContextV1` + MOVE/PROCESS 两 Track 独立残差；首轮 7 候选（M1–M3、P1–P4），M4 Flow 条件激活、M5 Diffusion/P5 GraphGRU 默认关闭；18-run 上限（7+7+≤4）、37,900 flat + 400 warmup、同 Track 36K ±5% 参数匹配、总模型硬上限 150K。
- 方案对用户提案 v2.0 做 8 处修正（F1–F8）：`q0_raw` 用 `fc2` hook；`pair_index/pair_edit` 监督隔离并采用规范序；新增独立 `fixed_coverage_direction@3`；PROCESS `frame_mask` 覆盖 terminal 行；补 `key_edge_index`/`token` 合同；basis 覆盖率加条件数/有效秩/留一；`q_corr` 降为诊断；MOVE 损失沿用 V542 实际配方（不含 strong/dead）。
- 新增执行清单 [PES2TS_V5.4.3_WP执行清单_v1.0_20261102](PES2TS_V5.4.3_WP执行清单_v1.0_20261102.md)：D1–D8 签认、WP0–WP9、18-run 追踪、H0–H3 门、冻结与交付清单。
- 状态与边界：`Active-Proposed`；未改代码、未启动训练、未读 dev/confirm、`new_QC_calls=0`；registry 暂不新增 `V5.4.3`（WP0 签认后才登记）；V542/V541 冻结件未动。
- 下一步：D1–D8 签认 → WP0（ADR-0034 + campaign YAML + validator）→ WP1 三 seed parity。

## 2026-10-31 增量登记：V5.4.2 WP7 冻结与执行结论（`no_backbone_winner`；A0 留任）

- 执行链：T0 `V542_A0_S17/S29/S43`（0.6806/0.6666/0.6841）→ `V542-A0-sanity-band` **pass** → T1 `A1/A2/A3 S17`（0.6924/0.3275/0.6476；`A4` 按 WP4 binding `gate_skipped`）→ seed17 screen top2=[A2,A3]（A1 未入选）→ T3 `A2/A3 S29/S43`（0.3213/0.3209、0.6506/0.6713；A1 not-selected、A4 binding、A5 supplement parent-gate unmet）→ T2 `A5_S17`（0.7079，按冻结激活条件）。N_core=17。
- 判定：`H2` 逐 seed 对照 matched A0 与 R3 —— A2_S43、A3_S43 触发 `matched_a0.sign_abs_drop` 与 `matched_a0.fixed_coverage_direction_rel_degradation`（A0_S17 对 R3 的 dead-fraction 微超仅基线漂移）；因此 `H3 eligible=[]`（A1/A5 three_seeds_incomplete、A2/A3 per_seed_h2_breach、A4 diagnostic-eliminated），`final_selection` 走 `zero_h3_qualified_candidates_a0_retained_no_backbone_winner`——**A0 留任，不写成「A0 胜出」**，且不与 V541 E0 比较。
- 激活/删失：A5 supplement `gate_skipped(a5_supplement_parent_gate_unmet, a5_seed17_screen_pass=false)`；A1-C `gate_skipped(a1_not_in_top2_and_not_selected)`；A5-C `gate_skipped(a5_not_selected_backbone)`；A4 全程 `gate_skipped(diag_best_inner_val_drop_lt_5pct_vs_initial)`。
- 冻结件：新报告 `docs/reports/PES2TS_V542_Backbone_50K_实施与训练报告_20261031.md`（Executed-Frozen，含全部预注册指标、失败与删失、成本、负结果措辞、V5.4.3 交接）；registry `V5.4.2` status `proposed → executed`、`plan_revision 2026-10-30.3`、`evidence` 指向报告；G–V 文档重渲染。
- 边界：confirm 未读（`confirm_read=false`）、`new_QC_calls=0`、`sealed_authorized=false`、单路、`swap=0`、`oom_kill_max=0`；dev 未访问；旧 V5.4/V5.4.1 条目与 `outputs/` 历史未改；无生产 No-Move/verified-TS/部署声明。


## 2026-10-30 增量登记：V5.4.2 WP4 diagnostic ruling 收口（ADR-0033 v1.3.3；minimal path，阈值/预算数值不变）

- 背景：Oracle WP4 评审（`.slim/deepwork/v542-backbone-20261029/oracle-wp4-diagnostic.md`，绑定 HEAD `3acecc4` 证据）裁定 seed17 diagnostic 2,000 六行处置：**A0 是 matched 同剂量对照、不是候选学习筛对象**（harness「A0 included」为相对冻结 run matrix 的实现越权）；**A4 在冻结规则下 3.849742% < 5.0% = binding 淘汰**；5% 阈值与 comparator 冻结不变（改值即 post-hoc）。minimal path：只修 A0 control 角色 + 记录 A4 binding + 声明 initialization-proxy 混杂为设计局限，不重跑、不改阈值/预算/run 矩阵。
- **protocol amendment**：`outputs/pesn/v542_backbone_50k/plan/protocol_amendment_wp4_diagnostic.json`（`protocol_amendment_id=V542_WP4_DIAG_20261030`；**config SHA `a414edd0fa77…` → `6294a986c9cf…`**；`thresholds_changed=false`、`budget_values_changed=false`、`diagnostic_screen_rule_changed=false`、`a4_gate_skipped=true`、`a0_control_correction=true`；`signed_by=main_session_owner`、`signed_at=2026-10-30`；canonical `record_sha256` = identity `canonical_bytes` 配方）。config 本身不引用 record 路径（validator spec 无此要求）。
- **更正诊断报告（append-only）**：`outputs/pesn/v542_backbone_50k/diagnostics/diagnostic_report.v2.jsonl`（逐行 `supersedes_sha256` = 对应 v1 行原始字节（LF 除外）的 SHA-256 + `protocol_amendment_id`；A0 = `control_not_screened`/`a0_matched_control_not_screened`/`screen_role=control`/`screen_applied=false`/`failing_screens=[]`/learning-screen 数值仅 informational/`next_stage=T0_formal_mandatory`；A4 = `eliminated`/`gate_skipped`/`diag_best_inner_val_drop_lt_5pct_vs_initial`/`failing_screens=["best_inner_val_total_loss_drop"]`/`next_stage=none`；A1/A2/A3/A5 = `advance_full_dose`，next_stage T1/T1/T1/T2_conditional；六行 `run_outcome=done`、`rank_excluded=true`、`scientific_result=false`）+ `diagnostic_report_current.json`（命名 v1/v2 SHA 与 amendment id）。**不可变 v1 `diagnostic_report.jsonl` 与 per-run `run_records.jsonl`/`metrics.json` 逐字节未动**（`outputs/*` 在 .gitignore 内，`git status` 不显示；以 SHA-256 核验）。
- **config（additive）**：`diagnostic:` 增 `screen_subjects=[A1..A5]`/`a0_role=matched_dose_reference`/`a0_screen_role=control`/`a0_disposition=control_not_screened`/`a0_reason_code=a0_matched_control_not_screened`/`screen_applies_to_a0=false`/`control_validity_screens`/`disposition_vocabulary=[advance_full_dose, eliminated, control_not_screened]`/`disposition_note`；`thresholds.diagnostic_loss_drop_min_pct` 保持 5.0、28 签认阈值、budget 表、elimination_rules、26-run 矩阵全部未动。
- **validator**：新增 `diagnostic_disposition` check（**prereg checks 27 → 28**；**typed codes 保持 22** —— 复用 `V542_RUN_MATRIX`）：精确断言 screen_subjects（A0 出现即拒）、a0_role/a0_screen_role/a0_disposition/a0_reason_code、`screen_applies_to_a0` 严格布尔 false（`"false"`/`0` near-miss 拒绝）、control_validity_screens、disposition_vocabulary、elimination_rules 五规则逐项、threshold 5.0（漂移 typed 拒绝）、A0 诊断行 `role=matched_dose_reference`。
- **模板**：runplan_pin 增 `wp4_diagnostic_disposition`（`diagnostic_control`：`V542_DIAG_A0_S17` → `control_not_screened`/`a0_matched_control_not_screened`/`T0_formal_mandatory`；`diagnostic_gate_skipped`：`V542_A4_S17` → `diag_best_inner_val_drop_lt_5pct_vs_initial`、`new_training=0`、S29/S43 不激活；26 run_ids 不动）；preregistration_signoff 增 `wp4_diagnostic_disposition` + amendment note（`thresholds_changed=false`/`budget_values_changed=false`/`a4_gate_skipped=true`；28 签认阈值不动）；a0_reuse_decision 增 `wp4_diagnostic_control_note`（`decision=retrain_a0_x3` 不变）。
- **文档/registry**：ADR-0033 **v1.3.3**（§2.5/§2.6 逐字裁定句 + 状态行 + 变更记录行）；plan §7 diagnostic 条追加同一句 + §8.1 T-DIAG 行注记 `A0=control_not_screened`、`A4=gate_skipped`；registry `V5.4.2` gate_note 逐字追加 WP4 句 + stale tail「budget stays null in the committed config」→「budget signed 2026-10-30 from the same-env 40+40 profile (values unchanged by this ruling)」；`plan_revision: 2026-10-30.2`（`plan_revision_note` 前缀记录 amendment；G–V 生成文档重渲染，仅 plan_revision 行变化）；README 增 WP4 ruling bullet；`docs_consistency_config.json` 增 required tokens（ADR/plan/config/三模板：`control_not_screened`/`a0_matched_control_not_screened`/`screen_subjects`/`disposition_vocabulary`/`diagnostic_control`/`diagnostic_gate_skipped`/`wp4_diagnostic_disposition`/`wp4_diagnostic_control_note`/`thresholds_changed` 等）。
- **测试**：`tests/legacy/agent_ops/test_v542_config_schema.py` 新增 22 例（冻结字段正例；A0 `eliminated` 企图/`screen_applies_to_a0` 漂移与 near-miss/screen_subjects 漂移/reason code/vocabulary/elimination_rules/阈值 5.0→3.0 typed 拒绝；A0 行 control role；v2 报告 A0 control-not-screened 与 A4 gate_skipped 路径（3.849742% < 5.0）；A1/A2/A3/A5 advance 不变；v1 不可变 + 逐行 supersedes SHA；current.json 双 SHA；amendment 字段 + canonical digest；三模板镜像 + 26 run ids/28 阈值不动）；`tests/test_gv_registry.py` 1 例断言更新（`plan_revision == 2026-10-30.2`）。**schema tests 583 → 605，+20 registry = 625 total**。
- 验证：`v542_config_schema.py` prereg checks=**28** 绿（t1_blocked 保持 2 条 record instance 缺席）；`--formal` typed-block **`V542_RECORD_MISSING`**（不变）；`pytest tests/legacy/agent_ops/test_v542_config_schema.py tests/test_gv_registry.py -q` = **625 passed**；`docs_consistency.py --strict` CLEAN；`render_gv_map.py --check` current；`git diff --check` clean。
- 边界：未动 `pes2ts_core/**`、`archive/v5x_scripts/agent_ops/v542_campaign.py`、`v542_identity.py`、`tests/legacy/pesn/**`；未动阈值/预算数值/26-run 矩阵/不可变 v1 诊断报告与 run 记录；无训练、无 GPU、无 QC；confirm/sealed 恒 false；未 commit。

## 2026-10-30 增量登记：V5.4.2 WP4 预算签认（同环境 40+40 profile）

- 背景：WP3 提交（dbae3f4）后按 gate-3 A4 纪律执行同环境 profile（cuda，40 W0 + 40 W1，20 update 预热剔除）。A0–A5 主表与 A1-C/A5-C conditional 两轮共 8 行写入 `outputs/pesn/v542_backbone_50k/profile/profile_report.jsonl`；`rank_excluded=true`、`scientific_result=false`。
- 实测 core-seconds（80 update window）：A0 1.919 / A1 1.953 / A2 2.041 / A3 1.840 / A4 1.896 / A5 1.763 / A1-C 1.337 / A5-C 1.303；相对 A0 的 core 比 1.018 / 1.064 / 0.959 / 0.988 / 0.919 / 0.697 / 0.679 —— 全部 ≤ `max_core_time_ratio=2.0`，无候选触发 `gate_skipped_cost_ratio_exceeds_2`。
- config `budget.per_candidate_core_time` 回填实测值（覆盖全部 8 个 backbone，含两个 full-dose 诊断变体）、`per_candidate_status=signed_wp4_profile`、新增 `budget.profile_signoff`（signed_by=main_session_owner、signed_at=2026-10-30、device=cuda、窗口、cost_ratio_vs_a0、max_core_time_ratio、all_within_ratio=true、分母=V542 A0 实测）。
- 状态变化：`--formal` 的 typed-block 由 `V542_BUDGET_NULL` 转为 `V542_RECORD_MISSING`（两条 governance record 实例仍未签认，按设计在 T1 前生成）；prereg `t1_blocked` 从 3 条降为 2 条（仅 record 实例）。gate-0 A1（budget formal gate）关闭点达成（值由 profile 签认，不再有默认值/占位值）。
- 测试同步：`tests/legacy/agent_ops/test_v542_config_schema.py` 7 条断言从「committed config 预算为 null」更新为「预算已签认 + 仅 record 阻断」；null 预算路径保留在内存副本测试。603 tests 全绿（583 schema + 20 registry）。
- 边界：仅预算/文档/测试状态同步；未改接口/阈值/计数/run 矩阵；未启动 smoke/formal/QC；confirm/sealed 恒 false；`new_QC_calls=0`；单路、swap=0。

## 2026-10-30 增量登记：V5.4.2 WP3 提交（runner/identity/resume + WP4 harness）

## 2026-10-30 增量登记：V5.4.2 P3 gate-3 remediation lane R2（B2/C2 record gate 镜像+SHA 核验 + C4/A1 budget formal gate 硬化）

- 背景：Oracle gate 3 = **REVISE**（`.slim/deepwork/v542-backbone-20261029/oracle-gate3.md`）——**B2**（A5 record gate 不镜像 `config_path`/`signed_by_roles`：`config_path="archive/v5x_configs/campaigns/WRONG.yaml"` 与 `signed_by_roles={}` 均通过 `--formal`）+ **C2**（`sha_rule: sha256_of_canonical_file_bytes` 声明了但从未计算/核验 record digest）+ **C4/A1**（budget formal gate：`per_candidate_core_time=[]`/全零/全负/NaN 通过 `--formal`）。本 lane 只改 config/validator/schema-tests/templates/docs/registry gate_note，**未动** `pes2ts_core/**`、`archive/v5x_scripts/agent_ops/v542_campaign.py`、`v542_identity.py`、`tests/legacy/pesn/**`（并行车道 owns）、阈值（数值不变）、预算（保持 null）、`outputs/`；未 commit。
- **B2/C2 关闭**：`_check_governance_records` 强制两条机器核验 record 镜像冻结 config —— `config_path` = `archive/v5x_configs/campaigns/pes2ts_v542_backbone_50k.yaml`（新常量 `CAMPAIGN_CONFIG_REL`）、`campaign_id`/`gv_campaign_id`/`schema`（= 模板 schema id `pes2ts_v542_a0_reuse_decision_v1`/`pes2ts_v542_preregistration_signoff_v1`）匹配、A0 record `decision=retrain_a0_x3` + `runs` 镜像、signoff `signed_by_roles` 为精确冻结角色键集（`SIGNOFF_ROLE_KEYS` 10 键；`SIGNOFF_REQUIRED_ROLES` 绑定 statistics_owner/evaluation_signoff = `main_session_owner`、oracle_reviewer = `oracle_gate0_reviewer`；空 mapping/缺键/多键/绑定漂移/Oracle 出现任一 signatory 角色 = `V542_RECORD_MISMATCH`）、signoff thresholds 块与 config thresholds **canonical-JSON 字节相等**（逐键 `!=` 之外新增 byte-equality：4 vs 4.0 编码漂移也拒绝）。**SHA 核验（C2）**：每条 record 必填 `record_sha256`（入 `required_fields`）= sha256(canonical_bytes(实例去掉 `record_sha256` 字段))；配方**从 `pes2ts_core.pesn.models.v542.identity.canonical_bytes` 只读导入**（`_canonical_json_bytes`/`_record_canonical_sha256`，不复制配方，fail-closed on import error）；缺失 digest = `V542_RECORD_MISSING`，错误/stale digest = `V542_RECORD_MISMATCH`。**runplan_pin_record 澄清**：仍由 WP5 runner 在 runplan 冻结时核验，WP0 validator `--formal` 不读 pin 实例（validator verified_by + config records 注释 + 三模板 note 显式声明）。
- **C4/A1 关闭**：新增 `_check_budget_table` —— null/空（`null`/`{}`/`[]`）保持 `V542_BUDGET_NULL`；list/string/bool/非 mapping 表、部分键覆盖、多余候选键、每候选条目非有限正数（null/零/负/NaN/inf/bool）= 新增 typed **`V542_BUDGET_INVALID`**；prereg 不要求数值（畸形表 prereg 只记状态，formal 才 typed reject——数值检查 formal-only）。**A1 advisory 关闭**。
- **文档/模板同步**：config `governance.records` 块增 `schema`/`record_sha256` 入 required_fields + expected 镜像（config_path/campaign_id/schema）+ `signoff_roles: true` + `record_sha256_note`；`t1_start_requires_note` 与 budget 注释更新（`V542_BUDGET_INVALID` + runplan_pin WP5 runner 澄清）；a0_reuse_decision 与 preregistration_signoff 模板增 `record_sha256` 字段 + gate-3 note（canonical_bytes 配方、镜像要求）；runplan_pin 模板 note 增「WP0 validator 不读 pin 实例」澄清；signoff 模板 `t1_record_requirements` 增 config_mirror 说明；ADR-0033 **v1.3.2**（§2.4 增 `V542_BUDGET_INVALID` 行 + `V542_RECORD_MISSING`/`V542_RECORD_MISMATCH` 描述扩展 + §2.6 增 gate-3 收口 bullet + 状态行 + 变更记录行）；registry `V5.4.2` gate_note 追加 gate-3 B2/C2/C4 收口记录（`plan_revision` 保持 `2026-10-30.1`；G–V 生成文档不含 gate_note）；docs/README 增 P3 gate-3 lane R2 bullet；`docs_consistency_config.json` 增 required tokens（config：`V542_RECORD_MISMATCH`/`V542_BUDGET_INVALID`/`record_sha256`；ADR：`V542_BUDGET_INVALID`/`record_sha256`；两模板：`record_sha256`/`canonical_bytes`）。
- **测试**：`tests/legacy/agent_ops/test_v542_config_schema.py` 更新 8 例（`_write_valid_records` 产带镜像+`record_sha256` 的合法实例、`_mutate_record` 按需 re-seal、attribution budget 行改 `V542_BUDGET_INVALID`、code count 21 → 22）+ 新增 40 例（wrong config_path ×2 record、empty roles、wrong role set、wrong role binding、Oracle-as-signatory、schema drift ×2、missing/incorrect record SHA、tamper-after-signing、threshold encoding drift 4 vs 4.0、prereg blocker-not-rejection ×2、runplan_pin runner-verified、identity canonical recipe 一致、budget `[]`/`{}`/string/number/list/bool、all-null、zero/negative、NaN/inf、bool/string/null entries、partial、extra keys、bare-number accepted、prereg shape-not-required、correct table formal pass，parametrize 展开计）；**schema tests 543 → 583，+20 registry = 603 total**。
- 验证：`v542_config_schema.py` prereg checks=27 绿（t1_blocked = budget null + 两条 record instance 缺席，仅 `t1_blocked` 原因）；`--formal` typed-block `V542_BUDGET_NULL`（budget 在提交 config 中保持 null，为首道 formal 拒绝；budget 填充后 records typed-reject 由测试覆盖）；`pytest tests/legacy/agent_ops/test_v542_config_schema.py tests/test_gv_registry.py -q` = 603 passed；`docs_consistency.py --strict` CLEAN；`render_gv_map.py --check` current；`git diff --check` clean。

## 2026-10-30 增量登记：V5.4.2 P3 lane D（governance）— Oracle gate-0 A5/A2 收口（A5 T1 record gates 机器化 + A2 token-only 转 exact/structured；A1/A3 仍 open）

- 背景：Oracle gate-0 final（`.slim/deepwork/v542-backbone-20261029/oracle-gate0-final.md`）advisories **A5**（T1 record gates 未机器核验）与 **A2**（selection/statistics/H2/core-loop 仅 token-presence 检查，token-preserving 近邻可通过）+ gate-1 §2.2 复核（两条均未关闭）。本 lane 为 governance 收口：只改 config/validator/schema-tests/templates/docs/registry gate_note，**未动** `pes2ts_core/**`、`archive/v5x_scripts/agent_ops/v542_campaign.py`、`v542_identity.py`、`tests/legacy/pesn/**`（并行车道 owns）、阈值（数值不变）、预算（保持 null）、`outputs/`；未 commit。
- **A5 关闭**：`governance.authorization.t1_start_requires` 增两条 record requirement —— `a0_reuse_decision_record` + `preregistration_signoff_record`（= 9 canonical gate IDs + 3 records；record requirement 非 gate alias，registry gates 不变）；新增 `governance.records` 块冻结三条 record 的 template/instance（campaign plan 目录下）/required_fields/SHA 规则（`sha256_of_canonical_file_bytes`）。validator 新增 `governance_records` check（checks 26 → 27）：config 镜像漂移 = `V542_RECORD_MISMATCH`；机器读取 A0 决策与 preregistration signoff 两个 instance —— prereg 缺失/不可读/None/内容漂移只记 `t1_blocked` reasons（WP0 缺席为设计内，prereg 保持绿：2 条 record + budget null 共 3 条 blocker）；`--formal` typed-reject —— 缺失/不可读/必填字段 None → **`V542_RECORD_MISSING`**，内容漂移（instance decision ≠ `retrain_a0_x3`、signoff 28 阈值与 config 漂移、runs 不镜像）→ **`V542_RECORD_MISMATCH`**（新 code 2 个：19 → 21）。runplan_pin_record 保持 runner 在 WP5 runplan freeze 时核验（records 块记录其 spec + verified_by）。
- **A2 关闭**：`final_selection_rule` 增 `eligible_condition=H3_QUALIFIED_ONLY`/`single_candidate_rule_id`/`no_candidate_rule_id` 结构化字段（exact）且 eligible/single/no-candidate prose 冻结为精确串；`statistics.h3_eligible_candidates` 自由字符串改结构化块（`criteria=[completed_three_seeds, per_seed_h2_no_breach, winner_eligible]` + `a5_rule=a5_only_when_three_seeds_complete` + `excluded=[A0_matched_baseline, diagnostic_variants_A1-C_A5-C]`）；`champion_rule` 改结构化块（`requires`/`selection_ref=evaluation_contract.final_selection_rule`/`report=uncorrected_and_holm_adjusted`）；`seed17_screen_pass_predicate.h2_no_breach` prose 精确冻结 + 新增 `h2_no_breach_thresholds` 结构化数值（sign 0.01 / dead 0.01 / rmse_zero 0.02 / fixed_coverage 0.02，镜像 thresholds.*；数值未改）；`a0_migration.core_loop` 改精确枚举 `super().forward_verbatim`（`"not verbatim"` 拒绝）。Oracle 探针表（gate-0-final §1 / gate-1 §2.2）的全部 token-preserving 近邻均新增对抗性测试并 typed 拒绝。
- **文档/模板同步**：config `t1_start_requires_note` + `records` 块 + A2 结构化字段；signoff 模板增 `t1_record_requirements` 镜像 + `t1_config_ready_requires` 两条 instance 要求；a0_reuse/runplan_pin 模板 note 记录 record 身份；runplan_pin `final_selection_rule` 镜像三个结构化字段；ADR-0033 **v1.3.1**（§2.4 增两 code 行 + §2.6 授权位清单与 record-gates/A2 收口段 + 变更记录行）；registry `V5.4.2` gate_note 追加同一记录（`plan_revision` 保持 `2026-10-30.1`；G–V 生成文档不含 gate_note）；docs/README 增 P3 lane D bullet；`docs_consistency_config.json` 增 required tokens（config：`a0_reuse_decision_record`/`preregistration_signoff_record`/`H3_QUALIFIED_ONLY`/`h2_no_breach_thresholds`/`super().forward_verbatim`/`V542_RECORD_MISSING`；ADR：+`V542_RECORD_MISMATCH`；模板相应增 token）。
- **测试**：`tests/legacy/agent_ops/test_v542_config_schema.py` 更新 18 例 + 新增 29 例（records spec/prereg-blocker/formal-typed/mismatch 对抗 + A2 六类近邻 + 结构化字段冻结断言）；**schema tests 496 → 543，+20 registry = 563 total**。
- **仍 open（不变）**：gate-0 advisory **A1**（budget formal gate；关闭点 P4 formal 前，`--formal` 在 records 之前仍 typed-block `V542_BUDGET_NULL`）与 **A3**（identity/SHA canonicalization recipes）；gate-0 A5/A2 自本 lane 起关闭。
- 验证：`v542_config_schema.py` prereg checks=27 绿（t1_blocked = budget null + 两条 record instance 缺席）；`--formal` typed-block `V542_BUDGET_NULL`（A1 保持首道 formal 拒绝；budget 填充后 records typed-reject 由测试覆盖）；`pytest tests/legacy/agent_ops/test_v542_config_schema.py tests/test_gv_registry.py -q` = 563 passed；`docs_consistency.py --strict` CLEAN；`render_gv_map.py --check` current；`git diff --check` clean。

## 2026-10-30 增量登记：V5.4.2 P2 lane（governance）— Oracle gate-2 Ruling 2 W_g/GRU bias 逐候选记录（A1/A2/A3/A5 gate-0 advisories 仍 open）

- 背景：Oracle gate 2 = **REVISE**（`.slim/deepwork/v542-backbone-20261029/oracle-gate2.md`）——Ruling 2 裁定 A2/A4 与 A5/A5-C 的 `W_g` bias 差异可保留但必须显式记录；plan §5.1 旧泛写「`W_g: 5→48`，288」对 A5/A5-C 不实。本 lane 为 governance 记录：只改 config/validator/schema-tests/docs/registry gate_note，**未动** `pes2ts_core/**`、`tests/legacy/pesn/**`（实现并行车道 owns）、阈值、预算（保持 null）、`outputs/`；未 commit。
- **事实（只读核实 `a2.py`/`a4.py`/`a5.py` 与 Oracle gate-2 实测）**：A2/A4 = biased `nn.Linear(5,48)` → 288 params；A5/A5-C = `nn.Linear(5,48,bias=False)` → 240 params/cell；A5 唯一 `GRUCell(48,48)` 带 bias（14,112）；A5-C 第一 cell 同 A5（14,112）、第二 `GRUCell(48,48,bias=False)` 无 bias（13,824）。冻结总量 A2 54,896 / A4 55,840 / A5 31,584 / A5-C 53,712 = 预注册不变量，精确复现，**未改任何计数**。
- **config**：`backbone_contract.candidates` 行增 `w_g_bias`（A2/A4 `true`；A5/A5-C `false`）与 `gru_cell_bias`（A5 `[true]`；A5-C `[true, false]`），backbone_contract 级增 `w_g_gru_bias_note` 汇总；现有字段全部保留。
- **validator**（`_check_backbone_registry` 内扩展现有 `backbone_registry` check，**无新 check 名 ⇒ checks 保持 26**、typed codes 保持 19）：`w_g_bias`/`gru_cell_bias` exact-match —— 缺失 → `V542_MISSING_FIELD`；值漂移（含 `"true"`/`"True"`/`1`/`0`/`1.0` 等 token-preserving near-miss、长度/顺序错位）→ `V542_PARAM_BUDGET`；无 `W_g`/无 GRU cell 的候选（A0/A1/A1-C/A3）携带字段 → `V542_PARAM_BUDGET`。
- **文档**：plan §5.1 泛写修正为逐候选 truth（A2/A4 288 biased；A5/A5-C 240 bias-free + GRUCell 14,112/13,824 + 冻结总量不变 + warm-start 一致）；ADR-0033 **v1.3**（§2.3 记录 bullet + §2.4 `V542_PARAM_BUDGET` 描述扩至 bias 漂移 + 变更记录行）；registry `V5.4.2` gate_note 追加同一记录（`plan_revision` 保持 `2026-10-30.1`；G–V 生成文档不含 gate_note，无需重渲染）；docs/README 增 P2 lane bullet；`docs_consistency_config.json` 增 required tokens（config：`w_g_bias`/`gru_cell_bias`；ADR：`w_g_bias`/`gru_cell_bias`/`Ruling 2`；plan：`Ruling 2`/`bias=False`）。
- **测试**：`tests/legacy/agent_ops/test_v542_config_schema.py` 新增 24 例（冻结值断言 + 逐候选漂移 + token near-miss 对抗 + 缺字段 + 无 W_g/无 GRU cell 候选携带字段 + A5 单 cell/A5-C 双 cell 顺序）；**472 → 496 schema tests，+20 registry = 516 total**。
- **仍 open（不变）**：gate-0 advisories **A1**（budget formal gate；关闭点 P4 formal 前）、**A2**（token-only selection/statistics/H2/core-loop；关闭点 P3/WP6 前）、**A3**（identity/SHA recipes）、**A5**（T1 record gates）——本 lane 不关闭任何一条；gate-2 BLOCKER B1/B2、conditions C1/C3/C4 与 gate-2 advisories A1–A5 归实现并行车道处理。
- 验证：`v542_config_schema.py` prereg checks=26 绿；`--formal` 仍 typed-block `V542_BUDGET_NULL`；`pytest tests/legacy/agent_ops/test_v542_config_schema.py tests/test_gv_registry.py -q` = 516 passed；`docs_consistency.py --strict` CLEAN；`render_gv_map.py --check` current；`git diff --check` clean。

## 2026-10-30 增量登记：V5.4.2 P1 lane A — Oracle gate-1 REVISE 修复（B1 + C1–C5 收口；A1/A2/A3/A5 仍 open）

- 背景：Oracle gate 1 = **REVISE**（`.slim/deepwork/v542-backbone-20261029/oracle-gate1.md`）：BLOCKER **B1**（`DirectMoveDecoder.a_ref` 可构造覆写 + 可事后变异 — 同一 run identity 下 MOVE 可被改 25%）+ 条件 **C1–C5**（证书未携带 strict-load 审计、部分运行可报 PASS、真实 batch 覆盖未机器验证、loader 消耗训练 RNG、A1/A2 关闭声明失实）。本轮为 WP1 有界修复：未改 legacy 模型源、`outputs/`、V5.4/V5.4.1 registry 条目、阈值、预算（保持 null）；未 commit。
- **B1 关闭**：`DirectMoveDecoder` 移除公共 `a_ref` 构造参数（传入即 `TypeError`）；`a_ref` 改只读 property（无 setter，赋值 `AttributeError`）；`forward` 前置断言 `_a_ref == 0.08`（typed `V542_A_REF_FROZEN`，property 覆盖/槽位篡改均拒绝）；`A0LegacyBackbone`/`V542Model` 构造时校验 decoder `a_ref == 0.08`（typed `V542_DECODER_A_REF`/`V542_DECODER_TYPE`）。测试覆盖：构造覆写、事后变异、wrong-a_ref decoder 组装拒绝、默认 `forward_move` 不变。
- **C1 关闭**：parity harness `build_pair()` 返回 loader 审计；`run_asset()` 逐资产落盘 `source_path`/`source_sha256`（实际核验 digest）/`mapping_table_sha256`（`LOCAL_PLACEHOLDER:` 本地摘要——canonical recipe 仍归 advisory A3）/`n_source_keys=43`/`n_mapped_targets=45`/`dual_write_aliases`/`target_key_set`/`torch_equal_verified` 计数/空的 missing/unexpected/shape/dtype；报告 schema `pes2ts_v542_a0_parity_report_v1` 与证书模板 `pes2ts_v542_parity_certificate_v1` 的关系在报告 `report_schema_note` 与模板 `load_audit.report_schema_note` 双向显式声明（逐字段映射，不静默分歧）；新增报告-模板一致性测试。
- **C2 关闭**：报告新增 `certificate_complete`/`only`/`skip_gpu`/`gpu_disposition`（pass/fail/inconclusive/skipped_by_flag）；证书 PASS 仅当 6/6 必需资产全跑 + CPU bitwise + evaluator pass + GPU disposition ∈ {pass, inconclusive}；`--asset`/`--skip-gpu` 一律打印 `DIAGNOSTIC (not a certificate)` 并退出非零。
- **C3 关闭（混合 a+b）**：8 个类别（start/pre_TS/post_TS/endpoint/forward/reverse/small_graph≤8 atoms/large_graph≥24 atoms）由 harness 确定性选择实际覆盖（冻结 8-chunk base + 按 sorted inner-val 顺序 first-hit 追加缺失类别；缺失 typed `V542_PARITY_COVERAGE` 失败），逐资产记录 per-category 计数+布尔；`isolated_atom`/`zero_in_degree_node` 经探针核实 50K inner-val 切片不存在（4.5 Å 空间截断下分子全连通）——从模板 coverage 声明中移出为 `measured_categories`（逐资产实测计数+布尔，可为零），模板 coverage_note 记录该裁决。
- **C4 关闭**：`a0_mapping_table()` 的 legacy 构造包进 `torch.random.fork_rng(devices=[])`；文档明示 `load_a0_strict`/`a0_mapping_table` 不得扰动训练 RNG 流；测试断言 torch CPU（+CUDA 若可用）全局 RNG 状态前后逐字节一致。
- **C5 审计修正**：**A1（budget formal gate）与 A2（token-only selection/statistics/H2/core-loop）未关闭**——保持 gate-0 open advisory：A1 关闭点 = P4 formal 前（`v542_config_schema.py` budget 表校验）；A2 关闭点 = P3/WP6 前（final-selection/h3_eligible/champion_rule/H2 sign/core_loop 转精确串）。修正三处 validator docstring（`_check_interface`/`_check_statistics`/`_check_seed17_screen`）不再宣称不存在的 exactness。**A3**（identity/SHA recipes）、**A5**（T1 record gates）同样仍 open，关闭点不变。
- **A6 措辞修正**：GPU 观测最大为 9.5367e-7（V541_E0_S43 endpoint_logit，Oracle 实测；仍在 atol 1e-6 硬上限内），此前车道消息「≤7.9e-7」措辞不准确——更正 claim 而非容差。
- **A7 关闭**：evaluator leg 新增 no-op 防护——要求双侧 `EVALUATOR_TOP_KEYS` 顶层键齐全且 `n_float_leaves > 0`，否则 typed fail（`evaluator NO-OP guard (gate-1 A7)`）。
- 验证：`pytest tests/legacy/pesn/test_v542_model.py tests/legacy/pesn/test_v542_a0_parity.py -q`；`pytest tests/legacy/agent_ops/test_v542_config_schema.py tests/test_gv_registry.py -q`；六资产 parity CLI 全量 6/6；单资产 `--skip-gpu` DIAGNOSTIC 非零退出；`v542_config_schema.py` prereg/`--formal`；`docs_consistency.py --strict`；`render_gv_map.py --check`；`git diff --check`。

## 2026-10-30 增量登记：V5.4.2 P1 lane B — Oracle gate-0 A6/A8 收口（provenance 双字段 + 身份层按缺陷类别 bump + w_v 审计例外）

- **A6 parity 溯源消歧**：config/parity 模板资产行新增 `run_updates`（37,900 V541 E0 / 15,400 V53MP C）与 `checkpoint_update`（payload 实际 best update：37000/36400/37800；15400/15300/15400），`training_updates` 保留为 **`= run_updates` 的单义别名**（P1 parity harness 仍读它）；schema 强制两字段为正整数、`run_updates` = tier 剂量、`checkpoint_update <= run_updates`；模板 source 措辞改为「best inner-val checkpoint from a 37,900-update run (checkpoint update …)」；新增只读 payload 测试（文件在则断言 `payload["update"] == checkpoint_update`，缺失则 clean skip）。
- **A8 审计/breach 措辞机器化**：`init_policy.mapping_audit` 冻结精确串（声明 `w_v` 双写例外，不再误判 double consumption）；`sanity_band_breach_procedure` step 3 与 `sanity_band_note` 冻结为**按缺陷类别 bump 对应身份层**（代码→`source_tree_fingerprint`、数据→`data_manifest_sha256`、初始化→`init_mapping_sha256`、anchor 牵连→`process_head_anchor_sha256`；旧 A0×3 记 `invalid_run`，禁止 exception）——ADR-0033 §2.2/§4、方案 §4.5/§7/§14、signoff/a0_reuse 模板、registry gate_note 同步为同一规则；validator 对这些串做 exact-match（非 token-presence）+ adversarial near-miss 测试。
- **映射键数澄清**：37 backbone 键 identity（含 `w_v` 双写例外）+ 6 process-head 键 identity = 联合 checkpoint **43 joint 键**（与 `pes2ts_core/pesn/models/v542/loader.py` 实际映射全部 43 键一致，只读核实）；backbone-only（R3 warm-start）映射保持 37 键。写入 config `init_mapping.note`/A0 行、ADR-0033 §2.2/§2.3、方案 §4.4/§5.2。
- 验证：prereg checks=26 绿；`--formal` 仍 typed-block `V542_BUDGET_NULL`（budget 保持 null）；schema+registry 测试全绿；docs gate CLEAN；`render_gv_map --check` current；`git diff --check` clean。边界：未动 `pes2ts_core/pesn/models/v542/**`、`v542_a0_parity.py`、`tests/legacy/pesn/test_v542_*`（另一车道）；未动阈值/预算/旧 V5.4/V5.4.1 条目/`outputs/`；无训练/GPU/QC；未 commit。

## 2026-10-30 增量登记：V5.4.2 WP0 fix-5 条件收口（Oracle PASS_WITH_CONDITIONS；ADR-0033 v1.2）

- 背景：Oracle gate 0 re-review **PASS_WITH_CONDITIONS**（`.slim/deepwork/v542-backbone-20261029/oracle-gate0-rereview.md`）——4 个 BLOCKER 已在 v1.1 解决，余 C1–C7 与 advisories。本轮为 **WP0-only 有界语义/模板/registry/docs 收口**（fix-5）：未改模型/训练器/runner，未改 `v542_config_schema.py`/tests（断言增量归 fix-6），未启动训练/GPU/QC，未访问 dev/confirm。
- **C1 最终 Backbone\* 选择冻结（`final_selection_rule`）**：候选资格=H3-qualified only（A0/diagnostic 不参加）；恰 1 个选它；0 个 A0 留任；多个按冻结字典序（MOVE-qualified 优先 PROCESS-only → qualifying endpoint 的 Holm-adjusted p 最小 → effect margin 最大（MOVE direction=min(rel/0.03,abs/0.01)、MOVE RMSE=rel/0.03、AUPRC=delta/0.02、q=delta/0.03）→ min core_time_ratio → min params → min inner-val loss → min candidate_id）；不用 dev；报全 qualified；完整 rule block 进 statistics/final-selection SHA 与 run identity；A5-C 仅用被选 candidate。落地：config `evaluation_contract.final_selection_rule` + plan §9/§10 + ADR-0033 §2.5 + runplan_pin + signoff 模板。
- **C2 route precedence 括号化（`route_logic`）**：MOVE pass = `(direction_pass AND rmse_non_inferior) OR (rmse_pass AND direction_non_inferior)`；PROCESS pass = `(auprc_pass AND q_non_inferior) OR (q_pass AND auprc_non_inferior)`；`seed17_screen_pass` 显式复用同一括号逻辑；消除「或」后条件悬空。落地：config `evaluation_contract.route_logic` + gates.H3.rule/seed17 point_effect 重写 + plan §8.1/§9 + ADR + signoff 模板。
- **C3 parity 资产分层修正**：V541 E0 S17/S29/S43 = `runs/` 37,900-update final **主证据**；V53MP C S17/S29/S43 = `outputs/pesn/v53mp/` S3 formal 20k-tier **15,400-update 辅助证据**（非 smoke、非 37,900、不在 `runs/`）；六个 required=true、精确 path+SHA 不变；config/parity 模板逐行增 `source_tier`/`training_updates`；删除「必须 runs/ 37,900 final」绝对措辞；smoke/非钉死禁止；GPU 1e-6/1e-5 硬上限、floor>cap ⇒ GPU parity inconclusive、CPU bitwise 决定、不放宽容差。schema error 文本由 fix-6 修。
- **C4 signoff 角色修正**：`statistics_owner`/`evaluation_signoff` → `main_session_owner`（非 Oracle）；新增 `oracle_reviewer: oracle_gate0_reviewer`（reviewer 非签认人）；parity/training/resource 保持 pending；`_template_note` 改「WP0 authoring complete; formal signoff pending owner re-affirm; reviewer not signatory」；「all 24 thresholds」→ 28。
- **C5 A0 sanity 顺序与硬门**：新 registry canonical gate **`V542-A0-sanity-band`** 入 `gv.gates`/`t1_start_requires`（+原 canonical gates/record）与 registry；`top2_freeze_requires` = A0_S17 done + A0×3 sanity band pass；band = A0×3 seed 均值 vs V541 E0×3 seed 均值；breach 严格阻断 T1 + 迁移审计（含 code/data/init）+ 缺陷修复后 bump `source_tree_fingerprint` 重跑 A0×3，**不得签 exception 继续**（移除旧 exception-continue 路径）；plan WP5 顺序重排为 T0 A0×3+sanity → T1/T2 formal → T3；smoke/profile/diagnostic 可先行。
- **C7/advisories**：README/台账 stale 清理（机器硬化最终实际 **426 schema tests + 20 registry tests = 446 total**，prereg checks=26，删除「166 例仅部分断言」等 stale 措辞）；ADR v1.2 / plan v1.2 / config `0.1.2-wp0`（日期 2026-10-30，旧历史不改）；`per_candidate_zero_init` 补 A1-C 第 3 层 W_d 与 A5-C 第二 cell init；smoke 增 `conditional_backbones:[A1-C,A5-C]`；runplan_pin 增 `bootstrap_seed_root:20261029`；registry `plan_revision: 2026-10-30.1` + note 更新（V5.4/V5.4.1 旧条目语义不变）+ `render_gv_map --write/--check`；A0 decision instance 仍按设计缺席（T1 前必须生成签认）。
- 验证 owner=主会话；`docs_consistency_config.json` required tokens 同步（`final_selection_rule`、`route_logic`、`V542-A0-sanity-band`、`source_tier`、`oracle_gate0_reviewer`、`main_session_owner` 等）。~~预期失败~~ **已由 fix-6 关闭（2026-10-30）**：`tests/test_gv_registry.py` 的 `plan_revision` 断言已更新为 `2026-10-30.1`，`test_v542_config_schema.py` 的 `T1_START_REQUIRES` 精确元组断言已同步；426 schema + 20 registry = 446 total 全绿。
- 边界：未改模型/训练器/runner/validator/tests/旧冻结文件/`outputs/` 历史记录；未启动训练/QC；未访问 dev/confirm；不宣称训练完成或候选科学收益。

## 2026-10-30 增量登记：V5.4.2 WP0 Oracle gate 0 REVISE 有界语义修复（ADR-0033 v1.1）

- 背景：Oracle gate 0 首轮 **REVISE**（`.slim/deepwork/v542-backbone-20261029/oracle-gate0.md`）——接口/A0 数学无异议，4 个 BLOCKER（A5 T3/max-4/N_core 算术；未定义 seed17 谓词；H3 Holm/p 值/bootstrap seed；A1-C init seed）+ conditions/advisories。本轮为 **WP0-only 有界治理语义修复**：未改模型/训练器/runner 代码，未启动训练/GPU/QC，未访问 dev/confirm。
- **[ADR-0033](../design/decisions/ADR-0033-V5.4.2-Backbone接口与预注册治理.md) v1.1**：§2.2 parity 6 checkpoint 全 required（path+SHA 钉死，smoke 路径禁止）；§2.3 新增 seed recipe（sha256 → int mod 2147483647）、construction order、per-candidate R3 语义映射表、A1-C/A5-C `init_source_id` 覆盖、A2 V0/φ 零初始化、A4/A5 当前帧确定性几何量允许；§2.5 H2 恢复「退化」方向词 + H3 统计合同冻结（`bootstrap_seed_root=20261029`、确定性子 seed 公式、one-sided improvement p 值、Holm family 显式冻结、CI 与 p 同 draws）；§2.6 top2/A5 supplement 完全拆分（`top2_max_runs=4`、`a5_supplement_max_runs=2`、`t3_max_runs=6`；`seed17_screen_pass` predicate 冻结；A5-C 激活收窄为 `a5_selected_backbone`；`t1_start_requires` 改 canonical gate IDs + `runplan_pin_record`；identity 增列 source_manifest/bootstrap/anchor/mapping/plan/oracle SHA、`code_commit` 降为可选）；变更记录 v1.1。
- **[方案](PES2TS_V5.4.2_Backbone_50K_详细阶段实施方案_v1.0_20261029.md) 同步**：§0/§4.5/§5/§6/§7/§8/§9/§12/§14 逐节对齐（`seed17_screen_pass` 完整谓词；N_core 显式公式 + smoke/profile 不进 N_core；H3 统计合同全文；A0 sanity band 冻结审计程序；parity 六资产 path+SHA；`a0_reuse_decision` 实例为 T1 前置）。
- **[config](../../archive/v5x_configs/campaigns/pes2ts_v542_backbone_50k.yaml)**：`identity_contract` 增 `run_identity_required/optional`；`oracle_design_source_sha256=4f13bfbd…ccccb`；`t1_start_requires` canonical 化；`init_policy` 增 seed recipe/construction order/init_mapping/per-candidate zero-init；A1-C/A5-C `init_source_id`；parity assets 六项 path+SHA；`top2_preregistration` 收窄为 A1–A4（listed_runs 8）+ 新增 `a5_supplement` 块；A5 S17 `launch_requires=[diagnostic_gate,cost_gate,H0,H1]`；A5 T3 行条件/父门改 `a5_full_dose_complete_and_seed17_screen_pass`；A1-C/A5-C 行增 `activation_requires`/`skip_reason`；`statistics` 块冻结 seed root/子 seed 公式/p 值/Holm family/eligible 集；`seed_aggregation.min_seeds_same_direction` 改 numeric `{2, total_seeds: 3}`；`seed17_screen_pass_predicate` 块新增；H2/H3 gate 措辞修复；`a0_baseline` 区分 template 与 instance + sanity band 冻结程序；`thresholds`/signoff 增 `bootstrap_seed_root/top2_max_runs/a5_supplement_max_runs/t3_max_runs`。
- **五模板同步**：`parity_certificate`（6/6 required + 精确 path/sha + smoke 禁止）；`runplan_pin`（top2/A5 supplement 拆分、N_core 显式公式、statistics contract、`_t1_block_rule` 改 `runplan_sha256 + source_manifest_sha256`、nominal `counts_toward_winner` 改 per-run 判定）；`budget_policy`（`top2_max_runs/a5_supplement_max_runs/t3_max_runs`、A1-C/A5-C null 条目）；`preregistration_signoff`（统计合同、H2 退化、`seed17_screen_pass_rule`、A5-C rule、signoff roles 填充（authorization=`user_directive_20261029`、governance/statistics owner 记录；formal launch 仍需 owner re-affirm）、manifest SHA 层增列）；`a0_reuse_decision`（instance path + `instance_required_before_formal` + breach procedure）。
- **[registry](../../config/registry/g_v_map.yaml) V5.4.2**：`data_manifest` 改实际 `/pes2ts_data/v53mp_50k_data/split_manifest_v53mp.json`；`gate_note` 全量同步 v1.1 语义；`render_gv_map.py --write` 重渲染 G–V 文档。
- **docs gate**：`docs_consistency_config.json` 增补新 required 子串（`top2_max_runs`、`a5_supplement_max_runs`、`seed17_screen_pass`、`bootstrap_seed_root`、`a5_full_dose_complete_and_seed17_screen_pass`、parity 资产 SHA 等）；本台账与 docs/README 同步（「17 类 typed rejection」「满额 4」等 stale 措辞清除，计数改指 validator）。
- ~~已知暂态~~ **fix-4/fix-6 机器硬化车道已完成（2026-10-30）**：`v542_config_schema.py`/`test_v542_config_schema.py` 已对齐 v1.1+v1.2 精确合同（**426 schema tests + 20 registry tests = 446 total** 全绿；prereg checks=26；19 typed codes；28 thresholds；26-run 集精确）；v1.1/v1.2 语义字段（`top2_max_runs`、A5 supplement 父门、A5-C 条件、A1–A4 top2 集、`final_selection_rule`、括号化 `route_logic`、`V542-A0-sanity-band`）均已机器冻结；验证 owner=主会话。
- 边界：未改模型/训练器/runner/validator/tests/旧冻结文件/`outputs/` 历史记录；未启动训练/QC；未访问 dev/confirm；不宣称训练完成或候选科学收益。

## 2026-10-29 增量登记：V5.4.2 WP0 治理/预注册落地（ADR-0033）

- 新增 [ADR-0033 V5.4.2 Backbone 接口与预注册治理](../design/decisions/ADR-0033-V5.4.2-Backbone接口与预注册治理.md)（**Accepted**）：统一 `BackboneOutput(z[G,64], edge_msg[E,48])` + 唯一共享 `DirectMoveDecoder`（仅 `w_v` 49 params）+ 原样 `ReactionProcessHeadV53MP`（2,178）；A0 legacy 子类 adapter（hook 捕获 + 共享 `w_v` 同一 tensor + 显式映射 strict audit + CPU bitwise/GPU 1e-6/1e-5 parity + `q==order_score` + evaluator parity；active 55,392/joint 57,619 迁移不变量；禁 `torch.compile`）；记录用户 2026-10-29「请完成5.4.2阶段代码修改与训练工作」= implementation + gated formal training 授权及 Oracle 建议阈值签认为 frozen；明确授权**不免除** H0/H1/smoke/profile/runplan/预算门，confirm/sealed/新增 QC 恒 false/0，单路、无 swap；**默认且实际选择 `retrain_a0_x3`**（不实现 shadow-run/reuse 分支；V541 E0×3 仅 parity/历史参照，不作 H2/H3 对照）。
- 新增战役配置 [pes2ts_v542_backbone_50k.yaml](../../archive/v5x_configs/campaigns/pes2ts_v542_backbone_50k.yaml)（schema `pes2ts_v542_campaign_v1`，primary_g=G3.P.2，root `outputs/pesn/v542_backbone_50k`；v1.1 语义修复见下一小节）：候选 A1–A5（hidden48/z64/edge_msg48/node21；active ≤70k；R3 冻结 checkpoint 显式语义映射 warm-start + process-head `fork_rng` anchor + 候选 fresh seeded `fork_rng` + 训练前 reset seed + param-group 按 id）；A1-C/A5-C 仅诊断；smoke 200 ×A0–A5；同环境 profile ×A0–A5（分母 V542 A0 实测，禁用 V541 存档表）；seed17 diagnostic 2,000=400+1,600（A0–A5 全做，A0@2000 同剂量对照，只淘汰 H0/H1/NaN/不学习/超预算，不套 full-dose H3）；formal 37,900；A0 seeds17/29/43 必跑；top2 预注册条件 run（`activated_only_by_inner_val_top2`；v1.1 后 top2 只属 A1–A4、A5 行独立 supplement 分支，`N_core` 公式计数）；A5 full-dose 仅 A1–A4 无任何 H3 合格候选时自动激活；A1-C 激活条件 `a1_in_top2_supplement_set_OR_a1_selected_as_backbone`（**不是仅 top-ranked**）；H3 对照 matched A0、MOVE 两 exit 各 α=0.025 各自对 eligible candidates Holm、PROCESS 单一 family Holm（v1.1 统计合同细化）、seed-averaged curve-level paired bootstrap 10,000；outcome 六词表与旧 ledger 状态机分开、append-only。
- 新增独立 validator `archive/v5x_scripts/agent_ops/v542_config_schema.py`（prereg/formal 双模式 + CLI）：schema/必填字段/objective、候选注册表、forward-view 白名单、接口契约（BackboneOutput 字段/decoder 49/PROCESS 2178/外部 5 键/torch.compile/GPU 容差）、参数不变量（A0 55,392/57,619、70k 上限、estimated 标记）、R3-only warm-start（禁 V541 final、SHA 逐字节核验）、`retrain_a0_x3` 决策钉死、confirm/sealed/QC/单路/swap、sampler 与 live `v541_strata` 镜像、smoke/profile/diagnostic 剂量块、`V542_GV_MISMATCH`、run matrix/`TOP2` 占位/激活分支（A1-C 非 top1-only、A5 诊断无条件）、outcome 词表/旧 ledger 不改、阈值 null/signoff 镜像——typed rejection 计数以 validator 模块为准；**`budget.per_candidate_core_time=null` 时 prereg 通过并记 `t1_blocked`，`--formal` typed block `V542_BUDGET_NULL`**（profile 前的合法 WP0 状态，runner 不得填默认值）。
- 新增 WP0 五模板 `archive/v5x_configs/campaigns/v542_templates/{preregistration_signoff,budget_policy,runplan_pin,parity_certificate,a0_reuse_decision}.template.json`：预算全 null 待同环境 profile；`retrain_a0_x3` 决策记录（reuse 分支未实现）；6-checkpoint parity 证书（CPU bitwise + 真实 batch + GPU 地板 + evaluator parity，明示不构成 E0 复用/训练可比证据）；run 三类分离 pin（diagnostic 不计主赢家）。
- 注册表 `config/registry/g_v_map.yaml` 新增 `V5.4.2`（status **`proposed`**——未写 executed/smoke_passed；primary G3.P.2；supporting G3.P.1/G3.P.3/G0/G1；12 个 `V542-` 门），**旧 `V5.4` 与 `V5.4.1` 条目不动**；`python infra/governance/render_gv_map.py --write` 重渲染 G–V 文档。
- 测试与门：新增 `tests/legacy/agent_ops/test_v542_config_schema.py`（初版 166 例，含两条冻结覆盖规则：A1-C 拒绝 top1-only 条件、A5 诊断必须无条件；**经 fix-4 + fix-6 机器硬化扩至 426 schema tests + 20 registry tests = 446 total**）；`docs_consistency_config.json` 增补 ADR-0033/方案/配置的 required-file 登记；docs/README 与本台账增量登记。
- 边界：本轮仅 WP0 治理产物；未改模型/训练器/评估器/旧 V5.3/V5.4/V5.4.1 冻结文件/`outputs/` 历史记录，未启动训练/QC，未访问 dev/confirm，不宣称训练完成或候选科学收益。

## 2026-10-29 增量登记：V5.4.1 执行完成收尾（只读最终报告 + 状态同步）

- 新增只读最终报告 [PES2TS_V541_Embedding_50K_实施与训练报告_20261029](../reports/PES2TS_V541_Embedding_50K_实施与训练报告_20261029.md)（Executed-Frozen）：WP0–WP7 全部完成；正式 run 与成本、失败/删失全账、dev/rollout/bundle 路径与证据边界逐项列出。核心事实：T0-R E0×3（17/29/43）与 E1/E2/E3 seed17 均 37,900 updates done；E1/E2 `scientific_failure`（H2 sign guard）、E3 `scientific_failure`（H2 sign+dead）；E4 `gate_skipped`（core ratio 3.6455>2.0 成本门，非资源失败）；E5（父门）/T3（`n_selected=0`，0 补 seed）/T4（`no_new_embedding_gain`，容量/深度混杂未闭合）均 `gate_skipped`；**E\*=E0 留任**（dev mean AUPRC 0.290702 / q_corr 0.397494 / RMSE-zero 0.910039；dev veto 不适用、无调参、tau 未重算）；rollout 1,152 episodes reference/autonomous 分开（endpoint arrival 均 0.005208、TS candidate 0.055556、QC=0、非关键原子位移 0）；E0 bundle 8 文件白名单+SHA+strict-load/read-only 审计通过；confirm 从未读取、`new_QC_calls=0`、无生产 No-Move/verified TS/部署资格声明。
- 保留的失败与修复记录（不删除、不改写）：loader WP5-CERT 单次 `EVIDENCE_MISSING`（§8.1 一轮补证不重试）→ `e0_reuse_decision.json` 判 `retrain_e0_x3`（sampler 不等价裁决保留）；rollout attempt-1 v1 light-cache loader SIGTERM 资源失败留账 + loader v2 实现修复重跑（名单/checkpoint/tau/预算不变）；formal 首次启动前 resource 配置 falsy-default 缺陷拒绝记录保留。
- [实施方案 v1.2](PES2TS_V5.4.1_Embedding_50K_详细阶段实施方案_v1.0_20261027.md)：状态 Active-Proposed → **Executed-Frozen**，新增 §19 执行指针（阶段状态映射、§16.1 出口逐项状态、与规划假设的偏离登记、V5.4.2 交接）；§0–§18 规划正文未改写。
- [ADR-0032](../design/decisions/ADR-0032-V5.4.1-Embedding接口扩展与预注册治理.md) v1.2：新增 §6 执行附录（决策项执行结果、§4 风险逐项裁决、E*=E0 最终裁决）；§4 原文保留并加 2026-10-29 指针注记。
- 注册表：`V5.4.1` `proposed` → `executed`，evidence 指向最终报告，code_scope 回填实际实现路径（`pes2ts_core/pesn/models/v541/**`、`offline/training/v541_*.py`、`pair_ownership_v3.py`、`key_atom_stream_view.py`、`archive/v5x_scripts/campaigns/v541_*.py`），`plan_revision: 2026-10-29.1`；**旧 `V5.4` 条目未动**；G–V 映射文档已 `render_gv_map.py --write` 重渲染。同步 `tests/test_gv_registry.py` 的 V5.4.1 状态/plan_revision 断言（仅测试，不改科学内容）。
- 索引同步：`docs/README.md` 顶部新增执行完成小节（历史小节保留）；`AGENT.md` §10 与根 `README.md` 增加当前方向指针。
- 验证（2026-10-29）：全仓 pytest **4,954 passed / 1 skipped / 11 deselected**；`python infra/governance/docs_consistency.py --strict` CLEAN（145 文件 0 violation）；`python infra/governance/render_gv_map.py --check` current；`validate_gv_map(load_gv_map())` 在 executed 强制路径存在下通过。

## 2026-10-27 增量登记：V5.4.1 WP0 治理/预注册落地（ADR-0032）

- 新增 [ADR-0032 V5.4.1 Embedding 接口扩展与预注册治理](../design/decisions/ADR-0032-V5.4.1-Embedding接口扩展与预注册治理.md)（Accepted）：MoveProcessContract v1 任务语义不变，只扩展 Embedding 残差接口；记录用户 2026-10-27「完成5.4.1的代码生成和训练工作」指令 = implementation + formal training 按既有方案授权，同时将方案 §11.2 建议阈值签认为 frozen；明确该授权**不免除** H0/H1/单路 smoke/预算签认/formal SHA 冻结门，confirm/sealed/新增 QC 恒 false/0，单路、无 swap。
- 新增战役配置 [pes2ts_v541_embed_50k.yaml](../../archive/v5x_configs/campaigns/pes2ts_v541_embed_50k.yaml)（schema `pes2ts_v541_campaign_v1`，objective 仅 `unified_move_process`，不暴露三臂矩阵；embedding 冻结注册表 E0–E6、forward-view 白名单 17 键、core 只消费 legacy `edge_scalar[E,22]` 且 `node_vector_consumed/edge_adapter=false`）。
- 新增独立 validator `archive/v5x_scripts/agent_ops/v541_config_schema.py`（prereg/formal 双模式 + CLI）：缺字段、非统一 objective、未知 embedding、非法 forward key、EdgeAdapter/vector 消费、confirm/sealed/QC 授权、单路/swap、`V541_GV_MISMATCH`、run matrix/命名空间越界均 typed rejection；`--formal` 下任一 §11.2 阈值为 null 或 signoff 与 config 不镜像即 `V541_THRESHOLD_NULL` 阻断 T1（prereg 模式记入 `t1_blocked`，runner 不填默认值）。
- 新增 WP0 模板 `archive/v5x_configs/campaigns/v541_templates/{preregistration_signoff,budget_policy,runplan_pin}.template.json`：run 三类分离（nominal/conditional/diagnostic，diagnostic 不计入主赢家）、37,900 固定剂量、W0/W1 分项测速、hard_ratio 成本规则、24⊂96⊂dev rollout 名单规则。
- 注册表 `config/registry/g_v_map.yaml` 新增 `V5.4.1`（primary `G3.P.2`；supporting `G3.P.1/G3.P.3/G0/G1`；`plan_revision: 2026-10-27.1`，`map_version` 保持 2026-10-18.1），**旧 `V5.4` from-any-point 条目保持不动**；`python infra/governance/render_gv_map.py --write` 重渲染 G–V 文档。run outcome 六词表（`done/invalid_run/scientific_failure/resource_failure/budget_censored/gate_skipped`）与旧 ledger 状态机分开登记，**未修改** `run_ledger.py` 状态机。
- 测试与门：新增 `tests/legacy/agent_ops/test_v541_config_schema.py`（54 例）、扩展 `tests/test_gv_registry.py`（V5.4.1 登记/V5.4 不变/typed rejection）；`docs_consistency_config.json` 增补 ADR-0032、V5.4.1 方案与配置的 required-file 登记。
- 边界：本轮仅 WP0 治理产物，未改模型/训练器/评估器/旧 V5.3 文件/`outputs/` 历史记录，未启动训练/QC，未访问 dev/confirm，不宣称训练完成或候选科学收益。

## 2026-10-27 增量登记：V5.4.1 WP0 run_matrix T3 预注册修正（复核响应）

- 删除 `V541_T3_TOP2_S29/S43` 两个 `embedding=null` 占位（无法表达 §9.1 的「两个冻结候选各补 seeds 29/43、满额 4 次」，且 run_id 无确定 embedding 身份）。
- 改为预注册全部可能入选的 T3 条件 run：**E1–E5 × seeds {29,43} = 10 个稳定 `V541_E#_S##`**，每个 `class=conditional`、`winner_eligible=true`、`condition=activated_only_by_inner_val_top2`、`new_training_if_activated=1`、`unactivated_status=gate_skipped`；仅 inner-val top-2 冻结后激活，**实际激活满额仅 4 个**；`N_core` 按 §9.1 公式计数，不按 listed runs 求和（config `run_matrix.t3_preregistration` + pin/signoff 模板同步声明 `n_core_counting: formula_only`）。
- **E5 门叠加**：E5 的 T3 行在选择门之上必须带 `parent_gate=parents_E1_E4_H0_H1_H2_pass_and_budget_approved`（两门皆过才激活）；E1–E4 行禁止携带 `parent_gate`，validator 均 typed rejection。
- validator 新增 `_check_t3_preregistration`（预注册集必须恰为 10 个 E1–E5×{29,43}、`listed_runs=10`、`full_activation_count=4`、`activation/unactivated_status/n_core_counting` 固定值），并在通用 run 检查中拒绝 `TOP2` 占位 token 与任何 `embedding=null` 的 run。
- **WP5 待裁决事实（已核实）记入 ADR-0032 §4**：旧 V53MP `_curve_batch_positions`（`key_atom_v53mp_train_v3.py:883-926`，v52 同源 `key_atom_v52_train_v3.py:424`）实际按 `(curve_id, direction)` 分池 8×4 采样，**无** `start/pre_TS/post_TS/endpoint` 分层实现，而 V53MP 与 V541 冻结 config 均声明该分层。不得静默把旧采样当等价；V541 runner 必须实现/证明配置所声明的共同 sampler，WP5 确认不成立则触发 §8.1 E0×3 重训分支。**未改** config `strata`、方案文件、训练剂量、阈值。
- 同步 `runplan_pin/preregistration_signoff` 模板、ADR-0032（v1.1 变更记录）、`docs_consistency_config.json` required 子串（`activated_only_by_inner_val_top2`、`full_activation_count: 4`、`_curve_batch_positions`）、docs/README 索引与本台账。

## 2026-10-27 增量登记：V5.4.1 零新增 QC 边界澄清 v1.1.1

- 明确 V5.4.1 的 50K 训练、E0 重评/条件重训、冒烟、离线评估与 rollout 均为既有数据/模型上的研究计算，`new_QC_calls=0`；不调用 ACP/xTB/ORCA/DFT，不新增能量/梯度、OptTS、频率或 IRC。
- `reference_normalized` 与 `autonomous` rollout 都固定为 no-physics/pure-geometry；autonomous 仅指固定预算下模型自主展开，不代表真实物理闭环。真实 OptTS/Freq/IRC 属后续单独授权范围，不是 V5.4.1 出口。
- 仅做边界澄清，主候选、训练剂量、run 矩阵和授权状态不变；docs 索引同步，未启动训练/QC、未读取 confirm。

## 2026-10-27 增量登记：V5.4.1 分子 GNN 调研细化 v1.1

- 按用户要求检索原论文与官方实现，将选型依据、F2/RBF mask 纠偏、E1–E5 最小规格、非零 gate 验收、梯度可达性、缓存及统计分组规则写回原方案；内容 v1.1，文件名保持 v1.0，docs 索引同步。
- 主矩阵/训练剂量/任务合同/授权状态保持；T4 建议优先 MLP 与深度对照，E5 结构提前至 T1 前预注册。未启动训练、未修改模型代码或读取 confirm；保留工作区原有改动。
- 验证：文档一致性检查扫描 144 文件、0 violation；方案章节/代码围栏/行尾空白检查通过。

## 2026-10-27 增量登记：V5.4.1 Embedding 50K 详细实施方案 v1.0

- 新增 [V5.4.1 Embedding 50K 详细阶段实施方案 v1.0](PES2TS_V5.4.1_Embedding_50K_详细阶段实施方案_v1.0_20261027.md)（Active-Proposed）：依据用户提供的 V5.4.1 单臂双功能头设计冻结候选 v1.1（来源文件 SHA256 `c2c1e5e5588ecd7109037095cd2035474722b366f953f1811cfcc0da56cfd24c`），细化 WP0–WP7、T0–T5、E0 可比性审计、单路 smoke/profiling、三 seed 配对评估、容量诊断和 Embedding 冻结交接。
- 归属 V5.4 / G3.P.2，评估与 bundle 交付延伸至 G3.P.3；不新增 G 阶段，不等待旧 V5.4 from-any-point 入口作为前置，后续 ADR/registry/config/schema 实施登记列入 WP0。
- 冲突裁决：历史 C×3 的修复后重评与是否重训分开；评估器修复只触发 re-evaluation，训练可比性失败或证据缺失才触发 matched E0×3。旧绝对 sign 不作正式基线，confirm 继续封存。
- 当前仓库核查：无 V5.4.1 模型/config/runner/tests；V5.3-MP 训练栈可复用，pair_index 评估缺陷未修，loader-v2 50K 训练路径位级证书仍为 SKIP，故 E0 复用状态为 `unknown`。
- 同步 `docs/README.md`；经独立读者复核后补明 dev 密封访问、R3 同口径参照、E0 成本口径、run 数公式和有界补证规则。`python infra/governance/docs_consistency.py --strict` 扫描 144 文件、0 violation；`git diff --check` 通过。
- 本轮仅新增规划与索引，不修改业务代码、历史报告、模型/数据、生产默认或授权位，不启动训练/QC，不访问 confirm。

## 2026-10-22 增量登记：V5.3-MP S1 2k 冒烟完成（S1 PASS）

- 新增报告：[V5.3-MP S1 2k 冒烟报告 20261022](../archive_tree/50_p5_v53mp_20261021_20261027/E12_v53mp_scale_training.md)（write-once）——三臂 ok、Move guard 全过、GPU 1,829s≤3,600s 上限；ordering/endpoint 处冒烟冻结段的随机水平（与 V5.2-R D1 负结果一致）；λ 探针 endpoint calibrated / q target_unreachable / rank scale_unreachable（上限运行并记录）。
- 新增脚本：`r3_v53mp_orchestrate.py`（单 GPU 串行编排 + 锁等待 + 诚实失败记录）；`r3_v53mp_lambda_probe.py`（gradient-share λ 校准）。
- 修复（诚实记录）：driver 按臂清零 λ（arm A 曾因此失败一次，S1 attempt cap 3→4 按消耗数上调并注明）；`_FeatureLRU` 对 terminal/masked 行零填充 `y_teacher`（修混合批次丢键）；eval 的 MOVE 指标只在 ok 行上评估；`s1_eval_max_samples` 接线。
- 配置：`pes2ts_v53mp_20261021.yaml` 回填 λ 值 + verdicts；`s1_authorized`/`s2_authorized` 翻转（S0 全过 + S1 健康）；`joint_updates_scaling: density_preserving_per_tier`（2k/5k/20k = 1500/3750/15000 joint）。
- docs gate `--strict` CLEAN。

## 2026-10-22 增量登记：V5.3-MP S0 数据建库与资格（S0 全部门通过）

- 新增报告：[V5.3-MP S0 数据建库与资格报告 20261022](../archive_tree/50_p5_v53mp_20261021_20261027/E12_v53mp_scale_training.md)（write-once）——S0-A 元数据资格（142,221 合格 / 141,483 组）→ S0-B 授权提取建库（26,038 曲线 / 5,958,548 样本，经审计 truth bridge，逐反应记录）→ S0-C/E 标签（endpoint_label_spec_v1，有效正例覆盖 99.62%，TS/起点 0% 正例）→ S0-D 分片惰性加载（启动 695.8s / RSS 9.71GiB / 分片↔CSV 逐比特等价）→ S0-F 就绪 7/7 + 表校验 10/10。
- 20k 冻结池：`split_manifest_v53mp.json`（pool 20,000 嵌套 2k/5k/20k + dev 589 + confirm 2,000 仅列名封存）；cohort `v53mp_cohort_v1.json`。
- 新代码（本轮提交）：`r3_v53mp_s0a_qualify.py` / `r3_v53mp_freeze_cohort.py` / `r3_v53mp_build_tables_h5.py` / `r3_v53mp_finalize.py`；`irc_reader` 增 `energies`/`atomic_numbers` 别名读取；`validate_r3_tables.py` 增 `--split-manifest`；`key_atom_label_cache_v53mp.py` 标签缓存（绑定 data manifest sha）。
- 已知缺陷修复：`EndpointLabelTableV1.report()` 由 O(曲线×行) 改为单遍 O(行)（20k 规模下原形为病态二次）；`build_endpoint_labels_spec_v1` 加逐节点/逐 intent 缓存。
- 注册更新：`config/registry/g_v_map.yaml` 中 V5.3-MP `code_scope` 增补 S0 数据链四个脚本 + λ 探针；`status` 保持 `proposed`（S1 未授权）；S1 前置：λ gradient-share 探针回填 config → 翻转 `s1_authorized` → plan-init。
- docs gate `--strict` CLEAN；本轮含真实数据建库与真值访问（经审计），未启动 GPU 训练。

## 2026-10-21 增量登记：ADR-0031 MOVE–PROCESS 统一学习（V5.3-MP）

- 新增规范件：[ADR-0031 MOVE–PROCESS 统一学习合同](../design/decisions/ADR-0031-MOVE-PROCESS统一学习合同.md)（**Accepted**）、[MoveProcessContract v1](../contracts/PES2TS_MoveProcessContract_v1.md)（**Active-Normative**，MOVE/PROCESS/No-Move/TS 唯一任务合同）、[V5.3-MP 大规模联合训练计划 v1](PES2TS_V5.3-MP_大规模MOVE-PROCESS联合训练计划_v1_20261021.md)、[V5.3-MP 文档同步清单 v1](PES2TS_V5.3-MP_文档同步清单_v1_20261021.md)。
- **V5.2 / V5.2-R 关闭**：D2-G STOP（T1 不授权，P5 标签不冻结，GPU 消耗 0）；D0/D0.1/D1/D2 证据保留，旧负结果对旧任务继续有效。
- 取代关系：[FullPathNavigationContract v1](../contracts/PES2TS_FullPathNavigationContract_v1.md) 标 **SUPERSEDED by ADR-0031 / MoveProcessContract v1**；[ADR-0030](../design/decisions/ADR-0030-V5.2全路径导航与端点停止.md) 标 **Partially superseded**（任务纠偏结论继续有效，单一 `d_end` Endpoint Stop 语义降级为诊断量）。
- 宪法升 **v2.9**：新增 MOVE–PROCESS 增量；§6.7 加 v2.9 注记；术语表新增 MOVE/PROCESS/No-Move/MoveProcessContract v1。
- 命名区分：**V5.3-ENG** = 已执行的 30h rollout/relax 工程闭环（历史）；**V5.3-MP** = 本大规模 MOVE–PROCESS 战役。
- 注册更新：`config/registry/g_v_map.yaml` 中 `V5.2-R` → `archived`（D2-G STOP），旧 `V5.3` → `V5.3-ENG` `executed`，新增 `V5.3-MP` `proposed`（gates `V53MP-S0-data`/`S1-smoke`/`S2-scale`/`S3-formal`/`S3-closed-loop`）；`plan_revision: 2026-10-21.2`；G–V 映射文档由 `infra/governance/render_gv_map.py --write` 重新生成。
- 索引同步：根 README 新增 V5.3-MP 当前段；AGENT §10 指针置顶 V5.3-MP；docs 索引新增当前段并把 V5.2-R 标历史；合同/ADR/计划状态同步。
- 数据事实登记：当前六表仅 50 曲线/12,034 行；~200k 反应库尚未转 V5 六表；S0 是真实建库而非配置开关；S0 通过前 GPU=0。
- 本轮仅文档/注册/规范修订；未改业务训练代码、未启动训练/QC、未触 sealed（folds 3/4 继续封存）。docs gate `--strict` CLEAN。

## 2026-10-21 增量登记：ADR-0030 全路径导航与端点停止（V5.2-R）

- 新增规范件：[ADR-0030 V5.2 全路径导航与端点停止](../design/decisions/ADR-0030-V5.2全路径导航与端点停止.md)（**Accepted**）、[FullPathNavigationContract v1](../contracts/PES2TS_FullPathNavigationContract_v1.md)（**Active-Normative**，Move/Stop/TS/q 唯一任务合同）、[V5.2-R 全路径导航与端点停止修复方案 v1](PES2TS_V52R_全路径导航与端点停止修复方案_v1_20261021.md)、[V5.2 任务纠偏审计 20261021](../reports/PES2TS_V52_任务纠偏审计_20261021.md)（证据基础）。
- 合同升级：[ReactionIntent Contract v2](../contracts/PES2TS_ReactionIntent_Contract_v2.md)、[GeometryPolicyContract v2](../contracts/PES2TS_GeometryPolicyContract_v2.md)，条款级取代 v1 的 Stop/q 条款（v1 §4、§4.2/§5.2）。
- ADR-0021/0028/0029 加条款级取代横幅（Superseded / Partially superseded by ADR-0030）；[双端 TS 教师合同 v2](../contracts/PES2TS_双端TS教师与相容转移合同_v2.md) 标 **HISTORICAL**（branch 不跨 TS 语义不适用于 V5.2-R）。
- [30h R3→V5.2→V5.3 计划 v1.1](PES2TS_30h_R3_V52_V53_分层训练与验收计划_v1.1_20261020.md) 标 **Executed-Frozen**（Stop 语义被 ADR-0030 取代，TSStop 章节仅历史，R3 语义仍有效）；[V5–V7 v3.0](PES2TS_V5-V7_反应意图条件化与低维生长方案_v3.0_20261020.md) 内容升 **v3.2（2026-10-21 任务纠偏修订）**。
- 根目录 5 份战役报告加 **POST-HOC 纠偏横幅**（证据不改写，仅加指针）。
- 宪法升 **v2.8**（2026-10-21 增量）：登记 ADR-0030/FullPathNavigationContract v1 为任务语义单一真相；§6.7"完整 A→TS 与 B→TS、不跨 TS"降为 V5.1a/V4 历史教师隔离语义。
- 历史方案补横幅：V5.0–V5.2 冲刺方案、V5.1-R2 方案、PES-N V5–V7 v1.2；[单端点 IRC 生成控制器 v3](PES2TS_单端点IRC生成控制器_产品设计_v3_20261020.md) 加任务语义修订注记（TS-only Growth/q≈0 停止不再是 V5 策略语义）。
- 索引同步：根 README（2026-10-21 task correction 段）、docs 索引（新 2026-10-21 顶节 + 合同/ADR/计划行状态）、AGENT §10 进度指针、[代码地图](../design/PES2TS_CODE_MAP_v2_20261018.md)（v2.1 注记 + v52r planned 模块）。
- 注册更新：`config/registry/g_v_map.yaml` 中 `V5.2` → `executed`（旧 TS-stop 任务负结果、冻结证据、evidence 保留），新增 `V5.2-R` proposed（gates：V5.2R-D0-labels / D1-endpoint-head / T1-joint / rollout），`V5.3` gate_note 补端点停止与长度感知预算 `B=max(40,ceil(1.5*L_key/0.08))`；`plan_revision: 2026-10-21.1`；G–V 映射文档由 `infra/governance/render_gv_map.py --write` 重新生成。
- 新增文档一致性门 `infra/governance/docs_consistency.py`（`--strict`，训练前强制）+ 测试。
- 本轮仅文档/注册/工具修订；未改业务训练代码、未启动训练/QC、未触 sealed（folds 3/4 继续封存）。

## 2026-10-20 增量登记：V5–V7 v2.0 架构修订与 V5.1-R2

- 新增 [V5–V7 三阶段研究与架构修订方案 v2.0](../plans/PES2TS_V5-V7_三阶段研究与架构修订方案_v2.0_20261020.md)：V5=Geometry Policy（仅关键原子位移 + 曲线停止位置）、V6=xTB 物理响应 + MLP/CNN 修正、V7=cost-aware RL。**取代** [v1.2](../plans/PES2TS_PES-N_V5-V7架构调整与实施计划_v1.2_20261018.md) 的 V6 progress-decoder 路线；v1.2 保留为历史设计。
- 新增 [V5.1-R2 损失尺度与数据完整性修复方案](../plans/PES2TS_V5.1-R2_损失尺度与数据完整性修复方案_v1_20261020.md)：旧 V5.1 任务上的无量纲 strong Huber、τ 归一化 dead hinge、梯度占比 2%/10%、ramp/checkpoint 修复、S1 数据质量审计；验收是可靠结论，不要求晋级。
- 新增 [GeometryPolicyContract v1](../contracts/PES2TS_GeometryPolicyContract_v1.md)：冻结 `π(X_t,G) → (ΔX_K,m)`、K 定义、No-Move 曲线停止语义、在线禁止项与验证点。
- 新增 [ADR-0027](../design/decisions/ADR-0027-V5.1参考架fallback与双分母评估.md)（gauge fallback 研究门）、[ADR-0028](../design/decisions/ADR-0028-关键原子几何策略合同与V5-V7任务拆分.md)（合同/任务拆分）、[ADR-0029](../design/decisions/ADR-0029-V5.2+双门评估与封存边界.md)（监督门/物理搜索门，旧 G5.2–G5.4 保留）。
- 注册更新：`V5.1-R2`、`V5.2`、`V5.3`、`V5.4` proposed；`V5_SPRINT`、`V5_1A_SPRINT` executed；旧 `V6.0–V6.2`、`V7-A/B/C` archived。V5.1a-R1 的证据登记在 `outputs/pesn/v5_1_r1/` 与本台账，**暂不新增 executed 战役条目**（其代码/脚本尚未提交；提交并打 tag 后再注册）。G–V 映射文档已由 `infra/governance/render_gv_map.py --write` 同步；`map_version` 保持 2026-10-18.1（schema 不变），新增 `plan_revision: 2026-10-20.1`。
- 关键边界：V5.1a 已 `rejected_gate`；V5.1a-R1 无候选准入；**V5.1b 继续关闭**；不启动正式 OOF、Confirm/OOD/sealed、Fit150+。R2 不得自我批准 V5.1b；新 V5.2 不得靠改名绕过旧封存协议。
- 文档影响：根 README、AGENT、docs 索引、阶段定义、代码地图 v2.1、V5.1 方案、ADR-0026 均加修订/取代指针；历史报告、V5.1a/R1 冻结产物不改写。
- 本轮仅文档/注册修订；未修改业务代码、未启动训练/QC、未访问新真值。

## 2026-10-19 增量登记：V5 第一阶段冲刺执行完成（complete_oof_1seed）

- 按 [V5.0–V5.2 十小时方案 v1.1](PES2TS_V5.0-V5.2_十小时冲刺训练与验证执行方案_v1_20261018.md) 与 [ADR-0026](../design/decisions/ADR-0026-V5冲刺key-atom位移合同与OOF语义.md) 完成五阶段执行：prepare-audit（split 冻结/三跨度教师/冲突审计/特征/测速/G5.1）→ label-screen（六臂×1500 更新）→ recipe-recheck（Top-2×双折×三种子，A05/A12 双双稳定，胜者 A05=d0 0.05+anchor on）→ crossfit（测速阶梯降档 5fold×1seed 正式 OOF，3000 更新/折，`move_proposal_v5_draft1.parquet` 5088 行无删失，selection-exposed）→ report（封存 REFUSED 正确登记）。
- 关键实测：G5.1 pass；Oracle 静态上限 ORACLE_STATIC_OK（8/8）；A05 formal 开发级 G5.2 全部 8 项阈值通过（RMSE/zero 0.742、/classic 0.663、cos 0.841、nearTS 0.662、88.9% 优于零），verdict 保守 fail_or_insufficient 仅为 9 簇<20 簇样本量门；X0 起点记忆为主导因子（A 系全胜 C 系）；与 V4.7 负结果（MSE/zero 1.132、cos 0.180）形成对照。
- 执行中发现并修复的实现缺陷（均已提交+测试）：端点边集匹配需键级签名（仅键级变化反应）；参考块分级回退 + `native_verified_v1` 帧连续性分层（预注册阈值，实证 IRC 存档帧连续，eligible 11.7%→91.4%）；G5.4 pair 轴分段错误（key 轴混用致 Oracle 假阴性）；YAML on/off 布尔解析（报告复验 anchor 错配）；向量化损失（与循环参照 42 项等值测试）。
- 执行报告：[PES2TS_V5第一阶段冲刺执行报告_20261018](../archive_tree/40_p4_v5sprint_24h_20261018_20261021/E09_v50_v52_sprint_r3.md)；机器产物 `outputs/pesn/v5/sprint/`（gate_report、label_recipe_matrix、recipe_recheck、ablation_table、timing_probe、OOF parquet、sealed_eval 等 20 件，含 sha256 链）。
- 未完成/边界（如实）：三种子 OOF 未做（测速降档）；Confirm/OOD 封存未开启；G5.2/G5.3 正式门不发 pass（样本量门）；扩量/粗到细仅计划（scale_curriculum_next_run.json）；sprint status = `complete_oof_1seed`，不宣称 V5.2 完成。

## 2026-10-19 增量登记：ADR-0026 V5 冲刺实现与战役注册

- 新增 [ADR-0026 V5 冲刺 key-atom 位移合同与 OOF 语义](../design/decisions/ADR-0026-V5冲刺key-atom位移合同与OOF语义.md)：落实冲刺方案 §0"实现前版本化"要求；key-atom 任务/帧合同/三跨度教师/fit50 内部冲突审计/5-fold split/特征 36-29-19/M2 Star EGNN/径向 Huber 损失/OOF 语义正式登记。
- `config/registry/g_v_map.yaml` 新增战役 `V5_SPRINT`（status proposed，Stage0 冻结 split 后升 active）；渲染文档已同步（`infra/governance/render_gv_map.py --write`）。新增 `archive/v5x_configs/campaigns/v5_sprint.yaml`（冲刺 §4 冻结块 + 编排段）。
- 登记偏差：无 torch_geometric/TensorDict 依赖，以纯 torch 张量 + ptr 实现同语义合同；元素 embedding 16 维在模型侧实现（节点总宽仍 36）；历史 342 冲突对不在本轮重扫（fit50 内部检索为准）；M1/M3/M4、pre_relax、xtb_freeze 系列留后续窗口。
- 本轮开始实现代码与运行五阶段（prepare-audit/label-screen/recipe-recheck/crossfit/report，600 分钟硬截止）；实现时间不计入训练窗口；能力状态按四层纪律单列，完成前不升级。

## 2026-10-18 增量登记：十小时冲刺内容v1.1，标签优先与粗到细

- 按用户确认修订 [V5.0–V5.2十小时方案](PES2TS_V5.0-V5.2_十小时冲刺训练与验证执行方案_v1_20261018.md)，保留原文件名与G–V映射；内容版本升v1.1。六输入/标签组合、短更新预算、稀疏轮换起点与密集验证替代本轮默认四架构赛马；Top-2为配方，跨划分/三seed复核，正式OOF为单胜出配方条件任务。
- 600分钟五阶段仍为90+120+150+150+90；原30run与额外架构/损失消融移至后续实验池。新增50→200→500扩量门、请求步距条件化及粗到细对照（同总预算、同学习率日程、全预训练成本计入）、独立复盘与结果资格。
- 仅修改计划/索引/台账，不改业务代码、机器可读G–V注册、现行生产默认或权限，不启动训练/QC，不发布新运行时接口。新增CLI/YAML字段仍是待实现草案，能力状态不升级。

## 2026-10-18 增量登记：G–V 双轴映射与 V5–V7 v1.2

- 新增 [ADR-0025 G–V 双轴映射与战役注册](../design/decisions/ADR-0025-G-V双轴映射与战役注册.md)：G = 代码/物理能力，V = 训练/测试战役；V5–V7 不是新 G 阶段。
- 新增 [G–V 映射表](../design/PES2TS_G_V_MAPPING_v1_20261018.md)（由 `config/registry/g_v_map.yaml` 生成）与 [代码地图 v2](../design/PES2TS_CODE_MAP_v2_20261018.md)。机器可读源为唯一真相，禁止手改生成文档。
- 登记 [V5–V7 架构计划 v1.2](PES2TS_PES-N_V5-V7架构调整与实施计划_v1.2_20261018.md)：Proposed；V5=G3.P.0–.3、V6=G3.2、V7-A/B=G4.1、V7-C=G4.0→G4.1、M0.5/M6.5=G2.T；G4.2 发布门不变。
- 登记 V5 冲刺与 v1.2 的差异：模型别名建议 `B0–B4`、工作包保留 `M0–M9`；`d0=0.08 Å` 覆盖 v1.2 的 `0.06 Å`；`λ_cos=0.02` 为 V5.0–V5.2 专项值；`cap=0.20 Å`，legacy `0.12 Å` 仅诊断。
- V4.2–V4.7 状态统一为 `executed / negative / frozen evidence`（10-18 实现报告）；V5 主结论不得用 V4 checkpoint 初始化。

## 2026-10-18 增量登记：V5–V7 终审与 V5.0–V5.2 冲刺提案

- 新增 [V5.0–V5.2 十小时冲刺训练与验证执行方案 v1.0](PES2TS_V5.0-V5.2_十小时冲刺训练与验证执行方案_v1_20261018.md)，归属 G3.P，数据资格关联 G0/G1；V7 真实执行仍归 G2/G2.T。
- 状态 Proposed：七模块设计与终审，不覆盖 V5–V7 v1.2、现行宪法、历史报告/数据；不发布可执行 schema，不修改业务代码、guard、默认或能力状态。本轮未运行训练/QC。
- 关键提案：当前输入因果处理与标签配准分离、退化参考隔离、O(3)极向量与局部架反射处理、strict-copy主门、选择暴露与OOF权重拟合隔离、跨折隐空间限制、600分钟测速降级。工程阈值为待预注册假设。
- 索引已同步 docs/README.md；具体新接口及适用范围在实现前按宪法§12进行ADR/版本化登记，本条不使草案生效为生产规范。

> 状态：权威（文档治理）
> 层级：工作流 C2 / 主干全局
> 用途：登记每份计划/设计/报告文档的权威归属、状态与修订动作，防止并行阶梯与"第三面"再生
> 取代关系：本文持续登记；2026-10-05 当前学习主线按 ADR-0010 更新，旧日期记录保留
> 上游依赖：[开发宪法](../PES2TS_开发宪法_v1.md)、[阶段定义](PES2TS_阶段定义_G0-G3.md)
> 下游消费者：文档索引、执行投影、各阶段开发与审计
> 当前版本：v3.25 @ 2026-10-29（V5.4.1 执行完成收尾：只读最终报告 + 方案 v1.2 Executed-Frozen + ADR-0032 §6 执行附录 + registry executed；v3.24 WP0 run_matrix T3 修正；旧 V5.3-MP 记录保留）

---

## 2026-10-17 增量登记：V4.2–V4.7 实验提案 v1.1 修订

修订 [V4.2–V4.7 方案](PES2TS_V4.2-V4.7_十小时训练实验方案_20261017.md)，依据用户建议及本地 `dual_egnn`、`dual_ts_policy`、预处理/特征/训练器源码与既有 run_record 复核：模型已有梯度向量种子、质量加权链式 Kabsch、梯度单位转换和曝光记录；现存每 5k 评估为 fit 诊断、检查点保存仍固定终点文件名。新增解析梯度基线/原生标签/来源及坐标硬门，V4.3 改为 Direct / 冻结物理 skip+残差 / 优胜者辅助监督，极坐标退出首夜；补充独立中间 checkpoint、重复曝光与饱和诊断。600min 重分配，V4.7 默认 20k，仅内部曲线与预算同时支持时升 40k；保留三种评测口径与旧门。同步 docs 索引；仅文档修订、状态 Proposed，未重跑历史训练、未产生新架构性能证据、不改代码/接口/宪法/报告/生产默认，不启动 QC。

## 2026-10-17 增量登记：V4.2–V4.7 约十小时实验提案

新增 [V4.2–V4.7 约十小时训练实验方案](PES2TS_V4.2-V4.7_十小时训练实验方案_20261017.md)，按用户要求结合 V4/V4.1 成果与 GNN 原始文献细化五组实验及 V4.7 三种子定稿。记录原生直连与取消头内 0.1 Å 上限的迁移对照、内部反应组开发划分、目标/稀疏关键对条件/向量传播/容量实验、基于实测速度的 600min 封套、新旧评测标签对齐和失败预算。纠正已有 RBF/changed_flag/残差被当作新增模块、插值毒性过度归因、叉积反射问题、对端构象资格及独立 seed 权重 soup 建议。状态 Proposed；本次仅新增方案并同步 docs 索引，不发布新 schema、不修改宪法/旧协议/阈值/报告/业务代码，不训练或新增 QC；实现批次另登记数据/动作/特征/bundle ADR 与验收。

## 2026-10-17 增量登记：v4.1 WP1 因果输入合同与特征 v3

新增[ADR-0022](../design/decisions/ADR-0022-v4.1因果输入合同与特征v3.md)：依据 v4 最终报告 P01，把教师标签派生的 `is_teacher_endpoint`/`near_zero_action_mask` 移出网络输入（node_scalar 7→5 观测-only），教师标签仅保留在监督目标/损失掩码/离线评测。特征数据合同升级 `pesn_dual_ts_features_v3`（旧 `pesn_dual_ts_features_v2` 保留注册以继续读旧产物），shard 重建到 `wp3_features_v41`/`wp4_monitor/features_v41`（旧目录只读不动），训练/自由运行/评测链路统一调用同一观测-only builder。新增两条验收测试（教师标签干预、离线/在线一致性）并跑通全 pesn 套件。不声明旧模型曾依赖通道 5/6、不重训、不重跑 monitor8、不改阈值（0.01 Å、monitor8 门、`dir_mask = valid & ~near_zero` 均不变）。docs/README 增补 ADR-0022 入口；不修改宪法/方案/合同正文或历史报告。

## 2026-10-17 增量登记：v4阶段最终报告与问题复核

新增[阶段最终报告](../reports/PES2TS_v4阶段训练_最终报告与问题复核_20261017.md)，按用户要求汇总WP0–WP5-prep及WP6/WP7状态、五臂冻结门数值、14类问题、成本范围和建议验收顺序。保留历史G1–G5裁决与模型/阈值原件；本次不启动训练、QC、扩量或新计划。

补充独立只读复核确认：教师下一步动作的近零掩码进入node_scalars并送入模型，自由运行改用上一步动作；全fit50 5967非终端态中4149态至少一原子掩码不同，证据 artifacts/v4_final_report/evidence_audit.json。因此报告收窄“数据/泄漏问题已排除”的旧结论，并登记错误NLL已修复、BC/IQL采样仍未闭合、多样性诊断非因果证明、主实验7318与额外成功冒烟1次及早期失败尝试需分账。docs/README新增事实入口；不修改宪法/方案/合同或历史报告。

## 2026-10-17 增量登记：v4.1 阶段最终报告与下一阶段决策包

新增[阶段最终报告](../reports/PES2TS_v4.1阶段训练_修复输入语义与最小实验矩阵_最终报告_20261017.md)：汇总 v4.1 输入语义修复（观测-only 5 通道、ADR-0022、两条验收测试）与可信实验基建（统一采样 60/60、协议链 r0→r1→r2、曝光账目、多种子门控、arm 元组绑定），并按冻结协议完成 A/B/C × 3 种子矩阵。注册门结果 REGISTER_ABLATION（0/3 种子×3 臂四项全不满足，非边缘差距）；B 臂 NOT EFFECTIVE（中位规则）、D 跳过；C 臂增益仅中位层面成立（逐种子仅 |a|-加权 cos 一致、pooled MSE 反转）；A-vs-v4 包回归成立但归因未定（输入×采样器未分离）；v4.1 checkpoint 实测幅度收缩持续且随臂异（A 0.074/0.154、B 0.217/0.217、C 0.144/0.181）；A45 种子散布内无实质变化。附三选项下一阶段决策包（包归因 2×2 → 扩数据 → 架构增强），明确不能区分「数据不足 vs 表达不足」最终归因。同步 docs/README 入口与 AGENT §10 进度指针；不改写任何历史门审、模型、阈值、prereg、协议或旧报告。

## 2026-10-15 增量登记：双端TS训练与整体项目进度统一

用户确认最终规格后，新增[统一方案v4](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)、[ADR-0021](../design/decisions/ADR-0021-无序双端拓扑与完整双侧TS教师主线.md)、[合同v2草案](../contracts/PES2TS_双端TS教师与相容转移合同_v2.md)。明确无序完整双图、完整两侧向TS教师、逐点E/g、fit-only规范化、BC三配方、相容IQL、按门500/2k及三seed；SAC后置。建立旧证据/新任务矩阵、WP与G阶段映射、文件归属/依赖、资格/终止、重定价及历史资产规则，用户15节规格原文保留。

同步宪法v2.7 §6.7/§9.6（研究直接动作和有条件转移资格，R1–R6保持）、AGENT v3.15、阶段定义v4.5、整体发布v3.5、流程v2.4、两个README与旧训练/未来计划的取代指针。旧ADR-0020和训练v3追加当前取代说明；不改写其历史结论或报告。新接口只是设计登记，可执行validator/schema与模型能力仍待实现。文档整合完成不表示整个WP0通过；未动业务代码、运行配置、guard、数据/权重/报告，未启动训练或QC。

## 2026-10-15 增量登记：fit50 训练表征分析（BC/静态RL）

[表征分析报告](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)。BC 修复前运行发现 **σ 头硬钳位饱和缺陷**（994/994 节点超上限、梯度精确为 0、模型退化为 N(0,I) 先验平台 42.23）→ 修复为 `σ=σ_min+softplus(raw)` 并加回归测试；修复后 50/150 epoch NLL −66.7/−78.4 单调下降（每原子 log-density +4.99 vs 先验 +2.72、oracle +7.10）。**方向余弦 0.163（移动原子 0.129）**：NLL 在该动作尺度（u 半径均值 0.098）下方向可学信号仅 0.2%，为计划 §7.1 预登记的辅助方向损失版本提供依据（不静默改配方）。IQL 真实数据 3,000 更新：损失收敛、Q/V 有限、**AWR ESS≈均匀（255.9/256）→ 重加权无信号**、V-MC MAE 1.37 如实报告；训练器特征缓存修复 ~7× 提速。新增 `evaluate_direct_bc.py`、`diagnose_direct_bc.py`、`train_direct_iql.py`。全部为 fit50 表征（非正式配方/三 seed）；无新增 QC/真值访问；宪法/guard/生产默认未改。

## 2026-10-15 增量登记：Direct 批次 1–6 实施

实施计划v3.4 §11.11、[批次 1–6 实施记录](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)。真实 RL 前业务代码落地：WP0 `pesn/contracts/direct.py`+`offline/splits/direct_freeze.py`（真实 split 冻结：fit 4,964 组/隔离 29/14/3/6 selection）；WP5a `generation/planning/direct_mdp.py`+`direct_environment.py`（奖励手算表/状态充分性）；WP1 `integration/acp/direct_observation.py`+`offline/data/direct_preprocess.py`+`direct_dataset.py`+`archive/v5x_scripts/campaign_oneoffs/prepare_direct_data.py`（**fit50 50/50 完成：3,612 转移、3,662 QC、0 失败、3.51h 真实执行、验收 pass，无进展失败终端 shaping 语义修复并以零 QC refresh 重放**）；WP2 `features/direct_graph.py`+`models/{egnn,direct_policy,direct_critics}.py`（概率合同 float64 Jacobian 1e-6/等变/逆变换）；WP-INFRA1 `offline/training/{device,direct_loader,performance}.py`；WP3 `direct_bc.py`（完整 fit50 GPU 3-epoch 冒烟 NLL 42.2）；WP7a `generation/planning/direct_candidates.py`；WP4 `direct_iql.py`。全仓 2051 测试通过；truth guard 全绿（未扩 allowlist）。**校准信号**：goal 12/50、budget 21、no-progress 17；a_max=0.2 投影几何可达 54% 触发 §6.1 校准决策（待评审重建）；500 组定价 70.2h 串行/35.1h 二路/17.5h 四路（p90）。未完成：a_max 决策与重建、fit500/2k 正式数据、三 seed 正式训练、严格链、SAC。所有新能力按四层纪律标注；宪法/guard/历史产物未改。

## 2026-10-15 增量登记：GPU环境建立与P0/P1执行

实施计划v3.3 §11.10、[GPU环境与磁盘预算执行记录](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)。按§11.9顺序执行：磁盘预算GO（E:26G可用，稳态余~18.5G/峰值~15G≥10G保留线；实测新环境5.8G、E:余量不变——VHD存在~25G已分配块复用）；冻结CPU环境依赖清单（SHA256落盘）。新建`pes2ts-gpu`（Python 3.12.15，torch **2.14.1+cu130**官方wheel，与CPU环境同核心版本；numpy/pandas/pyarrow/pyyaml对齐；`--no-cache-dir`）。P1验证通过：CUDA可用、4060Ti capability(8,9)、BF16支持、小张量matmul/autograd/optimizer与合成变长图批次前反向/优化步全在cuda:0且梯度有限；跨环境同seed冒烟数值一致。WP-INFRA0交付：`scripts/probe_direct_training_env.py`（只读探针+显式GPU代表批次子命令，缺CUDA明确失败）、`archive/v5x_configs/pesn/direct_infra_v1.yaml`（python_path/锁hash回填，严格loader属WP-INFRA1）、[GPU探针JSON](fixtures/pes2ts_gpu_env_probe_20261015.json)与双环境freeze。

未迁移磁盘/清理pip缓存/改`.wslconfig`/动CPU与ACP环境/改业务代码/运行训练QC；P2 device全链路依赖WP5a→WP1→WP2；加速倍数与并发对照未测量。图批次smoke吞吐不作为加速声明。

## 2026-10-15 增量登记：WSL GPU运行环境实查

实施计划v3.2 §11.9、ADR-0020 v1.3；AGENT v3.12及两个README同步。用户明确WSL主运行环境，查得Ubuntu24.04.2/WSL2、32线程、memory56GB/swap0；历史训练解释器torch2.14.1+cpu，但CUDA驱动cuInit成功且发现一张4060Ti。新增`scripts/probe_wsl_gpu.py`与[只读WSL证据](fixtures/pes2ts_wsl_gpu_probe_20261015.json)。E盘约25.7GiB空闲并承载WSL VHD，计划显式防止误读guest空闲；登记独立GPU环境、业务device迁移、9p缓存、主客内存及分阶段性能测量。未安装依赖、执行GPU模型计算/训练/QC、修改系统配置或迁移/清理文件。

## 2026-10-15 增量登记：多核/GPU基础设施规划

[实施训练计划v3.1](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)新增§11.3–11.8，[ADR-0020](../design/decisions/ADR-0020-EGNN直接位移与BC-IQL-SAC研究主线.md) v1.2。只读核查本机7950X 16物理核/32线程、4060Ti 8188MiB、当前可用内存约16.7GiB；两Windows解释器未发现torch，WSL访问与磁盘核查失败。[资源快照](fixtures/pes2ts_infra_probe_20261015.json)区分瞬时负载与未测历史训练。

新增单GPU learner、CPU loader/独立episode与ACP全局QC资源分工；safe_start 2×2线程、条件并发对照、轮屏障/幂等/恢复、数值与AMP验证、峰值内存/显存/磁盘及吞吐测量。追加WP-INFRA0–3和Gate-INFRA，回填预算后放行扩量。同步根README、AGENT v3.11和docs索引。本次仅改计划/指针和只读证据，未安装依赖、更改系统或执行配置、停止进程、修改业务训练代码/guard/宪法、访问真值或运行训练/QC；不声明已获得加速。

## 2026-10-15 增量登记：BC/IQL/SAC 直接位移研究方案

本日审核后进一步形成[实施与训练计划v3](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)，取代v2的下一步实施安排。明确2k独立组主训练、50/500小试、fit12双初始化SAC；登记文件级代码修改、前置共享推进器/严格候选桥、逻辑预算与删失、固定失败基础回报、无量纲每维熵、训练超参/实验矩阵/预算和验收。新增[候选元数据审计](fixtures/pes2ts_direct_training_input_audit_20261015.json)及`archive/v5x_scripts/campaign_oneoffs/audit_direct_training_inputs.py`：旧5k为4,994组、17组历史开发替补交叉，剩4,977候选；14个组多族标签/3个成员缺有效族标签仍待正式闭合。核查仅涉及名单/分类元数据，未读IRC/TS几何、未训练/QC。ADR-0020更新为v1.1 Proposed，根README/AGENT/docs索引同步；宪法、guard、执行配置与历史报告保持。

本日后续整合为[EGNN完整训练方案v2](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)，登记[ADR-0020草案](../design/decisions/ADR-0020-EGNN直接位移与BC-IQL-SAC研究主线.md)。用户确认EGNN主模型；v2承接v1并细化概率动作、主线数据规模、fit/monitor/dev/sealed用途、奖励、训练配置、critic校准、真实费用、小试/对照与WP0–7。更新根README、AGENT和索引的下一步研究指针；旧报告/模型/配置保持。全部新增WP仍planned，不改变宪法、真值guard、生产默认或已验收能力。

新增 [IRC→BC→IQL→SAC直接位移研究方案](../archive_tree/30_p3_v4x_20261015_20261018/E07_v40_v41_input_semantics.md)，状态 Proposed，承接用户明确的 MDP、IRC 邻帧、直接原子位移与三阶段学习方向。设计第一版纯位移/单点观测环境，使专家与真实交互共享动作/转移语义；横向松弛留作独立环境。细化专家制备、奖励与终态、等变概率密度、IQL expectile/优势加权、SAC soft critic 校准、replay及冻结 iid/family严格评测。WP0 在实现前登记新接口/真值用途边界；本次仅新增计划并同步索引，未变规范、默认、能力、业务代码或启动训练/QC。

## 2026-10-09 增量登记：自适应路径生长研究提案

新增 [RL 自适应路径生长与 IRC 验证研究方案 v1](../archive_tree/20_p2_pesn_20261005_20261014/E06_light_control_unified_residual.md)，状态 Proposed，归属现有 G2.T/X 与 G3.2/G4。依据首批 47 个训练 episode、开发 46 组三组对照与 156 配对分支，提出解除固定 lambda/driver 同步推进限制及新 on-policy 探索入口，保留物理/身份/预算与真值隔离边界。

提案区分自主轨迹、候选路径与严格 TS/IRC；包含真实梯度横向松弛、fit 配对监督、四组消融、22小时24分/11040请求的小包建议以及额外严格验证/训练全成本。新接口与默认变化在实施前沿既有架构流程登记。同步 docs 索引；本次未修改业务代码、历史报告/模型或启动计算，不将方案记为能力验收。

## 1. 治理原则

1. **单一主干编号**：程序进度只用 `G0/G1/G2/G3/G4`；工作流用 `C/R/X`。禁止再发明新字母阶梯。（G4 于 2026-10-03 新增，见 §9。）
2. **一文档一职责**：每份文档只对一个领域权威；其余引用它，不重复。
3. **状态头强制**：每份 plan/design 顶部加状态块（模板见 §4）。
4. **取代登记**：被取代的文档不删，加"已并入 X"注记。
5. **报告只读**：报告是历史证据，标"当前/作废"，永不改内容。
6. **一切新努力先登记主干**：新工作必须声明属于 G# 或 C/R/X，否则不立项。

---

## 2. 权威文档（2026-10-08 同步RL纠错与下一轮实施指针）

| 文档 | 权威领域 |
|---|---|
| `PES2TS_开发宪法_v1.md`（docs 根） | **规范根（SSOT）**：身份、红线 R1–R6、政策 P1–P5、接口注册表、阶段/命名、评测与修订；冲突以本文件为准 |
| `plans/PES2TS_阶段定义_G0-G3.md` | 阶段与边界定义（唯一来源） |
| `plans/PES2TS_整体开发与发布方案_v2.md` | 项目级开发与发布主方案 |
| `plans/PES2TS_PES-N未来开发计划_v2_20261005.md` | 当前未来路线的算法/数据/模型实施细化；规范服从宪法，阶段服从阶段定义 |
| `plans/PES2TS_统一残差决策与G2有限回退实施方案_v1_20261007.md` | 统一设计与A/B/C fixture基线：共享模型/残差/Q、真实RL优先、G2单步与AB4独立门；真实round0及对照资格限制见Demo24与下一轮纠错方案，修复/收益待实施 |
| `plans/PES2TS_IRC20k与RL2000下一阶段详细方案_v1_20261008.md` | **当前扩量执行细化v1.0，planned**：审核补修、独立反应计数、IRC20k/新RL2000嵌套批次、跨反应支持、全成本预算和封存评测 |
| `design/decisions/ADR-0019-IRC20k与RL2000分阶段扩量.md` | Proposed规划：承接ADR-0018并局部更新规模/预算；新接口、能力和训练另验收 |
| `plans/PES2TS_RL下一轮代码修复训练与调整方案_v1_20261008.md` | **上一轮纠错算法细化v1.1**：第一批BC模式修复与纠错模型证据成立；四项审核缺口未关闭；扩量由新方案承接 |
| `plans/PES2TS_Demo24_真实RL闭环与对照实施方案_v1_20261007.md` | round0已运行；258转移/51探索/369模型非零响应证据保留。2026-10-08审查发现BC实际CQL、同权重与Q标签门限制；不能作纯BC/CQL或非零Q收益证据；新一轮由纠错方案承接 |
| `design/decisions/ADR-0018-RL纠错与动作支持研究计划.md` | Proposed规划登记：完整状态/动作支持、成对监督与新合同草案；正式schema注册和能力验收待实施 |
| `design/decisions/ADR-0017-统一残差决策与G2有限回退.md` | Accepted规划：局部取代ADR-0015近期顺序，承接ADR-0016回退门；新增合同仅草案 |
| `plans/PES2TS_轻量控制与RL衔接计划_v1_20261007.md` | 研究入口和历史v1合同保留；近期实施顺序及合同扩展服从ADR-0017/统一方案，正式门引用权威根 |
| `plans/PES2TS_G2_AB4_ORCA驱动xTB约束优化试点方案_20261007.md` | 当前G2优化器增量：4点成对试验、ACP硬约束/物理单点与共享预算有限回退；设计完成，未实施 |
| `design/decisions/ADR-0016-ORCA驱动xTB硬约束优化试点.md` | Accepted：保留原生基线，外部xTB/ORCA备选为新配方；请求/收据/混合结果草案，未升级能力 |
| `design/decisions/ADR-0015-G2稳定底座与轻量RL研究入口.md` | Accepted：研究原型入口与正式能力门分开，沿已有执行器/产品归属；R1–R6和正式出口保持 |
| `plans/PES2TS_G3_P1_IRC教师预训练与模型版本计划_v1_20261006.md` | 当前第一期训练实施细化：G3.P/G3-P1、版本、数据/标签/模型/科研门；阶段与规范分别引用权威根 |
| `design/PES2TS_预测器产品与G3代码模块划分_v1_20261007.md` | 当前G3-P1产品/文件/接口/测试实施范围：pesn单一业务根与runtime/offline隔离 |
| `design/decisions/ADR-0014-预测器产品归属与G3代码范围.md` | Accepted：部分取代ADR-0013目录安排，保持训练版本与正式门；模块/schema/guard待实现 |
| `contracts/PES2TS_PESN_IRC教师数据与模型包合同_v1.md` | 已登记教师/run/bundle接口草案；正式schema/guard/validator待实现验收 |
| `design/decisions/ADR-0013-G3并行IRC预训练与模型版本体系.md` | Accepted：G3.P与G2并行、版本/隔离边界，保留正式决策/闭环门 |
| `design/decisions/ADR-0010-PES-N反应状态价值与STOP-MOVE统一决策.md` | Accepted：PES-N 方向及规范同步，未声明实现或生产切换 |
| `design/decisions/ADR-0011-三模块产品架构与统一可视化.md` | Accepted：三模块与横向可视化产品方向，schema/UI/能力另验收 |
| `design/PES2TS_三模块与可视化产品架构_v1_20261005.md` | 当前产品架构细化：组件复用、弱输入、控制/执行/UI责任与分期验收；规范服从宪法 |
| `design/PES2TS_Classic图论驱动与xTB原生约束扫描设计_v1_20261006.md` | 当前Classic算法设计：关键原子初猜、ACP/xTB逐点优化、合同与科学边界；实现待验收 |
| `plans/PES2TS_G2_AB3功能整合与原生扫描改造方案_20261006.md` | 当前G2-AB3实施设计：功能整合、跨仓缺口与文件级工作包/验收 |
| `design/decisions/ADR-0012-Classic图论驱动与xTB原生约束扫描.md` | Accepted设计方向；具体schema为草案，生产能力和默认不升级 |
| `design/decisions/ADR-0001-统一执行后端接缝.md` | 执行层统一决策（部分条款被 ADR-0002 取代） |
| `design/decisions/ADR-0002-计算后端统一经ACP执行.md` | 计算后端统一经 ACP 执行（部分取代 ADR-0001） |
| `plans/PES2TS_ACP执行统一与旧代码清理方案_20261003.md` | G2.4 执行统一实施计划（X1′–X5′） |
| `plans/PES2TS_G2后续开发方案_Classic到Rank到Gen_20261003.md` | 当前 G2 工作包与实验设计；阶段定义仍以阶段权威文档为准 |
| `plans/PES2TS_G2_ACP能力补齐与联合验收计划_20261003.md` | ACP 跨仓能力缺口、请求/产品草案与联合验收 |
| `plans/PES2TS_G2_PESG收紧算法迭代方案_20261003.md` | G2 数学与算法细化；不替代阶段定义 |
| `plans/PES2TS_G1_G2边界审计与补齐任务_20261003.md` | 本次边界抽样审计与补齐任务；实际边界定义仍在阶段文档 §3 |
| `plans/PES2TS_G2_下一批算法调整与测试方案_20261003.md` | 下一批 G2 算法核心 + 测试批次方案（批次号 G2-AB1：分支稳定与验证接通）；实施状态以能力证据为准 |
| `plans/PES2TS_完整开发流方案_整合版_v1.md` | 流程总纲（G0–G4 阶段流、依赖图、里程碑、文档地图）；指向各阶段方案 |
| `AGENT.md`（仓库根） | **宪法执行投影**：红线 ID 摘要、操作性规则、架构变更审查协议（非独立规范；分歧以宪法为准） |
| `plans/PES2TS_文档修订台账.md` | 本文档治理 |
| `plans/PES2TS_计数与标定台账.md` | config `TODO: calibrate`（待建） |

---

## 3. 文档修订动作表

### 3.1 plans/

| 文档 | 新状态 | 修订动作 |
|---|---|---|
| [IRC20k与RL2000详细方案](../archive_tree/20_p2_pesn_20261005_20261014/E06_light_control_unified_residual.md) | 当前扩量v1.0；planned | 2026-10-08新增：独立组计数、审核补修/回放/跨反应支持、两条扩量线、配方/迁移/指标/完整预算/封存评测；新增规划JSON与文档校验 |
| [PES2TS_RL下一轮代码修复训练与调整方案_v1_20261008.md](../archive_tree/20_p2_pesn_20261005_20261014/E06_light_control_unified_residual.md) | 上一轮算法细化v1.1；部分实施，审核未全通过 | 2026-10-08新增第一批证据/四项缺口与新扩量承接说明；原规划正文和历史产物保留 |
| [PES2TS_Demo24_真实RL闭环与对照实施方案_v1_20261007.md](PES2TS_Demo24_真实RL闭环与对照实施方案_v1_20261007.md) | round0历史实施与纠错指针 | 2026-10-08增加当前审查说明；旧产物/报告不改写，纯BC对照声明按新证据限定 |
| [PES2TS_G3_P1_IRC教师预训练与模型版本计划_v1_20261006.md](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md) | 当前第一期训练方案v1.1；设计完成 | 2026-10-07细化预测器B0–B7文件/接口/依赖/验收；G3.P及模型身份保持；未训练 |
| [PES2TS_PES-N未来开发计划_v2_20261005.md](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | 当前未来开发计划 | 2026-10-05 同步规范；STOP监督→残差→离线Q→冻结闭环；新增合同草案/系统验收，代码不变 |
| [PES2TS_G0-G4整体开发框架修改方案_v1_20261005.md](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | 历史提案，已被 PES-N 取代 | 保留原文；当前模型主线及阶段安排改由 PES-N 计划与 ADR-0010 定义 |
| [PES2TS_拓扑约束TS接近度与位移联合学习方案_v2_20261004.md](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | 历史提案，已被 PES-N 取代 | 距离/直接位移改为辅助任务；保留原数学/标签论证与取代指针 |
| [PES2TS_统一价值模型与搜索排序一体化发展方案_v1_20261004.md](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | 历史提案，最新由 PES-N 承接 | 当前以协议条件化 p/C/Q 和 STOP/MOVE 统一；旧提案链保留 |
| `../PES2TS_开发宪法_v1.md` | 权威（SSOT，内容 v2） | 2026-10-05 同步 PES-N；R1–R6 原文保留，模型/阶段/接口/评测更新 |
| `PES2TS_阶段定义_G0-G3.md` | 权威（内容 v4） | 2026-10-05 G1 化学编译、G2 底座、G3 STOP/残差、G4 离线 Q/闭环；历史状态保留 |
| `PES2TS_整体开发与发布方案_v2.md` | 权威（内容 v3） | 2026-10-05 共享内核/宿主、合同兼容与当前发布门；旧版精确归档 |
| `PES2TS_G2后续开发方案_Classic到Rank到Gen_20261003.md` | G2 细化，后续学习被取代 | G2 工作保留，新增 PES-N 当前范围指针 |
| `PES2TS_G2_ACP能力补齐与联合验收计划_20261003.md` | 配套开发方案 | 新增；能力盘点不等于已冒烟，8 个联合任务仅是任务 ID |
| `PES2TS_统一开发顺序与阶段验收.md` | 历史 | 顶部加"已并入 G0–G4"；S7 处注"demo 降级为 G2.T" |
| `PES2TS_双项目开发与Demo方案.md` | 参考 | 保留定位/指标；阶段表指向主干 |
| `PES2TS_扫描规划谱系合并方案_20260930.md` | 参考(ADR) | 顶部加"已并入 G2.4 / X 工作流" |
| `PES2TS_第二轮修改最终方案_仅完全成断键_20261002.md` | 参考 | 顶部加"已并入 R 工作流（R0–R4）" |
| `PES2TS_图论立体先验与单端协同延续优化方案_v2_20261002.md` | 参考 | 顶部加"已并入 R 工作流（R0–R4）" |
| `PES2TS_逐步实施与验证方案.md` | 历史 | 顶部加"历史参考" |
| `PES2TS_ACP执行统一与旧代码清理方案_20261003.md` | 执行方案 | 新增登记；实现 ADR-0002，部分取代 ADR-0001 的 X1/X2 机制（X1′–X5′，planned） |
| `PES2TS_完整开发流方案_整合版_v1.md` | 权威（流程总纲，内容 v2） | 2026-10-05 共享内核与两入口、依赖、G2 关键路径与 ACP 优先级 |
| `../../AGENT.md`（仓库根） | 执行投影 v3 | 2026-10-05 同步宪法内容 v2/阶段 v4；非独立规范 |
| `PES2TS_G2_下一批算法调整与测试方案_20261003.md` | 批次方案（G2-AB1） | 新增；把 PES-G 的 A/B/G/H 包与根因报告 §10 P0/P1 细化为可实施/可测工作包（WP-1…WP-6），范围锁定 PES2TS 侧算法核心 + 测试 |

### 3.2 design/

| 文档 | 新状态 | 修订动作 |
|---|---|---|
| [decisions/ADR-0019-IRC20k与RL2000分阶段扩量.md](../design/decisions/ADR-0019-IRC20k与RL2000分阶段扩量.md) | Proposed（详细规划已登记） | 2026-10-08新增；反应计数/分批、跨任务用途和支持适用、全成本预算；不变更正式阶段/权限/能力 |
| [decisions/ADR-0018-RL纠错与动作支持研究计划.md](../design/decisions/ADR-0018-RL纠错与动作支持研究计划.md) | Proposed（规划已登记） | 2026-10-08新增；接口、支持域、回放与成对监督的条件/边界登记；实现前正式schema及规范同步，当前不升级能力 |
| [decisions/ADR-0010-PES-N反应状态价值与STOP-MOVE统一决策.md](../design/decisions/ADR-0010-PES-N反应状态价值与STOP-MOVE统一决策.md) | Accepted（规划） | PES-N 共享反应状态/动作价值；同步规范，能力验收另行执行 |
| [decisions/ADR-0009-G阶段下的统一模型开发框架.md](../design/decisions/ADR-0009-G阶段下的统一模型开发框架.md) | 历史 Proposed，已由 ADR-0010 取代 | 保留原正文与当时状态；新增当前取代指针，模型与阶段主线按 PES-N |
| [decisions/ADR-0008-拓扑约束下的距离与位移联合预测.md](../design/decisions/ADR-0008-拓扑约束下的距离与位移联合预测.md) | 历史 Proposed，已由 ADR-0010 取代 | 保留原正文与当时状态；新增当前取代指针，模型与阶段主线按 PES-N |
| [decisions/ADR-0007-统一价值模型与搜索内生选点.md](../design/decisions/ADR-0007-统一价值模型与搜索内生选点.md) | 历史 Proposed，已由 ADR-0010 取代 | 保留原正文与当时状态；新增当前取代指针，模型与阶段主线按 PES-N |
| `PES2TS_PES-C到PES-G架构与迁移方案_v1_20261004.md` | 原生优化实施参考 | 控制/原生优化分工由 ADR-0010 承接；学习顺序被 PES-N 取代，生产迁移仍待验收，正文保留 |
| `PES2TS_PES-C-G架构审核与创新性可行性分析_20261004.md` | 审核报告（只读） | 2026-10-04 核查当前代码与公开一手文献；提出验证/标签、逐步几何反馈、数学定义、对照和创新性修改建议；不取代原方案/ADR，不使规范修订生效，不改变生产默认或能力状态 |
| `decisions/ADR-0006-ORCA原生约束优化与控制策略分离.md` | 迁移实现待验收 | 2026-10-05 方向由 ADR-0010 承接；正式合同/默认切换仍需证据；旧记录保留 |
| `G1_v2_补全实施总方案.md` | 参考 | 加"已并入 L0–L4 / X" |
| `G1_v2_L0到G2扫描策略设计.md` | 参考 | 保留 |
| `G1_v2_ORCA扫描模式识别与计划.md` | 参考 | 保留 |
| `G1_v2_一维优先与xTB二维成本策略.md` | 参考 | 保留 |
| `G1_v2_产物成键逆向扫描优先策略.md` | 参考 | 保留 |
| `G1_v2_方向无关成键锚点与双向扫描策略.md` | 参考 | 保留 |
| `G1_v2_多成键与少成键方向对比.md` | 参考 | 保留 |
| `G1_v2_成断键扫描方向选择可视化.html` | 参考 | 保留 |
| `G1_TS_IRC_映射与反应归簇实现方案.md` | 参考 | 保留（P1/P2 设计） |
| `PES_GENERATION_图论扫描策略选择器设计_v1.md` | 参考 | 保留（规划面权威设计） |
| `decisions/ADR-0001-*.md` | 权威 | 头部已注：执行本地化条款 + X1/X2 退出条件被 ADR-0002 部分取代；接缝/计划/记录/词表仍有效 |
| `decisions/ADR-0002-*.md` | 权威 | 新增登记；计算后端统一经 ACP 执行（部分取代 ADR-0001） |

### 3.3 contracts/

| 文档 | 新状态 | 修订动作 |
|---|---|---|
| `PES2TS_contracts_v1.md` | 参考 | 结果平面字段字典；补注 v2 规划平面另见 ADR/阶段定义 |
| `PES2TS_ACP字段映射_v1.md` | 参考 | 保留；补注：`XtbPathSearch` + `pes2ts_xtb_path_request_v1` 将扩展本映射（见 ACP 执行统一方案附录 A） |
| `PES2TS_数据规范与ACP对接优化方案.md` | 参考 | 保留 |

### 3.4 demo/

| 文档 | 新状态 | 修订动作 |
|---|---|---|
| `PES2TS_demo24_反应挑选与复核方案.md` | 参考 | 概念改名"G2.T 小批测试集规范" |
| `PES2TS_Demo评估指标_v1.md` | 参考 | 概念改名"G2.T 小批测试指标" |
| `PES2TS_Demo实现审核与架构解读_20260930.md` | 历史 | 加注 |

### 3.5 reports/（只读历史）

- 全部保留，**永不修改内容**；顶部加"当前阶段=G2"指针。
- `outputs/.../replay_summary.json`（17:27 批）及引用它的报告 → 标**作废**，以 strict 重跑为准。
- `PES_generation_多坐标约束学习_ORCA能力与数学方案_20261001.md` → 实为**设计方案误置于 reports/**；2026-10-04 加**顶部指针**（不改正文，符合"报告只读"）声明其"学一条目标曲线/联合路径"目标**非当前 PES-G 路线**；待 C2 归位到 `design/archive/`。

---

### 3.6 退役（Retire）动作

自 2026-11-22 起，台账新增"退役"动作类型（ADR-0035）。登记格式：

| 日期 | 批次 | 原路径 | 档案条目 | 恢复锚点 | 备注 |
|---|---|---|---|---|---|

- 退役 = `git rm` + 结论已入档案树 + tag/bundle 快照 + 本台账登记；四条件缺一不可。
- 逐条流水见 `docs/infra/doc_cleanup/20261121/RETIRE_LOG.md`；本表只登记批次级摘要。
- 2026-11-22：standard 档 D1+D2 共 **107 份**退役（D1 56 / D2 51），锚点 `pre-doc-purge-20261121`。

## 4. 状态头规范

```markdown
> 状态：权威 | 参考 | 已取代 | 历史
> 层级：主干 G# / 工作流 C/R/X
> 取代关系：被 X 取代 / 已并入 Y
> 上游依赖：...
> 下游消费者：...
> 当前版本：vN @ YYYY-MM-DD
```

---

## 5. 阶梯映射（防复活第三面）

见《PES2TS_阶段定义_G0-G3.md》§5。任何旧阶梯编号出现时，必须同时给出其对应的 G#/工作流。

---

## 6. 执行状态

- [x] 建立权威文档（阶段定义 / 主方案 / ADR-0001 / 本台账）
- [x] 为关键计划文档加状态头（统一开发顺序 / 谱系合并 / 两份 20261002）
- [x] 更新 `docs/README.md` 索引
- [x] 登记 ADR-0002 与《PES2TS_ACP执行统一与旧代码清理方案_20261003》（2026-10-03，含取代关系）
- [x] `docs/README.md` 索引核验：已含 ADR-0002 与新方案链接（2026-10-03）
- [x] 新增 G2 Classic→Rank→Gen 细化方案及 ACP 能力配套计划；同步阶段/主方案/执行方案与索引（2026-10-03）
- [ ] 建立《计数与标定台账》（C2 后续）
- [x] 修订 PES-G 数学方案、G1 边界审计与 ACP 增量；按 HEAD 3a5c875 区分已实现客户端和未验证能力；同步阶段/主方案/Classic 与索引（2026-10-03）
- [ ] reports 顶部"当前阶段指针"（批量，C2 后续）
- [x] 新增《完整开发流方案（整合版）》与仓库根 `AGENT.md`；阶段定义升 v3 并新增 G4；同步索引（2026-10-03，见 §9）
- [x] 新增《G2 下一批算法调整与测试方案（G2-AB1）》；同步台账与索引（2026-10-03，见 §10）
- [x] 建立《PES2TS 开发宪法 v1》为规范根（SSOT）；`AGENT.md` 降级为执行投影；完成全盘归一化裁决（2026-10-04，见 §11）
- [ ] 提交 CI 文档权威 lint（状态头 / 单权威 / AGENT↔宪法对齐）（C2 后续，见 §11.4）
- [ ] 阶段定义文件重命名 `_G0-G3` → `_G0-G4` 并同步全部入链（独立受审改动，见 §9）
- [ ] 多坐标学习方案归位 `design/archive/`（C2 后续）

## 7. 本轮设计修订裁决（2026-10-03）

- 阶段编号仍为 G0–G3、工作流仍为 C/R/X；Classic/Rank/Gen 是算法路线，ACP-G2-01…08 是联合任务 ID。**（阶段编号与 Gen 位置已由 §9 升级为 G0–G4；本行其余内容继续有效。）**
- G2 必须完成规则候选→严格验证与留数；G3 再训练 ranking，Gen 排在 Rank 之后。
- 24 条“跑通”细化为全输入可审计终态，成功、拒绝、部分路径分列；≥1 严格生成目标 TS 保留为工程最低门。
- G3 规模门从“1000 有效路径”改为“1000 冻结输入完整漏斗 + 实际有效路径/标签覆盖”，防止选择性排除失败。
- ValidationResult 不回流当前推理/valid/test 调参；允许隔离导出 train 标签。Demo24 保留旧 split 记录并增加开发污染标记，不再承担独立泛化结论。
- 活动事件 F/B、order_changed 仅归档、ACP 唯一执行后端、旧产物只读等既有约束继续有效。
- 本轮仅设计文档更新；没有把 ACP 部分接线、真实冒烟、TS 科学验证或模型训练标为完成。

## 8. PES-G 数学与边界修订（2026-10-03）

- 新增 [PES-G 方案](../archive_tree/10_p1_baseline_20260925_20261004/E02_g1_mapping_g2_classic_demo24.md)：取代粘贴草案中质量加权防 H 滑移、测地距离保拓扑、谱 barrier/同构投影保证、强制单 irrep、VRI 泛化及“RMSD-PP/NT2 是带优化”等表述。采用有条件的 KKT 分支理论与可测试假说，不宣称全球收敛。
- 新增 [G1→G2 审计](../archive_tree/10_p1_baseline_20260925_20261004/E02_g1_mapping_g2_classic_demo24.md)：历史 gate/白名单对账 + 五个确定性样本，不冒称全量复审。现有映射与队列筛选都有真值来源，替换“端到端真值独立”结论。
- 阶段文档 §3 改为：G1 交方法来源和证据状态，unknown 合法；G2 选方法后经 ACP 起点准备。边界 v2/旁车待实现，旧 export v1、旧 gate 和数据不覆盖。
- ACP 计划 §2.1/§9 复用已存在的 OrcaGradient 客户端、SVD、曲率及候选模块；原生键级产品提前为 P1，键级导数仍为独立可选能力；ACP 部署/真实冒烟本次未核查。
- 约束分支、受驱动轨迹、NEB/string 三类方法按各自资格门生产帧，共享严格精修验证；历史直调实验脚本保持归档。
- 同步 Classic/主方案/索引；只新增设计和只读审计/代数证据，没有修改生产算法、启动 QC 或改变科学成功状态。

---

## 9. 完整开发流整合与 G4 新增（2026-10-03）

- 新增 [完整开发流方案（整合版）](PES2TS_完整开发流方案_整合版_v1.md)：G0–G4 阶段流总纲、双轨/三工作流、依赖图、里程碑、文档地图。
- 新增仓库根 [`AGENT.md`](../../AGENT.md)：受保护不变量（ACP 唯一后端、真值隔离、活动事件范围、三类路径方法分开、生成/排序分离、旧产物只读等）、数学工具证据边界、**架构变更审查协议**。
- **阶段定义升 v3**：新增 **G4 机理驱动定向生长（Topologically Constrained Path Growth）**；原 `Gen`（排在 Rank 之后）升为独立阶段 G4。§7 中"阶段编号仍为 G0–G3"自本版起改为 **G0–G4**。
- 文件名 `PES2TS_阶段定义_G0-G3.md` 保留历史名以兼容既有链接，内容已扩展至 G0–G4；**重命名至 `_G0-G4` 作为独立的受审改动另行推进**。
- 本版仍为设计/治理层：未实施新算法、未启动 QC、未改变科学成功状态。

---

## 10. G2-AB1 下一批算法调整与测试（2026-10-03；2026-10-04 宪法对齐修订 v2）

- 新增 [G2 下一批算法调整与测试方案](../archive_tree/10_p1_baseline_20260925_20261004/E02_g1_mapping_g2_classic_demo24.md)：批次号 **G2-AB1**，范围锁定 **PES2TS 侧算法核心 + 测试**，不新增主干阶段。
- 工作包：WP-1 执行身份命名空间与内容寻址梯度复用（对应 strict `CACHED_GRADIENT_INPUT_MISMATCH`）；WP-2 相对上一接受帧的分支约束/释放/分级局部性（对应校正阶段大位移）；WP-3 起点准备证据化与结构化失败；WP-4 梯度排名接入验证入口并允许部分路径候选；WP-5 严格 landing 身份分级；WP-6 代数反例固化为仓库测试；WP-7（v2 新增）R5 成本账本 / R6 分裂防火墙 / 数据飞轮接口固化。
- **v2 宪法对齐（2026-10-04）**：全文改为引用宪法 SSOT（R1–R6 / P1–P5 / §5–§11），不新增规范；命名改用 `G0–G4` + 学习级 `L-G*/L-R*` + M0–M5 声明投影；WP-2 增加 `A(H)`/分支证据；WP-4 分离 basin-entry 与 verified TS；WP-7 落地 R5/R6；新增 §5 Preparation Layer 诚实声明、§7 决策层回放（P3，非逐位）与 `J_G = P_basin − λ·C_xTB/C_ref` / `R_oracle(H)` 报告口径；§8 架构审查按宪法 §12 重写。
- 与 PES-G 的 A/B/G/H 包、根因报告 §10 的 P0/P1 条目对齐；`evaluation_id` 改名对齐数据链身份（AGENT §5 / 宪法 P1），冲突拒绝保留。
- **离线实施（2026-10-04，V0 门通过）**：WP-1…WP-7 全部落地（实现 + 测试一体；改动文件与新测试清单见 `.omo/evidence/task-10-pes2ts-g2-ab1.txt`）。新增接口按 P1 只固定存在性与校验并登记宪法 §9.6 + [ADR-0003](../design/decisions/ADR-0003-G2-AB1接口登记.md)：`endpoint_method_evidence_v1`（拟定）、`pes2ts_execution_identity_v1`（评估身份命名空间）、`pes2ts_gradient_seed_proposals_v1`（验证入口唯一候选来源）、`pes2ts.path_provenance.v1`（completed_interval 报告字段 + `preparation_layer_status=absent`）、成本账本/`label_state` 七态/四层 provenance/分裂防火墙守卫（`pes2ts_core/flywheel.py`）。四层状态：离线新能力至多 `fixture_passed`；V2/V3 真实引擎与科学评测未运行，保持 `implemented`（无环境时 `blocked`）。
- 四层状态纪律不变：本批完成至多把离线部分升为 `fixture_passed`；真实 QC 冒烟（V2/V3）为 gated，未就绪记 `blocked`。**写入本方案不改变任何能力状态。**

---

## 11. 开发宪法归一化裁决（2026-10-04）

**背景**：对全部计划/设计/合同/报告（约 25 份）与新冻结的长期战略定位做冲突审计，建立规范根并归一。

### 11.1 新增与降级
- **新增规范根**：`docs/PES2TS_开发宪法_v1.md`（SSOT）。
- **降级**：仓库根 `AGENT.md` → 宪法执行投影（只含红线 ID 摘要 + 操作性规则）。
- 规范冲突一律以宪法为准。

### 11.2 冲突裁决表

| # | 冲突点 | 裁决（写入宪法位置） |
|---|---|---|
| D1 | PES-G "学一条目标曲线/联合路径"（多坐标方案） | 宪法 §6：PES-G = learned predictor + QM corrector，目标为进 TS basin 而非 MEP；该方案降级为 teacher/oracle 参考（§3.5 指针） |
| D2 | 学习型生成无阶段归宿 | 宪法 §6.5：新增**学习级**命名空间 `L-G0…L-G4`（非工程阶段）；映射 M3/M4 → G4.0/G4.1 |
| D3 | 开发顺序语义 | 宪法 §10.3：dev = Classic→Rank→Gen；paper = Gen→Rank→DFT |
| D4 | 家族泛化非强制 | 宪法 R6 / §11.2：**强制 reaction-family holdout** |
| D5 | 缺 preparation layer | 宪法 §8：xTB→DFT 之间必须插 constrained DFT preparation；当前未实现须标注 |
| D6 | 论文顺序缺失 | 宪法 §10.3 |
| D7 | 定位术语缺失 | 宪法 §1.1/§1.2 正式定义 |
| D8 | 缺 H=(R,P,ΔG,E,O,S,Q,M) | 宪法 §5.1（版本化接口） |
| D9 | 缺 A(H)/action | 宪法 §6.2 + R4 |
| D10 | 缺模型阶梯 | 宪法 §6.6：rule→GBDT/MLP→MPNN→E(3)-GNN |
| D11 | 缺经典 LTR | 宪法 §7.4：LambdaMART/LightGBM/XGBoost 先行 |
| D12 | 排序标签未定义 | 宪法 R2 / §7.3：label := OptTS→Freq→IRC 成功 |
| D13 | 缺数据飞轮合同 | 宪法 §9.1：(s_t,a_t,s_{t+1})、(X_i,OptTS,C_i) |
| D14 | 里程碑多套 | 宪法 §10.1/§10.2：G0–G4 为唯一交付轴；M0–M5 为声明投影；§10.4 命名纪律 |
| D15 | benchmark 未命名 | 宪法 §11.1：Generation / Ranking 两套，解耦 |
| D16 | "方向/调度"归 PES2TS | 宪法 §2.3 注记：专指扫描方向/路径调度；作业调度归 ACP；同步修 `G2_ACP能力补齐` §1 |
| D17 | RPH 同词异义 | 宪法 §2.4：ReactionProfileHunter（code）vs RPH-Agent（文献推理） |
| D18 | CCCP 命名缺失 | 宪法 §2.4：正式命名计算接口层 CCCP |
| D19 | RPH bridge 发布单元前置 | 宪法 §2.3：RPH 为第二层；`pes2ts-acp-bridge-v1` 降级为后置集成 |
| D20 | IRC 距离地位 | 宪法 §6.3：轨迹近 IRC 仅辅助诊断 |

### 11.3 内部矛盾裁决

| # | 矛盾 | 裁决 |
|---|---|---|
| I1 | 主干 G0–G3 vs G0–G4 | 全域统一 **G0–G4**；已修 `整体方案v2` L4/L24/L35/L182、`G2后续` L19/L21/L224、本台账 §7 |
| I2 | Gen = G4 vs G3 后续 | 统一 **Gen = G4**；已修 `G2后续` |
| I3 | "原始解析"归属 ACP vs PES2TS | 裁决：ACP 提供**原始输出/原始产物**；PES2TS 保留 **xtb_output 解析 + inspect 判定**（与 ADR-0002 一致）；同步修 `G2_ACP能力补齐` §1 |
| I4 | 阶段文件名 `_G0-G3` vs 内容 G0–G4 | 保留历史名以兼容链接；内容 G0–G4；重命名列为独立受审改动（§9） |
| I5/I6 | 旧里程碑多套（M1–M3 / M-A–M-F 等） | 宪法 §10.4 命名纪律；旧阶梯仅作历史映射（阶段定义 §5） |

### 11.4 遗留待办（C2）
- 提交 **CI 文档权威 lint**：所有 `docs/**/*.md` 带状态头；每主题恰一 `AUTHORITATIVE`；`AGENT.md` §2 与宪法 §3 对齐；已取代文档不入检索索引。
- 阶段文件重命名 `_G0-G3` → `_G0-G4` 并更新全部入链（README / AGENT / 台账）。
- 多坐标学习方案归位 `design/archive/`。
- `docs/README.md` 与根 `README.md` 增加宪法入口（本次已同步）。

### 11.5 效力
本裁决自 2026-10-04 起生效；与宪法不一致者以宪法为准。本轮只做**治理与归一**：未修改生产算法、未启动 QC、未改变任何能力状态。

---

## 12. G2-AB2 下一批实现方案：真引擎接通与验收（2026-10-04）

- 新增 [G2 下一批实现方案：真引擎接通与验收](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md)：批次号 **G2-AB2**，细化 G2-AB1 遗留的 V2/V3 gated 验收、Classic→Rank→Gen §10 工作包 3–5 与阶段定义 G2 退出门前置项①③。
- **v2 裁决（2026-10-04）**：以 **G2.T 24 例首轮端到端战役 + 第一份真实反馈** 为唯一主轴重组（取代 v1 并行目标结构）——四例 strict 重放降为战役试点阶段（S2，=V2 门），参数校准改试点驱动，`J_G` 完整口径降为条件项，第一份反馈报告升为第一交付物。
- 工作包/阶段：S1 WP-1 战役基建（编排器 `pes2ts g2t-run`/幂等恢复/预算强制/四类终态 + 成本采集）；S2 WP-2 试点 4 例 + 参数冻结；WP-3 起点准备 ACP 生产适配器（fail-closed）；S3 WP-4 全量 24 例（四类终态分列 + 完整账本 = G2 退出门前置项①）；S4 WP-5 验证链执行（硬依赖人工复核，双轨不阻塞生成轨道）；S5 WP-6 第一份反馈报告（漏斗/失败直方图/B1 对照/成本/AB3 改进清单）+ WP-7 收口冻结。
- 交付物 D1–D5（战役基建、试点通过、24/24 可审计终态、≥1 次验证链执行、首份反馈报告）。**不承诺** ≥1 严格目标 TS 与 M0 声明（G2 退出门）。
- 新接口拟定：`pes2ts_campaign_manifest_v1`、`pes2ts_g2t_terminal_state_v1`、`pes2ts_g2t_feedback_report_v1`、`pes2ts_branch_calibration_v1`（实施时按宪法 §12 登记 §9.6）。
- 状态纪律：本方案为设计层，未实施、未启动 QC、不改变任何能力状态（宪法 §11.5）。
- **离线实施（2026-10-04，V0 门通过）**：S1 离线交付全部落地——WP-1 战役编排器（`pes2ts_core/generation/campaign.py`：manifest 冻结/幂等恢复/预算强制/typed 四类终态）+ 成本采集（`planning/cost_capture.py`）+ CLI `g2t-manifest`/`g2t-run`/`g2t-status`/`g2t-report`；WP-2-A 离线解析网格 + 判定器（`planning/branch_calibration.py`、`planning/replay_report.py`），最保守通过格冻结入 `config/defaults.yaml`（`g2.continuation.branch_policy` 等，测试互锁）；WP-3 `ORCAOriginPreparation`（`integration/acp/origin_backend.py`，fail-closed，加入 `SUBPROCESS_IMPORT_ALLOWLIST`）；WP-6 报告器（`generation/campaign_report.py`）；WP-7 `archive/v5x_scripts/campaign_oneoffs/collect_g2t_terminal_states.py`。新接口登记 §9.6 + [ADR-0004](../design/decisions/ADR-0004-G2-AB2接口登记.md) + [战役合同字段字典](../archive_tree/10_p1_baseline_20260925_20261004/E02_g1_mapping_g2_classic_demo24.md)。无 ACP 环境实测：`g2t-run` 正确产出 typed `blocked`（`ORIGIN_BACKEND_UNAVAILABLE` + 需求清单，不静默回退）。改动文件与测试清单见 `.omo/evidence/task-11-pes2ts-g2-ab2.txt`。**S2 试点/S3 全量/S4 验证为 gated**（真实引擎 + 人工复核），相关能力保持 `fixture_passed`/`implemented`，不升 `smoke_passed`（§11.5）。

---

## 13. G2.T 真实战役执行方案（2026-10-04）

- 新增 [G2.T 真实战役执行方案](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md)：嵌套归属 = G2-AB2 批次 S2-S5 执行 ⊂ G2.T 子阶段（阶段定义 :46）⊂ G2 ⊂ G0-G4 主干；细化不取代 G2-AB2 v2，判据修订以 ADR-0005 为准。
- **Wave 0 四项执行前修补（2026-10-04 已实施，先修订后执行）**：①campaign.py 恢复顺序（已完成终态先于预算检查）②corrector 缓存复用证据透传（acp.reused → cache_hit 零成本账本）③origin BatchOptimize profile opt→opt_only + 能量读取改轨迹 JSON 末周期 energy_hartree ④试点判定器语义 v2（schema `pes2ts_pilot_replay_report_v2`）。全部经 [ADR-0005](../design/decisions/ADR-0005-G2-AB2执行前判定器与恢复修补.md) 登记（已接受）；离线回归门 1720 passed > 基线 1709，证据 `outputs/g2t_campaign_logs/T2..T6`。
- S2-S5 阶段概要：S2 试点 4 例（7762 双跑独立账本，λ 绑定锚点复现）→ S3 全量 24 例（单 manifest `--case` 子集分批）→ D3 验收（24/24 可审计终态 + 完整账本 = G2 退出门前置项①）→ S4 验证链条件（硬依赖人工复核导入，双轨）→ 状态冻结与 D5 第一份反馈报告。
- 状态：设计登记，不改变能力状态（宪法 §11.5）；S2 及之后阶段待真实执行。本方案为执行细化，不新增规范条文、不承诺 ≥1 严格 TS / M0-M5。
- **S2–S5 执行结果（2026-10-05 战役收口同步；嵌套归属不变：G2-AB2 批次 S2-S5 执行 ⊂ G2.T 子阶段 ⊂ G2 ⊂ G0-G4；判据修订仍以 ADR-0005 为准）**：
  - D1–D5 全交付。D3 双真：collector exit 0 + 断言 a–g 全过（`.omo/evidence/T18b-05-collector.log`、`T18b-06-assertions.log`、`T18b-07-summary.log`）；S3 根 `outputs/g2t_campaign_s3_20261004/`，24/24 typed 终态，443 ledgers，N_gradient 总 26676。
  - 四类分母（分列，不合并）：rejected_typed 2 / partial_prefix 19 / complete_path 3 / validated 0；S4 gated：24/24 `blocked_on_human_review`（`.omo/evidence/T19-01-gated.log`），非 skip。
  - 试点三轮校准 GO 4/4：T15（local_corrector/continuation 120/600 s）0/4 → T15b（480/2400 s）3/4 → T15c（480/4000 s）4/4（`outputs/g2t_campaign_logs/T15c-08-judge.log`、`T15c-09-summary.log`）；判定器 v2（ADR-0005），身份冲突全程 0。
  - 执行期缺陷两例已修：T17b curvature probe 契约缺陷（先红后绿，证据 `outputs/g2t_campaign_logs/T17b-01..05`）；T18b RXN_0000155302 零 attempt 账本补写（先红后绿，证据 `.omo/evidence/T18b-01..07`）；T18 首轮 FAIL 记录保留不改写。
  - D5 报告：`outputs/g2t_campaign_s3_20261004/feedback_report_final_v1.json`（schema `pes2ts_g2t_feedback_report_v1`）；`claims.success_rate_claimed=false`、`m0_through_m5_claimed=false`；能力状态在 T20 冻结后由该报告嵌入，本条目不重述层级。

## 14. PES-N 未来计划与规范同步（2026-10-05）

用户明确要求按最新开发哲学修改未来计划，本次据此使开发方向及规范投影同步生效；未把文档生效解释为代码、模型或 QC 能力完成。

- 新增 PES-N 计划和 ADR-0010；同步宪法内容 v2、阶段 v4、AGENT v3、项目发布 v3、流程总纲 v2、根 README 及索引。
- 采用共享 p_seed/精修成本/Q 内核；Ranking=评价 STOP，Navigation=比较 STOP/MOVE；距离与直接位移降为有证据的辅助/残差任务。
- 路线改为 Classic 物理底座→STOP 监督→模仿/残差→保守离线 Q→冻结模型的真实闭环；小模型、风险校准、跨来源和整反应族留出纳入发布门。
- 修正数学及数据边界：局部松弛分支、乘子梯度/力符号、有效曲率条件；失败惩罚与预算终端；梯度残差不是流形距离；跨来源帧不等于共同动力学转移；付费真实前瞻不自动带来 MPC 稳定保证。
- 原生优化迁移与 G2 工作包继续承接；原双输出/独立学习提案标历史，正文保留。旧报告和已冻结物理产物不改写。
- 原六份入口文件的精确快照及哈希保存在 [改版归档](../archive/20261005_pre_pesn/README.md)。本轮校验限文档一致性、引用、快照/业务文件哈希；不以此替代真实模型或 QC 验收。

十五项第一性原则逐项工程落点见 PES-N 计划 §10；当前未来工作清单见 §11。没有启动计算或训练，没有修改业务代码/配置/生产默认。

---

## 15. 三模块产品架构与统一可视化（2026-10-05）

用户要求把现有G1/G2组件整合为拓扑约束、控制器、计算器三个根本模块，并增加便于输入与理解结果的可视化层。本次落实设计与规范投影，具体模块实现、schema、UI及真实能力另验收。

| 文档 | 归属与本次动作 |
|---|---|
| [三模块产品架构设计](../design/PES2TS_三模块与可视化产品架构_v1_20261005.md) | 新增当前设计v1：职责、闭环、多输入、组件映射、数据与UI接缝、分期验收 |
| [ADR-0011](../design/decisions/ADR-0011-三模块产品架构与统一可视化.md) | Accepted开发方向：细化ADR-0010与ACP展示边界，不取代阶段/旧接口 |
| [开发宪法](../PES2TS_开发宪法_v1.md) | 内容v2.1：新增§2.5产品视图及§5.5不同完整度输入与评价资格；R1–R6原文保留 |
| [AGENT执行投影](../../AGENT.md) | v3.1：同步宪法版本与产品设计指针；受保护目录和阶段出口保持 |
| [PES-N未来计划](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | v2.1：§8.3承接产品整合，STOP→模仿/残差→离线Q→冻结闭环顺序保持 |
| [项目开发与发布方案](PES2TS_整体开发与发布方案_v2.md) | v3.1：一个用户产品，工程发布单元不等于多套用户产品 |
| [文档索引](../README.md) | 增补设计/ADR入口及当前版本 |

接口沿用ADR-0010已登记存在性的ChemicalControlSpec、ReactiveState、Action/Transition、DecisionEstimate等合同族；本轮未新增正式schema，也未扩大已有F/B、电子态、坐标和后端放行范围。新输入不能通过伪造空P进入旧ready合同；目标不充分时目标STOP评价不可用。

拓扑规则服务独立于模型，控制器调用规则并管理接受状态；计算器实际执行与任务/帧展示复用ACP。UI与CLI共享应用入口和版本化记录，参考真值留在隔离侧。本轮证据限源文件/接口定位、文档一致性与引用检查；没有训练、计算、业务代码/配置变化、目录迁移或能力状态升级。G1/G2整合及可视化属C/R/X，模型接入仍归G3/G4，G2退出门继续以阶段定义为准。

---

## 16. Classic 图论驱动与 xTB 原生扫描设计（2026-10-06）

用户指定“化学图论约束→每次只移动关键成键原子→xTB限制性扫描→重复覆盖范围”，要求现有代码功能整合及优化器改造方案。本轮交付设计；未改运行代码、正式schema、预算、默认方法或真实能力。

- 新增[Classic设计](../design/PES2TS_Classic图论驱动与xTB原生约束扫描设计_v1_20261006.md)、[G2-AB3实施方案](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md)、[ADR-0012](../design/decisions/ADR-0012-Classic图论驱动与xTB原生约束扫描.md)，归属G1/G2及C/R/X。
- 三模块以薄门面整合、保留目录：拓扑编译与独立规则；Classic目标/关键原子初猜/接受状态；ACP原生优化与收据接缝。旧投影BFGS保留显式对照，新方法无静默回退。
- 初猜只改变F/B driver所涉K原子；默认其余自由度由xTB松弛，全冻结另作协议。扫描完成指冻结低维区间覆盖，不宣称完整高维PES、MEP或TS。
- ACP底层已有xTB constrained_optimize/relaxed_scan，但当前success仅依赖结构存在，批量回调无化学接受握手。公开单点入口、收敛/实际残差、物理与约束能量、费用/恢复需先验收；PES2TS不绕过ACP。
- 登记待实施草案：`pes2ts_chemical_control_spec_v1`、`pes2ts_native_scan_plan_v1`、`pes2ts_native_constraint_request_v1`、`pes2ts_native_constraint_outcome_v1`、`pes2ts_native_scan_trace_v1`、`pes2ts_native_scan_seed_proposals_v1`。字段及父hash检查见设计§7；正式schema/fixture在实现批次另登记，旧链/历史报告不改义。
- 工作包WP-0…10：先修审计报告/费用，再ACP合同、图规则与稀疏预测、原生控制器、候选/兼容；离线→真实train/calibration4例→冻结24例→严格验证→发布裁决。不能因加速或计划勾选宣称G2科学出口。
- 同步宪法§9.6草案指针（规范内容仍v2.1）、AGENT当前指针、根README、本台账v2.2与docs索引。未改G3/G4路线；未来PES-N消费有资格的原生轨迹及观测掩码。

本轮证据为当前源码定位、已有AB2审核与xTB官方资料、文档状态/链接/变更范围检查。没有启动量化计算或训练、Git提交、目录迁移，未把新能力标smoke_passed。实施时按全分母、真实收据与严格目标验证验收。

---

## 17. G3.P 并行 IRC 教师预训练与版本立项（2026-10-06）

用户明确授权调整现有阶段规划并制定第一期训练整体版本/计划。按 ADR-0013 增加 G3 内 G3.P 支线；这部分提前启动，正式 G3.0–G4 的物理标签/接入与科学出口继续保留。

| 文档 | 当前版本 / 本次动作 |
|---|---|
| [ADR-0013](../design/decisions/ADR-0013-G3并行IRC预训练与模型版本体系.md) | v1 Accepted：部分取代 ADR-0010 全串行启动安排；教师与生产状态/转移资格分开 |
| [G3-P1 训练方案](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md) | v1 新增；来源/分裂→标签/基线→编码器→研究冻结；WP-0…7、配置/扩量/指标及迁移 |
| [教师合同](../contracts/PES2TS_PESN_IRC教师数据与模型包合同_v1.md) | v1 新增设计草案；dataset/labels/split/features/run/bundle 各版本与父哈希；正式schema未发布 |
| [开发宪法](../PES2TS_开发宪法_v1.md) / [执行投影](../../AGENT.md) | v2.2 / v3.2；登记隔离教师和并行入口，R1–R6原文不改，未扩guard权限 |
| [阶段定义](PES2TS_阶段定义_G0-G3.md) | v4.1；G3.P.0–.3及G3-P1，入口无G2调教依赖；正式1000漏斗/STOP/残差/Q/闭环门保留 |
| [PES-N计划](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) / [发布方案](PES2TS_整体开发与发布方案_v2.md) / [流程总纲](PES2TS_完整开发流方案_整合版_v1.md) | v2.2 / v3.2 / v2.1；双线汇合、研究包和真实决策能力分开发布、初始化对照/版本兼容 |
| README / docs索引 / 本台账 | 当前入口和取代关系同步；本台账v2.3 |

首个模型目标 `pesn-irc-v0.1.0`；后续 0.2 STOP、0.3 residual、0.4 offline Q、0.5 closed loop、1.0 core 是待验收的规划身份，软件 `0.1.0` 不 bump。教师数据发布目标0.1.0和六个v1合同草案分别登记，不覆盖旧split/数据/报告。

源方法/规模先核验：当前真值清单是B3LYPD3_TZVP TS/IRC，不自动把“20万IRC/TS/xTB”理解为20万xTB IRC或逐帧匹配。第一期教师标签包括分支质量弧长进度、路径接近度、尺度化坐标朝TS方向/协同；不当精修成功/成本或真实执行命令，不用于Bellman转移。scope访问与正式schema在实现阶段验收。

状态：设计/版本/阶段已登记；数据构建/训练程序/权重/资源测量/独立评测尚未启动，正式决策能力未升级。未改业务代码、软件版本、默认配置、truth allowlist、冻结清单或旧物理结果；现有未提交工作在当前内容上增量保留。

改版前九份入口精确快照及376份源码/测试/配置/脚本/清单hash见[归档](../archive/20261006_pre_g3p/README.md)。本轮检查是文档链接/版本/边界一致性、R1–R6与原出口保留及变更范围核验，不用作模型或QC冒烟。真实收益、迁移和科学里程碑在对应阶段另提供证据。

## 18. 预测器产品归属与G3代码范围细化（2026-10-07）

用户要求当前代码开发按产品内容细分，并统一在预测器模块下。源码对照发现pesn目录尚未存在、ranking仍为规则排序、通用evaluation仅为标记；原方案覆盖训练过程但没有完整的产品/文件/导入/分发范围。本轮据现状完善设计，未执行代码开发。

| 文档 | 当前版本 / 本次动作 |
|---|---|
| [ADR-0014](../design/decisions/ADR-0014-预测器产品归属与G3代码范围.md) | v1 Accepted：部分取代ADR-0013目录建议；所有新增业务代码统一pesn，runtime/offline隔离 |
| [预测器模块划分](../design/PES2TS_预测器产品与G3代码模块划分_v1_20261007.md) | v1新增：现有资产/产品矩阵、目标文件树、B0–B7、接口/配置/依赖、导入/真值/导出及测试验收 |
| [G3-P1](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md) / [教师合同](../contracts/PES2TS_PESN_IRC教师数据与模型包合同_v1.md) | v1.1 / 草案内容v1.1；实施范围及PESNInput/TeacherPrediction草案；payload schema身份保持v1 |
| [宪法](../PES2TS_开发宪法_v1.md) / [执行投影](../../AGENT.md) | 内容v2.3 / v3.3；§2.6产品归属及依赖边界；R1–R6原文保留 |
| [阶段](PES2TS_阶段定义_G0-G3.md) / [未来计划](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | v4.2 / v2.3；G3.P代码归属，原G2出口与正式G3/G4门保持 |
| [发布](PES2TS_整体开发与发布方案_v2.md) / [流程](PES2TS_完整开发流方案_整合版_v1.md) / [产品架构](../design/PES2TS_三模块与可视化产品架构_v1_20261005.md) | v3.3 / v2.2 / v1.1；预测器在线/离线分发、预测与显式选择、教师评测与系统评测分工 |
| ADR-0013 / 根README / docs索引 / 本台账 | 前ADR新增局部取代指针，历史决策保留；入口同步；本台账v2.4 |

本期业务文件唯一根`pes2ts_core/pesn/`；教师数据/标签/分裂/训练/模型评测/导出归`pesn/offline/`，取消未实施的`evaluation/pesn_irc/`及顶层`pesn/training/`布局。在线特征只计算拓扑authority给定描述，不重新定义许可；控制器/ACP接入及全系统严格验证是其他产品工作。

测试、产品配置与独立可选依赖是配套范围；B2计划仅登记`offline/data/truth_source.py`窄桥访问G0唯一审计reader，guard当前未修改。runtime不得传递导入offline/来源/QC/生成链；导出白名单禁止教师答案、原始数据和optimizer。独立sealed评测无fit路径，不改变冻结父split。

软件`0.1.0`、模型目标`pesn-irc-v0.1.0`、数据目标0.1.0、G3-P1批次及科学出口保持；代码、依赖安装、数据构建、训练、权重和QC均未实施。本轮保存[十三份精确文档快照及376个受保护文件hash](../archive/20261007_pre_predictor_scope/README.md)，最终文档校验与范围核验记录到同目录verification.json，不作为模型能力验收。


## 19. 稳定G2与轻量RL衔接（2026-10-07）

用户要求保持简单快速、继续正在实施的G3，并通过学习控制推进G2；本次规划沿用现有原生执行器和G3范围。

| 文档 | 当前版本 / 本次动作 |
|---|---|
| [轻量控制与RL衔接计划](PES2TS_轻量控制与RL衔接计划_v1_20261007.md) / [ADR-0015](../design/decisions/ADR-0015-G2稳定底座与轻量RL研究入口.md) | v1 / v1；有限步长与候选提交、共用执行循环、规则/BC/小Q、小批同预算对照；复杂物理后置 |
| [宪法](../PES2TS_开发宪法_v1.md) / [执行投影](../../AGENT.md) | 内容v2.4 / v3.4；P5/§6.5研究入口与正式默认门分开，R1–R6原文保持 |
| [阶段](PES2TS_阶段定义_G0-G3.md) / [未来计划](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | v4.3 / v2.4；研究原型可并行，AB3/G3指针更新，正式阶段出口保持 |
| [发布](PES2TS_整体开发与发布方案_v2.md) / [流程](PES2TS_完整开发流方案_整合版_v1.md) | v3.4 / v2.3；固定G2、续做G3、4例试点；研究能力不自动发布为默认 |
| [G3-P1](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md) | v1.2；沿已有B0–B7和首轮模型目标，仅补后续可选复用，不重复实施 |
| 根README / docs索引 / 本台账 | 当前入口/状态/版本同步；台账v2.5；历史条目按当时版本保留 |

接口草案登记：`pes2ts_control_action_v1`、`pes2ts_control_transition_v1`、`pes2ts_policy_reward_spec_v1`，归既有Action/Transition族；模型沿PESNModelBundle扩研究能力。正式schema/validator待实现；旧网格和新变步长完整性分开。奖励代理不作严格Y，人工gate/未知终态不自动作负例；所有失败/尝试和费用保留。

证据范围：已有原生24例13/9/2且validated=0；用户确认G3实施进行中、工作区目录存在；本次只改计划/规范/指针，没有修改业务代码、guard、依赖、权重、报告或默认，没有启动QC/训练。改版前10份文档原字节和hash见[快照](../archive/20261007_pre_light_policy/README.md)。文档与链接核验单独留存，不代表策略已验收或科学门通过。


## 20. ORCA驱动xTB硬约束优化试点（2026-10-07）

用户授权针对几何未收敛尝试ORCA驱动xTB，并要求优化方案。本批归G2-AB4，聚焦一个失败机制，沿用原生基线、父帧/网格/化学检查和ACP唯一执行；G3-P1任务及RL有限动作保持。

| 文档 | 当前版本 / 本次动作 |
|---|---|
| [G2-AB4方案](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md) / [ADR-0016](../design/decisions/ADR-0016-ORCA驱动xTB硬约束优化试点.md) | v1 / v1；公开薄工作流、硬约束与物理能量、4点成对门、共享预算有限回退及文件级实施范围 |
| [4点选择清单](fixtures/g2_ab4_orca_xtb_pilot_selection_v1.json) | 文档选择manifest v1；3历史失败点+1正常点及16项源产物hash；未执行，方法/电子态/能力资格待核验 |
| [宪法](../PES2TS_开发宪法_v1.md) / [执行投影](../../AGENT.md) | 内容v2.5 / v3.5；仅接口/设计登记与实施指针，R1–R6和工程政策原文保持 |
| [轻量计划](PES2TS_轻量控制与RL衔接计划_v1_20261007.md) | v1.1；对已有失败机制启动有界优化器试点，不增加学习动作或复制G3 |
| 根README / docs索引 / 本台账 | 入口和状态同步；本台账v2.6，历史记录保持当时口径 |

待实施接口草案：`pes2ts_orca_xtb_constrained_opt_request_v1`、`pes2ts_orca_xtb_constrained_opt_evidence_v1`、混合`pes2ts_native_scan_result_v2`及trace v2。硬约束E_effective为不适用，候选只读裸xTB单点E_physical；缓存绑定优化器/约束/方法，旧v1只读。实际schema/validator、能力和默认另验收。

证据为395份AB3优化收据核验（350收敛/45未收敛，后者7例且未检出SCC失败）、现有代码/ACP注册与官方手册、冻结4点源文件摘要；不将此证据当ORCA收益或严格TS验证。旧source trace中Linux pilot路径保留，选择清单只以workspace_path定位复制产物。

本轮只改文档和选择清单，未改ACP/PES2TS业务代码、guard、依赖、权重、历史运行报告或默认，未启动QC/训练。改版前6份文档原字节及hash见[快照](../archive/20261007_pre_orca_xtb_pilot/README.md)；正式阶段/G3范围保持，文档核验不升级算法能力。

## 21. 统一残差决策、MDP研究闭环与G2有限回退（2026-10-07）

用户要求先接通RL再扩数据、一个统一模型、明确决策与注意力，并在此轮统一G2-AB4改造。本次规划局部取代ADR-0015的步长分类优先/独立小模型近期顺序，承接ADR-0016的原四点、方法、60秒、正常点合格/救回≥2/3及每目标一次/每例两次/900秒共享预算门。

| 文档 | 当前版本 / 本次动作 |
|---|---|
| [统一实施方案](PES2TS_统一残差决策与G2有限回退实施方案_v1_20261007.md) / [ADR-0017](../design/decisions/ADR-0017-统一残差决策与G2有限回退.md) | v1 / v1：现有规模真实RL、共享网络残差/Q头、MDP近似及坐标注意力、公共G2单步/宏步/费用，六包交付和边界 |
| [轻量计划](PES2TS_轻量控制与RL衔接计划_v1_20261007.md) / [AB4](../archive_tree/20_p2_pesn_20261005_20261014/E04_g2t_ab3_ab4_g3p.md) | v1.2 / v1.1：当前入口统一，旧步长为可选对照；AB4救援门/原清单不变，稳定逻辑目标延续配额，策略不选优化器 |
| [宪法](../PES2TS_开发宪法_v1.md) / [执行投影](../../AGENT.md) | 内容v2.6 / v3.6：近期研究顺序、接口及状态指针；R1–R6原文保持 |
| [阶段](PES2TS_阶段定义_G0-G3.md) / [未来计划](../archive_tree/20_p2_pesn_20261005_20261014/E03_pesn_kernel_ssot.md) | v4.4 / v2.5：当前研究入口，正式阶段/退出门及长期路线保持 |
| 根README / docs索引 / 本台账 | 入口/版本/局部取代关系同步；台账v2.7；历史条目保持当时口径 |

接口存在性草案：pesn_control_input/prediction_v1、control_action/transition_v2、policy_reward_spec_v2、model_bundle_v2、学习native_scan_result/trace_v3。实施schema/validator待冻结；旧教师v1、固定网格原生v1/AB4混合v2与历史产物不改义。不扩大真值/执行allowlist，不解锁正式p/C/Q_MOVE或生产控制。

规则/Q比较采用同一冻结环境；E_native和E_hybrid数据不无条件混训。恢复余量/pending目标/预算入状态，宏步/内部尝试费用不重复；IRC不冒充命令或真实转移。四点/四路径/四RL反应资格分别核验，Demo开发暴露不自动成为train。

本次新增计划/ADR并同步9份文档，未改业务代码、配置、测试、依赖、权重、AB4选点清单或旧报告，未运行QC/训练/读取真值。改版前精确快照及386个业务配套哈希见[归档](../archive/20261007_pre_unified_residual_rl/README.md)，规划检查记录到verification.json，不代表能力验收。

## 22. Demo24真实RL闭环与冻结策略对照方案（2026-10-07）

用户要求下一阶段在之前遴选的24例中跑通RL。本次新增[Demo24实施方案](PES2TS_Demo24_真实RL闭环与对照实施方案_v1_20261007.md) v1.0，作为ADR-0017/统一方案包C/E的执行细化。原24例为16 train与8 valid；仅合格train采集/拟合，全部24例在模型、规则与预算冻结后参加工程对照，不重新划分官方split或将已暴露valid作为独立holdout。

已核对原候选CSV与遴选文档的16/8划分、历史native报告13 complete/9 partial/2 rejected，以及两例起点缺口：RXN_0000155302为INPUT_GEOMETRY_INVALID，RXN_0000171675为ORIGIN_BUDGET_EXHAUSTED。原始化学复核记录仍有pending/awaiting状态，训练/执行资格与实际rollout数量另核验；原24名单不因失败换题。

计划顺序为24资格与接线预检、入口/环境/数据/TD/恢复费用修补、1→4 train真实冒烟、train16采集、BC/CQL离线训练与冻结、24×3同环境同预算对照及逐例报告。主扫描预算包络为88 episode×900秒=22小时串行上限（4线程预留88 core-hours）；制备/独立冒烟/训练/AB4/严格验证费用另列，不代表实测费用或完成时间。

本次仅新增方案并同步docs索引与本台账（v2.9）。未修改业务代码、配置、权重、受保护guard或既有运行报告，未启动QC/训练、未访问隔离TS/IRC真值，未生成可执行训练授权清单或升级研究/生产能力。接口字段的后续实现仍按既有版本化与审查流程登记；AB4门、正式阶段出口与默认保持原定义。

## 23. IRC20k与RL2000分阶段详细方案（2026-10-08）

用户在第一批结果审核后提出IRC2万个、RL2000个规模目标，并要求制定下一阶段详细方案。本次按独立canonical反应组解释IRC20000fit与RL新2000主episode，失败计尝试、未运行/重复分支/参数更新不代替数量。若单位另有意图，修改计划和预算，不混计。

新增[详细方案](../archive_tree/20_p2_pesn_20261005_20261014/E06_light_control_unified_residual.md)、[ADR-0019](../design/decisions/ADR-0019-IRC20k与RL2000分阶段扩量.md)及[不可执行规划清单](fixtures/irc20k_rl2000_campaign_plan_v1_20261008.json)。先补F1–F4、多episode/回放与教师加载资源缺口，再按IRC2k/5k/10k/20k、RL50/200/500/1000/2000分批；同反应支持不证明跨反应Q适用，迁移门和阈值只用fit内校准。

第一批BC模式纠错/权重有真实证据、CQL复现旧权重；独立定向测试27通过/1跳过，未重跑全量1966。context联合匹配、TD白名单、registry贯穿与审计缺源反例未关闭，因此不认可WP-2全部验收。更新上一轮计划v1.1、AGENTv3.8、docs索引和本台账v3.1，旧运行报告/模型不覆盖。

主QC预算为3877episode+156诊断宏步，串行上限982小时15分/468360请求；仅RL主采集是500小时/240000请求。离线训练、制备、严格验证及条件消融实测后另冻结并计入总成本。最先真实小包上限64小时15分/27720请求，不能把计划总包络当已启动任务或实际费用。

本次只修改规划与入口、完成文档/算术核验，未启动训练/QC、访问新增真值或修业务代码。宪法内容v2.6、正式阶段/能力/默认和权限保持；新schema实施前另按既有架构流程登记。改版前四份入口原字节与hash见[快照](../archive/20261008_pre_scale20k_rl2k/README.md)。

## 24. PES2TS-30H 并行执行套件（2026-10-20）

30h 战役（PES2TS_30H_R3_V52_V53）升级为并行研究执行模式。新增执行套件目录 [docs/agent_runs/](../agent_runs/)（非规范层）：[PARALLEL_EXECUTION_PLAN.md](../agent_runs/PARALLEL_EXECUTION_PLAN.md)（3-lane 并发/DAG/11+1 WP/串行 gate/合规映射/待决策清单）、[BOOTSTRAP_REVIEW.md](../archive_tree/40_p4_v5sprint_24h_20261018_20261021/E10_24h_campaign.md)（环境核查、3-lane dry-run 复核、Oracle ORA-1 预审处置）、state/parallel_config.json、state/task_state.json。配套脚手架 `archive/v5x_scripts/agent_ops/{data_gate,feature_gate,ledger,gpu_queue}` 与 `tests/legacy/agent_ops`（70 项新测试）。

并行 dry-run（3 独立 worktree lane）已过；Oracle 预审 3 项启动阻塞已处置或列入 WP-L2 预启动硬化。未启动训练/QC；未触碰 sealed 目录与 data/ground_truth；未修改科研指标/阈值/损失/数据语义；旧 53-run 证据（outputs/pesn/v5_1 + v5_1_r1）只读。正式启动被 PD-1/2/4/6（宪法阻塞决策）+ WP-L2 + E0 冻结签认阻挡，`formal_training_authorized=false`。
