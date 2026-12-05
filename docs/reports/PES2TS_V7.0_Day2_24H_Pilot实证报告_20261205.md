# PES2TS V7.0 (RP-RL) Day-2 24 小时排雷与过夜 Pilot 实证报告

> **属性**：Evidence-ReadOnly（只读证据；每个数字来自 `outputs/v7/day2/*.json`、治理门禁输出或 git 记录）  
> **生成时间**：2026-12-05 08:59 (中美洲标准时间)  
> **HEAD**：`2449fae`；arch_guard clean=True，LOC 29,764 / 30,200，ruff 0，backward=['pes2ts_v5/training/trainer.py']  
> **边界**：单 seed（17）工程诊断；训练仅用 `interaction_train` 内具备完整教师的 2,671 反应（PPO 2,543 / 评估 128）；全流程未读 `confirm` split；未跑 L10；未动 Backbone / Critic 架构；真实物理 = 本地 ORCA 6.1.1 GFN2-xTB（WSL）。

**一句话结论**：Phase 0–2 与 Phase 3 接线全部完成并过门禁；Stage 0 基线与 Stage A 预热已用真实 ORCA 跑完；**Stage A 准入门禁 A 未通过（explained_variance ≈ 0.0007，目标 > 0.10）且宿主 commit 熔断线被触发**，按红线停机——Stage B 与 Phase 4 过夜 Pilot **未启动（No-Go）**，诊断证据与五项 owner 裁决项见 §7。

## 1. Commit 链与 LOC 台账

```
2449fae fix(records): physics_detail must reach the transition payload (dead code after a return literal)
f283049 config(v7): day-2 stage configs (frozen-BC baseline, critic warm-up, PPO canary, overnight pilot W4/W1)
c13b07b feat(v7): day-2 staging wiring (warm starts, frozen-actor warm-up, BC anchor, joint-KL guard, seeded evaluation)
58e03f7 feat(v7): harden anti-hacking reward, soft-maxiter circuit breaker, and freeze scales
0116a89 fix(v7): resolve runner actor zero-update and add L4 diff gate
eb55245 refactor(v7): slim active LOC below 29500 before day2 fixes
f0f6a09 test(v7): make the exact-resume test robust to CPU float-order noise
5b5b61b docs(reports): PES2TS V7.0 24H execution report (Wave 0-PR07, L0-L7, 744 real ORCA trajectories, W*=1, PPO actor-update finding, Day-2 Go/No-Go); README + ledger
```

| 节点 | G6 区 active LOC（`pes2ts_data`+`pes2ts_v5`+`infra`） |
|---|---|
| 基线 5b5b61b | 30,052 |
| Phase 0 eb55245 瘦身 | 29,370 |
| Phase 1 0116a89 P0 修复 | 29,488 |
| Phase 2 58e03f7 reward v2 / MAXITER_SOFT | 29,607 |
| Phase 3 c13b07b 接线 | 29,764 |
| **最终树 HEAD** | **29,764** |

硬红线 30,200 全程未触碰：瘦身前 30,052 → 瘦身后 29,370（−684；其中 436 行为 `__all__` 簿记去重/打包，owner 已裁决接受）→ 最终 29,764（≤ 29,800 目标）。门禁：`docs_consistency --strict` 0 violations / `check_docs_links` 0 errors / `render_gv_map --check` current / `arch_guard` G1–G6 全 0、backward 仅 `pes2ts_v5/training/trainer.py` / `pytest tests/kernel tests/data tests/v5` **704 passed, 4 skipped**（×3）。

## 2. P0「Actor 零更新」根因剖析与 L4 差分门禁输出

**根因（真实 mini-PPO 检查点取证，更正 T+16h 报告的「runner 分发路径特有缺陷」推测）**：

| 证据 | 数值 |
|---|---|
| `minibatch_size`（commit d558095 为异构分子设为 1）× `ppo_loss` 按 minibatch 归一化优势 | 单样本中心化优势 ≡ 0 → 策略梯度逐步恰为 0 |
| `actor.head.weight / bias`（iter0 → iter9） | 恒为精确 0（`max|Δ| = 0.0`） |
| AdamW actor 组 `exp_avg` / `exp_avg_sq`（15,280 步后） | 全 0 |
| `actor.fc1 / norm` 权重比（iter9 / iter0） | 0.9866 / 0.9859 ≈ (1 − lr·wd)^n，wd = AdamW 默认 1e-2（配置要求 0.0） |
| critic `mlp.5.weight` | 5.66e-3 → 6.60e-2（critic 在学） |

即：actor 从未收到梯度；AdamW 的默认 weight decay 持续衰减未用到的层，使 `policy_version` 每轮变化并掩盖了停滞。当时的「进程内直接调用对照」用的是默认 minibatch（8），差异来自 minibatch 粒度而非分发路径。

**修复（0116a89）**：优势矩在整个 rollout batch 上计算一次并由 minibatch 继承；`weight_decay` 取配置值；`RPActorCritic.train()` 保持冻结参考 `eval()`；fake 链路补 `CohortFakeTeacher`。**一级监控**：`history[i].update.{policy_version_before/after, actor_param_delta, critic_param_delta, actor_grad_norm_mean/max, actor_zero_grad_steps, skipped_joint_kl}` 与 `ppo.summary().{ratio_std, explained_variance, advantage_std_raw, n_valid}`。

**L4 差分门禁**（`tests/v5/test_rp_l4_closed_loop.py`，10 项全绿）：

| 断言 | 结果 |
|---|---|
| runner 全链路（`run_train`，混合原子数 + `minibatch_size=1`）每轮 `actor_param_delta > 0`、`actor_grad_norm_mean > 0`、`approx_kl > 0`、`ratio_std > 0` | 通过 |
| 固定 buffer、相同初始权重与 minibatch 顺序：runner（`RPTrainer.backward_step`）≡ 直接 AdamW+clip 路径（2 次 PPO 更新后 `allclose(rtol 1e-4, atol 1e-6)`） | 通过 |
| 冻结参数与 buffer 变化严格为 0（逐位）；参考模块保持 `eval()` | 通过 |
| 单样本 minibatch 优势信号非零；零信号时 actor 逐位不动并触发 `ACTOR_STALL` 熔断 | 通过 |
| 预热（`actor_lr=0`）actor 逐位不动而 critic 学习；`policy_init` / BC 锚点 / 联合 KL 护栏端到端；非空转 5+5 resume 数值等价 | 通过 |

> 平台口径（owner 已确认）：本机 CPU 栈上 torch 向量化核受内存对齐/线程次序影响，两次同输入运行有 1e-13–1e-7 漂移，**逐位可回放不成立**；resume 等价 = RNG / optimizer / 离散记录严格相等 + 数值容差。

## 3. 防投机 Reward v2：六条虚拟轨迹与冻结尺度

| # | 虚拟策略 | 总回报（48 步） | 预期 |
|---|---|---|---|
| 1 | oracle steady progress (0.4 A/step) | +5.440 | 最高正分 |
| 2 | half-step progress (0.2 A/step) | +2.240 | 按实际进度得较低正分 |
| 3 | tiny shuffle (0.004 A x 48) | -0.954 | 净进度 ≈ 0，总分明确为负 |
| 4 | forward-backward loops (+0.4/-0.4 A) | -0.960 | 往返无正向套利（≈ 原地不动） |
| 5a | wrong branch (0.3 A shear x 12, then hold) | -16.977 | 偏离分支受离轨惩罚 |
| 5b | one 3 A jump along the path | +0.070 | 沿路径大跳：锚点 jump 封顶，刷不到分 |
| 5b' | six honest 0.5 A steps (same 3 A) | +0.880 | （5b 的对照：同样 3 Å 分六步诚实推进） |
| 5c | one 3 A jump off the path | -38.198 | 路径外跳跃被无上界的 perp 项重罚 |
| 6a | 10 oracle steps then PHYSICAL_ABORT | -8.867 | 主动提前 PHYSICAL_ABORT |
| 6b | same state, oracle continuation | +5.440 | （同状态正常推进的对照） |
| 6c | same state, standing still | +0.373 | （同状态原地不动的对照） |

检查：oracle_is_highest=通过；half_step_positive_and_lower=通过；tiny_shuffle_negative=通过；loops_not_above_still=通过；wrong_branch_negative=通过；jump_not_better_than_honest=通过；abort_worse_than_continuation=通过；abort_worse_than_standing_still=通过。

`physical_abort_penalty` 在 10 下，提前终止（−8.87）严格劣于同状态 oracle 推进（+5.44）与原地不动（+0.37）。

**真实 BC 标定**（`reward_calibration_bc320.json`：320 条真实 Frozen-BC episode / 7526 步）：`dq_perp` 项占奖励绝对量 67%（progress 20%、path 11%），单步奖励 P50 = -0.090，episode 回报中位 -4.27；BC 回报劣于 −5 / −8 / −10 的 episode 占 164/114/94（/320）。**裁决项 ③**：即使 −10 也不能在左尾根除提前终止套利（perp 项无上界），建议下调 `w_perp` 或为其设上限。

| 冻结常量 | 值 | 定义 |
|---|---|---|
| `l_max` | 0.08 | owner 裁决 |
| `l_ref` | 0.1535408972020069 | P50 of step_length (characteristic BC step length; normalises 平方垂直步长 / l_ref^2) |
| `d_ref` | 0.47718275492367995 | P50 of path_distance |
| `c_ref` | 6.0 | P50 of gradient calls per step |

来源：7,174 个 `CONVERGED` 步 / 320 条真实 Frozen-BC 转移 / 160 个反应（frozen V6 MOVE reference, residual actor exactly 0 (V7-A-equ Frozen-BC transfers)；interaction_train (rp_inputs_5k_v1)）；`config/registry/rp_reward_scales_v1.json`，`normalize_reward_online = false`，内核测试逐项断言。

数据锁档：`config/registry/rp_teacher_train_subset_v1.json`——2,671 反应 / 5,342 条 IRC 曲线，全部 `interaction_train`，与 `checkpoint_select`（=confirm）零交集；seed 17 内部分割 PPO 2,543 / 评估 128；文件 sha256 `70581bf99a92a21f…` 进入配置哈希与 run manifest；缺教师抛 `TEACHER_MISSING`。

## 4. 旧失败样本真实重放（新 `MAXITER_SOFT` 规则）

68 步旧 V6-参考策略失败/软步，ORCA 6.1.1 GFN2-xTB（maxiter 25，ε = 0.0001），墙钟 80.7 s，环境 `rp_environment_v2`。

| 旧状态 | n | 新状态 | 非有限能量 | 最小原子间距 |
|---|---|---|---|---|
| CONSTRAINT_FAIL | 36 | {'CONSTRAINT_FAIL': 16, 'GEOMETRY_FAIL': 6, 'MAXITER_SOFT': 14} | 0 | 0.60 Å |
| MAXITER_SOFT | 24 | {'GEOMETRY_FAIL': 4, 'MAXITER_SOFT': 20} | 0 | 0.66 Å |
| CONVERGED | 8 | {'CONVERGED': 8} | 0 | 0.82 Å |

仍硬失败的 16 条（8 个唯一）均为**几何已收敛**帧：冻结原子漂移 1.25e-04–1.69e-03 Å（中位 1.54e-04），刚超 ε = 1e-4，不在 `MAXITER` 路径上，按规则保持硬失败 → **裁决项 ②**。

**Stage A 失败帧重放**（58 步，50.2 s）：Stage A 训练中被环境判 `GEOMETRY_FAIL` 的 24 帧在 ORCA 层全为 `MAXITER_SOFT`，自由原子残余 RMS 梯度 min/P25/**中位**/P75/max = 0.00204 / 0.00235 / 0.00374 / 0.00515 / 0.00974 Eh/bohr，最大分量中位 0.01097；按限值（RMS ≤ 0.002、最大 ≤ 0.008）通过率 0%，放宽到 2× RMS 限值可通过 62%，5× 可通过 100%——属「差一点」的近收敛帧 → **裁决项 ③**。`CONSTRAINT_FAIL` 14 帧重放 13 条 `CONVERGED`，冻结漂移最大 0.0605 Å（真实约束越界）。

## 5. 学习曲线总表（真实 ORCA）

| 阶段 / 评估点 | episodes | causal_progress_last 均值 [bootstrap CI95] | PHYSICAL_ABORT 率 | MAXITER_SOFT 步率 | direction 均值 | reward 均值 | 步/episode | ORCA 调用/进度 | approx_kl | explained_variance | actor_param_delta 最小 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Stage 0** Frozen-BC 128（基线） | 128 | 0.3906 [0.3354, 0.4475] | 46.1% | 2.2% | -0.046 | -5.28 | 34.3 | 605 | – | – | – |
| **Stage A** Critic Warmup 200 ep（评估时 actor 冻结 = 基线策略） | 200 (+128 评估) | 0.3921 [0.3370, 0.4486] | 46.1% | 2.1% | -0.047 | -5.30 | 34.5 | 607 | 均值 0.00000（训练 batch，actor lr=0） | 逐轮 -0.0002 … +0.0013；末 5 轮均值 +0.0007 | 0.0（冻结） |
| Stage B PPO Canary 300 ep | 未启动 | – | – | – | – | – | – | – | – | – | – |
| Phase 4 Pilot（W=4 3,200 / W=1 1,984） | 未启动 | – | – | – | – | – | – | – | – | – | – |

配对说明：Stage A 末评估与 Stage 0 为同一冻结策略、同一 128 反应与相同 episode 种子——进度 0.3921 vs 0.3906、abort 率 0.461 vs 0.461（差值来自 ORCA/线程调度的数值漂移）。

**Stage A 诊断（门禁 A 未通过的原因）**

- 训练侧 200 episodes / 6,879 步 / 49,272 次 ORCA 梯度调用；终因 {'BUDGET_STOP': 98, 'PHYSICAL_ABORT': 98, 'EXTERNAL_TRUNCATION': 4}；abort 末步状态 {'CONSTRAINT_FAIL': 14, 'GEOMETRY_FAIL': 64, 'MAXITER_SOFT': 20}；abort 发生步 中位 18（P25–P75 10–30）；步状态 {'CONVERGED': 6277, 'MAXITER_SOFT': 165, 'ACTION_ILLEGAL': 355, 'GEOMETRY_FAIL': 64, 'CONSTRAINT_FAIL': 14, 'PARSER_FAIL': 4}。
- 验证侧 128 评估 abort 原因：{'CONSTRAINT_FAIL': 9, 'GEOMETRY_FAIL': 43, 'SOFT_OVERFLOW': 7}。
- 回报方差分解（200 训练 episodes）：非 abort 回报均值 −0.01（sd 2.77，中位 +0.39），abort 回报均值 −10.84（sd 1.88）；abort / 非 abort 组间方差占总方差 **83.9%** → 可用的 critic 必须预测「是否会物理失败」，而 200 条单次访问的反应、3 epoch/轮不足以学到；critic 在每轮 batch 内拟合（value_loss ≈ 8 → 4）但不泛化到下一轮的新反应 → explained_variance ≈ +0.0007（非负，排除 reward/return/mask 符号错误）。
- 结论：`explained_variance` 未「持续为负」（硬停机条件未触发），但远低于 > 0.10 的准入门禁 → **门禁 A 不通过**。

| 准入门禁 | 结果 | 逐项 |
|---|---|---|
| **A（Critic Warmup）** | **未通过** | A1=✗；A2=✓；A3=✓；A4=✓；A5=✓；EV 末 5 轮 +0.0007（门限 0.10）；vmmem 峰值（宿主视图）5.75 GiB < 6.5；host commit 最低 5.36 GiB |
| B（PPO Canary） | 未评估（门禁 A 未通过 + 宿主 commit 熔断触发，按红线不启动） | – |

## 6. 工程资源账单

| 阶段 | 真实 episodes | ORCA 梯度调用 | 墙钟 | vmmem 峰值（宿主视图） | host commit 最低 | /dev/shm 峰值 | 熔断 |
|---|---|---|---|---|---|---|---|
| Stage 0 Frozen-BC 128 | 128 | 30,275 | 854 s（6.67 s/ep，W=4） | 未采样（宿主采样器 08:10 起） | 8.68 GiB（进程内 Guard） | 0.1% | – |
| Stage A Critic Warmup（200 训练 + 128 评估） | 200 (+128) | 49,272（训练；末评估 ≈ 基线同策略 ≈ 3.0e4，未单独落盘） | 44.3 min | 5.75 GiB | 5.36 GiB | 0.1% | `HOST_COMMIT` 熔断于 08:29:13（6.62 GiB < 8.0；评估批次已启动，跑完后停机） |
| 重放 / 探针（诊断） | 8 | 68 + 16 + 58 步 + 8-episode W=4 探针（≈ 260 步） | ≈ 6 min | – | – | – | – |
| **合计（真实 ORCA）** | **464** | **≥ 79,949** | ≈ 0.98 h + 诊断 | 5.75 GiB | **5.36 GiB** | < 0.1% | 1 次（HOST_COMMIT） |

- 熔断时序：08:29:13 Guard 记录 `HOST_COMMIT 6.62 GiB < 8.0`，此时 Stage A 的 20 轮训练已完成、末评估批次（128，W=4）已启动，按设计在批次边界生效——评估于 08:44 跑完，driver 正常收尾；此后**未再启动任何训练**，仅追加 58 步失败帧诊断重放（50 s，W=2，`replay_geometry.py`）用于刻画 §7 裁决项 ① 的证据。

- 宿主内存背景：跑前 WSL 关闭时 commit 余量 12.4 GiB（63 GiB 物理内存 / 84.7 GiB commit 上限，桌面应用占 ~60 GiB）；WSL 运行后 vmmem 3.2 → 5.2–5.8 GiB（ext4 写入与 tmpfs 页缓存不主动归还）；探针期运行净增 ≈ 0.7 GiB，长跑后 vmmem 最高 +2.6 GiB。
- 步状态侧写：Stage A 训练步中 `ACTION_ILLEGAL` 355 / 6,879（5.2%）为 Shield 拒绝（不调用 QC、原帧保留但消耗步预算）；`PARSER_FAIL` 4 条 → `EXTERNAL_TRUNCATION` 4（工程删失）。
- 运行时防线：`OMP/MKL/OPENBLAS/NUMEXPR/ORCA_NUM_THREADS=1`、`%pal nprocs 1 end`；每步私有 scratch 在 `/dev/shm/pes2ts_v7_scratch/`，解析后即删（峰值 < 0.1%）；超时 `killpg` 生效；无残留 orca / otool_xtb；checkpoint / rollout / 日志写 WSL 本地盘（`/root/pes2ts_v7_day2`，归档 `outputs/v7/day2/evidence/day2_warmup_wsl_store.tar.gz`）。
- 收尾：无残留进程，scratch 已清空，Stage A `latest.pt` 与 run manifest 存于 `outputs/v7/day2/checkpoints|manifests/`。

## 7. Go / No-Go 裁决

**裁决：过夜 Pilot（Phase 4）No-Go；Stage B Canary 未启动。** 依据（均为实测）：

1. **准入门禁 A 未通过**：explained_variance 末 5 轮均值 +0.0007（目标 > 0.10）。回报方差的 83.9% 来自「是否物理失败」，200 条单次访问反应不足以让 critic 学到失败风险。
2. **宿主 commit 熔断**：训练中 host commit 余量最低 5.36 GiB，低于本次安全门槛 8 GiB（跑前空闲 10.2 GiB 减 2 GiB 余量），更低于既有 10 GiB（owner 微冒烟特批）/ 12 GiB（降 W 熔断）口径；熔断后按规则保存证据、停机、清场。
3. **基线物理失败率 46.1%**（验证 128；训练侧 49%）：GEOMETRY_FAIL 占验证 abort 的 43/59。在此物理环境下，PPO 的主信号变成「避免 −10 的物理失败」，对「沿 IRC 推进」的学习不可辨。

**不具备启动「全量 3,996 教师包 + 5K 多 seed 正式实验」的条件。**

**Owner 裁决项（按影响排序）**

| # | 事项 | 证据 | 建议 |
|---|---|---|---|
| ① | `MAXITER_SOFT` 残余梯度限值（RMS ≤ 0.002 / 最大 ≤ 0.008 Eh/bohr）对 LooseOpt·MaxIter 25 过严 | Stage A `GEOMETRY_FAIL` 帧中位 RMS 0.0037；2× 限值可通过 62% | 放宽到 ≈0.005 / 0.02 或 在预注册下换 NormalOpt；重放 58 帧脚本可直接复验 |
| ② | 收敛帧 ε = 1e-4 Å 约束越界即硬失败 | 旧失败重放 16/36 条为 CONVERGED 且漂移 1.25e-4–1.7e-3 Å；Stage A `CONSTRAINT_FAIL` 帧漂移可达 0.061 Å（真实越界，应保持硬失败） | 对 CONVERGED 帧统一 0.020 Å 容差，> 0.020 仍硬失败 |
| ③ | `w_perp = 0.10` 使 perp 项占奖励绝对量 67%，BC 回报中位 -4.27 | 标定表 + 六条虚拟轨迹 | 下调 `w_perp`（≈0.01）或为 perp 项设上限后重做标定 |
| ④ | Critic 预热规模 | EV ≈ 0，方差 84% 来自失败事件 | 每反应多次访问（≥ 1,000–2,000 episodes）并先修 ①② 降低失败率，再评估 EV |
| ⑤ | 宿主 commit 余量 | 桌面应用占 ~60 GiB；WSL vmmem 不主动归还 | 过夜跑前关闭浏览器等，或 `.wslconfig` 开 `autoMemoryReclaim`；driver 每 轮 `drop_caches` |

**已交付且可复用**：P0 根因修复与 L4 差分门禁；Reward v2 + 冻结尺度 + 数据锁档（2,671 / 128）；MAXITER_SOFT 状态字段与二级熔断；Stage A/B/Pilot 配置与 driver（`outputs/v7/day2/tools/day2_run.py`，支持断点续跑、周期配对评估、资源熔断）；Stage 0 基线（128）与 Stage A 预热 checkpoint（200 episodes）。

**证据索引**：`baseline_bc_128.json`、`day2_warmup_report.json`、`day2_warmup_gate.json`、`stageA_store_diagnosis.json`、`replay/{maxiter_soft_replay,converged_drift,stageA_failure_frames}.json`、`virtual_trajectories_v2.json`、`reward_calibration_bc320.json`、`host_samples.csv`、`evidence/day2_warmup_wsl_store.tar.gz`、`checkpoints/day2_warmup_latest.pt`。
