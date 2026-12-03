# PES2TS V7.0 RP-RL 冻结研究方案（Relaxed-PES Reinforcement Learning）

> **状态**：Frozen-Preregistered v1.0（研究设计冻结；实际训练须先通过本文 Gate 0–3）
> **层级**：L2 研究方案 / V7.0 = G4.0–G4.1 研究原型
> **取代关系**：按 ADR-0037 取代全阶段方案 v2.0 的 V7.0–V7.3 版本分工；不修改 V5/V6 路线与 R1–R6
> **上游依赖**：[开发宪法](../PES2TS_开发宪法_v1.md)、[ADR-0037](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)、[RP-RL Contract v1](../contracts/PES2TS_RP_RL_Contract_v1.md)、[V6.1 开发设计](PES2TS_V6.1_开发设计文档_v1.0_20261124.md)、[划分标准](PES2TS_训练测试集划分标准_v1_20261120.md)
> **下游消费者**：[代码开发计划](PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md)、[逐层测试与5K并行压测方案](PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md)、ACP 适配、V7 战役配置与独立验收
> **当前版本**：v1.0 @ 2026-12-03

## 0. 一页冻结结论

V7.0 将 PES2TS 从 IRC 监督运动预测推进到真实物理反馈下的递归 MOVE 控制。第一代只研究一个问题：

> 在固定反应核和固定限制性松弛环境中，Residual MOVE 能否利用真实轨迹回报，在保持物理路径质量的同时减少达到高质量 TS 候选的计算成本？

四个模块为 Actor、ACP Physical Environment、Flow Teacher、Critic。IRC 教会模型合理运动，ACP/ORCA 提供实际松弛转移，Bellman/GAE 优化长期收益。

**冻结范围**：固定反应核、单侧 Endpoint→候选提交路径、零初始化等变残差 Actor、Privileged Critic、因果即时奖励与全曲线终局评分、PPO+KL+Flow。

**明确不做**：动态 Top-k、1-hop 主合同、可学习步长/停止/回退、全原子动作、完整 Conditional Flow Matching 生成模型、SAC/TD3/IQL/CQL 大矩阵、端到端 DFT 成功奖励、PES2TS 直启 ORCA。

**当前状态**：方案与合同已冻结，代码和真实能力仍为 `unknown`。本机尚未执行 V7 ORCA、PPO、5K rollout 或 DFT 验证。

## 1. V6 继承与正式放行前提

| 组件 | V7.0 用法 | 放行证据 |
|---|---|---|
| EGNN / LatentBridge | 冻结几何表示 | 冻结 checkpoint、strict load、parity |
| Reference MOVE | 冻结均值 \(\mu_{\rm ref}\) | 零残差 bitwise/容差复现 |
| PROCESS | 冻结诊断与候选排序信号 | V6 闭环校准；q 不单独停止 |
| xTB E/g/Q/WBO | 部署可得的当前状态观测 | 同构型、同方法、有效 mask |
| V6 SFT 控制器 | PPO 前的环境适配参考策略 | 真实闭环优于 Frozen-BC，成本账本完整 |
| Classic/Fallback | 安全对照与回退 | 同预算、同 Shield、同候选预算 |

V6.1 源码或离线特征消融本身不构成闭环 SFT 基线。Wave 0–2 可用测试替身和冻结几何模型开发；**正式 PPO 必须等待 V6 真实闭环基线签名**。

## 2. 固定物理模型

### 2.1 反应核与约化势能面

反应核由有向反应图所有成键、断键和键级变化原子的并集确定，episode 内不变：

\[
\mathcal I_{\mathrm{act}}=\bigcup_{(i,j)\in\Delta\mathcal E}\{i,j\}.
\]

将坐标分为反应核 \(\mathbf x\) 与环境 \(\mathbf y\)：

\[
\mathbf y^*(\mathbf x)=\operatorname{local\,argmin}_{\mathbf y}E(\mathbf x,\mathbf y),
\qquad \bar E(\mathbf x)=E(\mathbf x,\mathbf y^*(\mathbf x)).
\]

充分局部松弛时：

\[
\nabla_{\mathbf x}\bar E=\nabla_{\mathbf x}E(\mathbf x,\mathbf y^*(\mathbf x)),
\qquad
\bar{\mathbf H}=\mathbf H_{xx}-\mathbf H_{xy}\mathbf H_{yy}^{-1}\mathbf H_{yx}.
\]

这些关系解释“环境响应被物理松弛隐式消去”，不证明限制性松弛路径等于质量加权 IRC，也不保证全局环境极小值。`MAXITER_SOFT`、分支切换或 Hessian 奇异时只记录近似有效梯度。

### 2.2 标准转移

\[
\tilde{\mathbf x}_{t+1}=\mathbf x_t+\mathbf a_t^{\mathrm{executed}},
\qquad
\mathbf y_{t+1}=\mathcal O_{\mathrm{ACP}}(\tilde{\mathbf x}_{t+1},\mathbf y_t),
\qquad
\mathbf R_{t+1}=(\tilde{\mathbf x}_{t+1},\mathbf y_{t+1}).
\]

ACP 只能松弛环境原子，不能修正 Actor 已确定的核坐标。原始坐标用于约束检查；对齐坐标用于教师评分；梯度与向量随结构执行同一旋转。

### 2.3 物理配置

| 参数 | 首批冻结值 |
|---|---|
| ACP 工作流 | `OrcaConstrainedOpt`（待实现/验收） |
| 本机候选 ORCA | `/opt/orca_6_1_1/orca`，**6.1.1**；不再把 6.0.x 写成本机事实 |
| Hamiltonian | GFN2-xTB；`otool_xtb` 与兼容 xTB 版本/参数随 manifest 锁定 |
| 优化 | Cartesian 冻结 active atoms，LooseOpt，MaxIter=25 |
| 资源 | 每实例 1 CPU、1 线程；禁止嵌套并行 |
| 溶剂 | None |
| 电荷/多重度 | 继承反应任务并校验 |
| 初始目标位移 | 0.08 Å |
| 单原子动作上限 | 0.20 Å |
| SCF 重试 | 同一父帧、动作减半，最多一次；全部计费 |
| 单 episode | 最多 48 决策步，并受梯度/CPU/wall 预算约束 |

ORCA 输入模板、外部 xTB 调用和进程环境由 ACP 拥有。Wave 0 必须记录实际二进制、依赖和参数 SHA；任何版本变化都创建新 `physics_version`。

### 2.4 梯度与状态机

禁止用 \(\|\mathbf g_{\mathrm{act}}\|>0\) 判断未投影梯度。采用三级验证：同帧坐标一致性、无约束 EnGrad 交叉验证、中心有限差分。若限制性优化输出不能稳定提供同构型未投影梯度，正式 rollout 必须补最终 EnGrad 并计入成本。

状态为 `CONVERGED / MAXITER_SOFT / CONSTRAINT_FAIL / SCF_FAIL / GEOMETRY_FAIL / TIMEOUT / PARSER_FAIL`。正常退出不等于优化收敛，详见合同。

## 3. Flow Teacher：全曲线向量场模仿

本设计准确命名为 **Flow-Matching-inspired Vector Field Imitation**，不是完整 Conditional Flow Matching/CNF 生成器。

### 3.1 单侧教师与离线标准化

分别使用 Reactant→TS 和 Product→TS 的单侧 IRC；后者使用反转有向反应图独立训练。禁止同时输入两端 3D。每条单侧曲线经原子映射、方向、顺序刚体对齐、弧长参数化和分段插值，归一化为 \(s\in[0,1]\)，0=起点，1=TS。

首轮使用统一原子权重和 Cartesian 位移，保持 V6.1 语义；质量加权指标同步记录但不进入主奖励。曲线重采样后评分应稳定。

### 3.2 切向推进与横向纠偏

\[
\mathbf v_t^*=\mathbf v_t^\parallel+\kappa\mathbf v_t^\perp,
\qquad \kappa=0.5.
\]

\[
\mathbf v_t^\parallel=\mathcal A_t[\mathbf R^*(s_t+h_s)-\mathbf R^*(s_t)],
\qquad
\mathbf v_t^\perp=\operatorname{Align}(\mathbf R^*(s_t),\mathbf R_t)-\mathbf R_t.
\]

首轮 \(h_s=0.02\) 为工程初值，须在重采样/敏感性测试后冻结进 campaign config；末端对 \(s_t+h_s\) 截断到 1。教师目标只作用于 active atoms，并经相同 0.20 Å bound。过大横向纠偏必须裁剪，避免强迫 xTB 环境追随其不支持的 DFT 路径。

### 3.3 因果与全局配准分离

| 配准 | 数据 | 用途 | 限制 |
|---|---|---|---|
| 因果局部 | 当前及历史构型 | 即时教师、reward | Actor 不可见真实锚点；Critic 仅见当前/历史 |
| 全局 Monotonic DP/DTW | 完整轨迹 | 终局评分、Benchmark | 不得进入逐步 reward 或 Critic |

因果搜索以先前锚点为中心，首轮前向窗口 `0.05`、最大锚点跳跃 `0.02` 为待 fixture 校准初值；另保留允许 `0.02` 小幅回退的 signed progress，识别单调锚点伪前进。

### 3.4 四维诊断

\[
S_{\mathrm{dir}}=\frac{\sum_t l_t\cos_W(\Delta R_t^{\mathrm{eff}},v_t^*)}{\sum_t l_t+\epsilon},
\qquad l_t=\|\Delta R_t^{\mathrm{eff}}\|_W.
\]

\[
D_{\mathrm{flow}}=\frac{\sum_t\|\Delta R_t^{\mathrm{eff}}-v_t^*\|_W^2}{\sum_t\|v_t^*\|_W^2+\epsilon}.
\]

环境响应效率以 `D_spec` 衡量 spectator 位移相对教师 spectator 分量的误差；推力—松弛余弦仅作诊断。覆盖率 \(S_{\mathrm{cov}}=s_T\)，力指标 \(S_{\mathrm{force}}\) 只作候选诊断，均不替代 OptTS/Freq/IRC。

## 4. Actor、动作概率与 Critic

### 4.1 等变残差高斯策略

\[
\mu_\theta(S_t)=\mu_{\mathrm{ref}}(S_t)+\delta\mu_\theta(S_t),
\qquad
a_t\sim\mathcal N(\mu_\theta(S_t),\sigma^2I),\quad \sigma=0.01\ \mathrm{Å}.
\]

其中 σ 是**每个 active Cartesian 分量**的独立标准差，不是整条向量的径向标准差；K 个核原子的总探索位移随 √3K 累积，必须纳入 rollout 分布检查。固定 σ 时 entropy 对 Actor 无可训练梯度，首轮不设置或宣称 entropy bonus 的探索调节作用。

只训练轻量等变残差头和 Critic；残差末层零初始化。参考模型经 `eval()+no_grad` frozen adapter 调用，所有冻结参数 `requires_grad=False` 且不进入 optimizer；不能直接复用当前默认优化全模型参数的训练态对象。残差优先在 V6.1 `key_v[K,8,3]` 等变基上预测标量系数，不用普通 Cartesian MLP 破坏旋转等变性。reference 输出先投影到 RP active mask，非核原子均值、标准差和采样动作均为零。

PPO 保存 `action_sampled/action_executed/action_mean_old/action_std_old/old_log_prob/action_mask/shield_intervened`。log-prob 是 active 3K 维高斯对原始采样动作的求和。Chemical Shield 对越界/非有限动作 typed rejection，**不 clamp**；非法动作不提交 QC。SCF 减半重试是环境内部、单独计费的 attempt，不能篡改旧策略概率。

### 4.2 状态与信息防火墙

Actor 使用当前 XYZ、反应图、active mask、当前真实 E/g/Q/WBO 及 mask、PROCESS 输出、上一步有效运动和剩余预算。在线能量参考只允许部署合法的 `start` 语义（例如经核验的 `eg11_es`），禁止把历史 `eg11/x0` 在线化；Q/WBO 缺失必须显式 mask，不能用零值冒充有效观测。禁止使用真实 IRC 进度、参考 TS、完整参考弧长或任何未来量。

Critic 使用冻结 EGNN 池化表示、Actor 可观测标量，以及训练期当前/历史的因果进度和局部偏离 \(s_t^*,d_t^*\)。禁止输入后半段轨迹、未来能垒、全局 DP 结果或最终评分。Critic 是轻量标量 MLP，不新建大型 GNN。

## 5. 奖励与终局评分

### 5.1 即时奖励

\[
r_t=w_dr_t^{\mathrm{dir}}+w_pr_t^{\mathrm{progress}}-w_cr_t^{\mathrm{cost}}-w_fr_t^{\mathrm{fail}}.
\]

\[
r_t^{\mathrm{dir}}=\frac{\min(l_t,l_{\max})}{L^*}\cos_W(\Delta R_t^{\mathrm{eff}},v_t^*),
\qquad r_t^{\mathrm{progress}}=s_{t+1}-s_t,
\qquad r_t^{\mathrm{cost}}=C_t/C_{\mathrm{ref}}.
\]

`C_t` 优先为真实梯度调用数，包含重试和补算；`C_ref` 与 `l_max` 从 Frozen-BC train rollout 的预注册分位数确定并冻结，不能用 dev/family 调参。

失败项：CONVERGED=0，MAXITER_SOFT=0.1，HARD_FAIL=1。

### 5.2 终局奖励

\[
R_T=w_TS_{\mathrm{cov}}-w_gD_{\mathrm{flow}}-w_bD_{\mathrm{backtrack}}.
\]

首轮 \(\gamma=1\)、GAE \(\lambda=0.95\)。不把同一全曲线方向/MSE 信号重复叠加到即时与终局奖励。进度是任务目标的一部分，不宣称 PBRS 策略不变性。

| 权重 | 值 | 权重 | 值 |
|---|---:|---|---:|
| \(w_d\) 方向 | 1.00 | \(w_p\) 进度 | 1.00 |
| \(w_c\) 成本 | 0.20 | \(w_f\) 失败 | 2.00 |
| \(w_T\) 覆盖率 | 1.00 | \(w_g\) 终局位移误差 | 0.50 |
| \(w_b\) 回退 | 0.50 | KL 系数 | 0.05 |

正式 PPO 前用 BC rollout 报告各项均值、标准差、P50/P95 和梯度贡献；若单项在量级上主导，先在 train 内冻结归一化修正并提升 reward spec 版本。

## 6. 总损失与训练阶段

\[
\mathcal L=\mathcal L_{\mathrm{PPO}}+c_v\mathcal L_{\mathrm{value}}+\beta\mathcal L_{\mathrm{KL}}+\lambda_{\mathrm{FM}}\mathcal L_{\mathrm{flow}}.
\]

\[
\mathcal L_{\mathrm{flow}}=\mathbb E_{\tau,t}\left[\frac{\|\mu_\theta^{\mathrm{act}}(S_t)-a_t^*\|_2^2}{|\mathcal I_{\mathrm{act}}|d_0^2}\right],
\qquad a_t^*=\operatorname{Bound}((v_t^*)_{\mathrm{act}}),\quad d_0=0.08\ \mathrm{Å}.
\]

Flow loss 是降低探索难度的教师正则，不是对 ACP/ORCA 计算图的反向传播，也不是全局松弛轨迹目标的无偏梯度。

### 6.1 超参数

| 参数 | 值 | 参数 | 值 |
|---|---:|---|---:|
| Actor LR | \(10^{-4}\) | Critic LR | \(3\times10^{-4}\) |
| PPO clip | 0.15 | PPO epochs | 4 |
| gamma / GAE lambda | 1.0 / 0.95 | 初始 sigma | 0.01 Å |
| value coefficient | 0.5 | KL coefficient | 0.05 |
| Flow coefficient | 0.5 | gradient clip | 0.5 |
| episode max steps | 48 | 收集批量 B | 32 episodes |
| smoke worker W | 1→4 | feasibility 候选 W | 8（压测后冻结） |
| PPO `U_max` | 100 iterations/seed/RL arm | minibatch | 按 8 条轨迹等效步数，记录实际 transitions |

### 6.2 四级训练

| 阶段 | 内容 | 退出条件 |
|---|---|---|
| Stage 0 Offline BC | 冻结 V6 参考策略 | parity 与资产签名 |
| Stage 1 On-policy Flow | 3–5 轮真实访问状态上的 DAgger 式监督适配（不是 PPO on-policy 样本）；每轮 128 条 train episodes，非全 5K | 冻结适配参考策略，证明相对 V7-A 的收益或保留负结果 |
| Stage 2 PPO+KL+Flow | 每轮新采集 B=32；100 iterations/seed；仅当前 batch 更新 4 epochs | 相对在线 Flow 有可复现长程收益/成本改善 |
| Stage 3 Physical Validation | 冻结 checkpoint 后独立 OptTS/Freq/IRC | verified TS 与全量成本结论 |

Stage 1 的适配模型成为 Stage 2 KL 锚点；原始 V6 权重永久保留作 V7-A 对照。每轮采集、评分、GAE、更新、独立验证、归档按此顺序，禁止运行中逐步更新在线 worker 的权重。

## 7. Oracle Feasibility 与最小消融

### 7.1 Oracle 先行

从 5K 的 interaction-train 侧按反应族、原子数、核大小和路径长度分层选 32 条，直接用金标准 IRC 核坐标驱动 ACP，环境原子松弛。比较 Oracle-relaxed 与 IRC，分解“物理环境失配”和“策略控制误差”。

- Oracle 已明显偏离/副反应：先修环境或 active core，不启动 PPO。
- Oracle 可达但 Frozen-BC 差：做 Stage 1 分布适配。
- Oracle 与 BC 都好而 PPO 无增益：保留“RL 非必要”的负结论。
- 路径相似但 OptTS 失败：不得把路径相似度升级为成功标签。

### 7.2 消融矩阵

| Run | 环境 | 策略/训练 | 归因 |
|---|---|---|---|
| V6-BASE | 既有 xTB 单点/基线环境 | V6 BC，使用同一 RP active mask | 原始对照 |
| V7-A | ACP Relax | 冻结 BC，使用同一 RP active mask | 物理算子贡献 |
| V7-B | ACP Relax | 在线 Flow | 分布适配贡献 |
| V7-C | ACP Relax | PPO+KL | 纯 RL 贡献 |
| V7-D | ACP Relax | PPO+KL+Flow | 完整模型 |
| V7-ORACLE | ACP Relax | 金标准核坐标 | 环境可达性，不作部署对照 |

先 128 个唯一任务的工程可行性，再 512 个唯一任务的配对 pilot；学习臂 B/C/D 至少三 seed，V6-BASE/V7-A 使用对应 seed checkpoint。5K 阶段只对预注册 finalists 与必要 baseline 扩量，不将六组×三 seed 在全 5K 上无差别重复。`U_max=100` 是每个 PPO arm、每个 seed 的在线采集轮数；若 C/D 都完成该上限，仅 PPO 采集总数为 `2×3×100×32=19,200 episodes`，必须与 5,000 唯一任务及冻结评估 episodes 分账。详见测试方案。

## 8. 首批 5K 数据协议

### 8.1 已冻结身份

- 来源：`data/manifests/v53mp_split_50k_ids_v1.json` 的 `subsets.pool["5k"]`。
- 父 SHA：`c0d2cb2aabde403277d413a113f57924877cc370784865e65951678690b7d7f3`。
- 5K ID SHA：`sha256("\\n".join(ids))`（无末尾换行）= `8e6b85f41d372791c645e9bd6f3feaa1261bbc0e06ac4f0bd568240e18e18bbc`。
- 5,000 唯一、50K 严格前缀、与 dev/confirm ID 交集 0；WSL 真身与仓库副本 SHA 一致。
- 历史同名单记录为 4,994 个 canonical reaction groups；Wave 0 须按当前 crosswalk 复核，所有统计以 CRG 为独立单位。

### 8.2 角色与扩量

每 seed 用现有 curve 级 80/20 inner split：约 4,000 interaction-train，约 1,000 inner-dev，仅用于 on-policy 采集和选择。它不是独立测试集；BC 已见过这些曲线，故只能证明真实闭环中的增量适应，不能证明化学泛化。

扩量顺序固定为 8 smoke → 32 Oracle → 128 feasibility → 512 pilot → 5K cohort。物理失败、无资格、超时和删失保留，不按结果换样本。最终外部评测需另冻结 V7 evaluation plan；confirm 永不用于本批训练、选择或压测。

## 9. 成本模型与本机预算

\[
N_{\mathrm{grad}}=N_{\mathrm{episodes}}\times\bar T\times\bar K,
\qquad C_{\mathrm{CPUh}}=N_{\mathrm{grad}}\times\bar t_g/3600,
\qquad T_{\mathrm{wall}}=C_{\mathrm{CPUh}}/(W\eta).
\]

其中 \(W\) 是真实单线程 worker 数，\(\eta\) 是相对 W=1 的并行效率。B 是收集批量，不等于 W。

仅用草案假设 \(\bar T=30,\bar K=12,\bar t_g=0.5s\)：

| 工作量 | episodes | 梯度调用 | CPU 核时 | W=8、η=0.75 理想估算 |
|---|---:|---:|---:|---:|
| 128 feasibility 单遍 | 128 | 46,080 | 6.4 h | 1.07 h |
| 512 pilot 单遍 | 512 | 184,320 | 25.6 h | 4.27 h |
| 5K 全量单遍 | 5,000 | 1,800,000 | 250 h | 41.67 h |
| PPO 100×32，单 seed | 3,200 | 1,152,000 | 160 h | 26.67 h |
| Stage 1 三轮×128 | 384 | 138,240 | 19.2 h | 3.20 h |

这些是预算估算而非实测；不含进程启动、I/O、失败重试、额外 EnGrad、GPU 更新和 DFT 验证。首批以 128/512 实测分布替换估算后再签 5K 预算。

本机为 Ryzen 9 7950X 16C/32T、63.15 GiB RAM、RTX 4060 Ti 8 GiB；E: 当前约 210 GiB 可用。GPU 只跑单 learner，rollout Actor 默认 CPU 推理，避免多 worker 争用 8 GiB 显存。真实 QC 经 WSL/ACP，沿用 36 GB WSL 上限、swap=0、cgroup、宿主 commit 和 Event 2004 门。

## 10. 候选、终止与严格成功

确定性 Candidate Buffer 保存 `highest_energy_frame / best_process_frame / low_gradient_near_peak_frame`。Top-1 使用统一规则，Top-3 仅作同预算补充实验。候选提交由外部控制器决定，PROCESS 不单独触发，q 不升级为停止真值。

最终科学指标：

- **P0**：Verified Target TS Success；CPU core-hours/verified TS；total gradients/verified TS；OptTS attempts/verified TS。
- **P1**：全曲线方向、Flow error、coverage、ORCA 收敛率、hard failure rate。
- **P2**：TS RMSD（只作几何诊断）。

\[
C_{\mathrm{verified}}=\frac{\sum_{i\in\mathrm{all}}C_i}{\sum_{i\in\mathrm{all}}Y_i}.
\]

分母含全部冻结输入；零成功时单位成本不可定义，报告总成本和零覆盖。xTB 候选进入 DFT 前必须经过独立 preparation，不直接宣称跨理论等级成功。

## 11. 总体验收门

| Gate | 硬条件 | 未通过动作 |
|---|---|---|
| G0 数据/物理合同 | 映射、电荷、多重度、单位、ACP 版本、真实冻结约束、EnGrad/有限差分全过 | 禁止教师联调 |
| G1 Teacher/Oracle | 自评分、重采样、偏移/停滞/回退 fixture；32 Oracle 达到预注册可达性 | 修环境/教师，禁 PPO |
| G2 BC/Flow 基线 | V6 parity、无泄漏、零残差、概率/Shield、V7-A/B 成本和收敛分布 | 修基线，禁 PPO |
| G3 RL 工程 | GAE/terminated/truncated、on-policy 消耗、三 seed 小批稳定、独立 Benchmark | 禁扩量 |
| G4 5K/科学 | 资源 preflight、预算签认、冻结 finalists、全费用、独立验证 | 降级到上一规模 |

建议研究目标（不是现有结果）：约束完整性 100%、未来泄漏 0、步级正常收敛率≥90%、coverage≥90%、方向中位数≥0.85或接近 Oracle、V7-D 相对 V7-B 有独立可测收益、verified TS 成功率不低于 V6 baseline、单位成功总成本争取降低≥20%。阈值须在 Oracle/BC 后最终签认。

## 12. 版本边界

V7.0 仅交付固定核 RP-RL、全曲线教师和 Residual MOVE PPO。V7.1 才能研究动态反应核、自适应步长、STOP 成功概率与 Offline RL；多理论等级主动切换、多路径搜索和端到端真实 OptTS 奖励属于更后续版本。

最终科学命题为：

\[
\boxed{\text{Chemical Prior}+\text{Physical Relaxation}+\text{Learned Vector Field}+\text{Optimal Control}}
\]

但第一代是否成立必须由真实路径与成本证明，而不是由模块名称或代理分数证明。
