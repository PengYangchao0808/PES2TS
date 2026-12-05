# PES2TS 文档索引

> **状态**：Canonical（人工导航短索引；详细历史见档案树）
> **层级**：L0 治理 / 导航
> **取代关系**：取代 2026-11-21 之前的长索引（历史条目见 `docs/archive_tree/_INDEX.md`）
> **上游依赖**：ADR-0035、归档方案 v2.0、档案树
> **下游消费者**：全体读者、AI 会话
> **当前版本**：v2.0 @ 2026-11-22（短索引）

## 四个入口

1. **想了解项目怎么走到今天** → `docs/archive_tree/README.md`（7 期 / 17 条目，含每期核心思路、关键决策、成果与负结果）
2. **想知道当前该按什么执行** → 治理与现行文档（下表）
3. **想查历史证据/负结果** → `docs/archive_tree/90_evidence/negative_results.md` 与 `docs/archive_tree/_INDEX.md`
4. **想知道文档怎么维护** → `docs/infra/doc_cleanup/20261121/MAINTENANCE.md` + `ADR-0035`

## 治理与索引

| 文档 | 说明 |
|---|---|
| `docs/PES2TS_开发宪法_v1.md` | 规范根（SSOT，内容 v2.10；三板块所有权与历史冻结增量） |
| `AGENT.md` | 宪法执行投影（v4.0 三板块版；≤150 行） |
| `docs/plans/PES2TS_阶段定义_G0-G3.md` | 阶段与边界唯一来源 |
| `docs/plans/PES2TS_完整开发流方案_整合版_v1.md` | 流程总纲 |
| `docs/plans/PES2TS_文档修订台账.md` | 变更流水（含退役/档案条目登记） |
| `docs/infra/PES2TS_开发文档规范化归档方案_v2_20261121.md` | 状态机/命名/元数据/归档规则 |
| `docs/infra/PES2TS_开发档案树与文档清理方案_v1_20261121.md` | 本次清理方案与执行记录 |
| `docs/design/decisions/ADR-0035-文档生命周期与退役政策.md` | 退役政策 |

## 现行合同

| 文档 | 说明 |
|---|---|
| `docs/contracts/PES2TS_MoveProcessContract_v1.md` | 唯一任务合同（MOVE/PROCESS/No-Move/TS） |
| `docs/contracts/PES2TS_ReactionIntent_Contract_v2.md` | 反应意图输入合同 |
| `docs/contracts/PES2TS_GeometryPolicyContract_v2.md` | 几何策略合同 |
| `docs/contracts/PES2TS_contracts_v1.md` | 数据/接口契约总表 |
| `docs/contracts/PES2TS_ACP字段映射_v1.md` | ACP 字段映射 |
| `docs/contracts/PES2TS_数据规范与ACP对接优化方案.md` | 数据规范与对接 |
| [PES2TS RP-RL Contract v1](contracts/PES2TS_RP_RL_Contract_v1.md) | **Active-Normative（仅 V7.0 研究原型；v1.1）**：固定反应核、经 `RelaxBackend` 的 Relax 转移（本地 ORCA 执行器 `LocalOrcaRelaxBackend` 现行，owner 2026-12-03 裁决；ACP 后续）、动作概率/Shield、四类记录 schema、信息分区与终止语义；不取代 MoveProcessContract 的 No-Move |
| [PES2TS RP-RL Mask Crosswalk v1](contracts/PES2TS_RP_RL_MaskCrosswalk_v1.md) | 三套 mask 显式对照：RP active core vs V6 forward-view key mask vs Classic driver mask（Wave 0 产物） |

## 现行计划与设计

| 文档 | 说明 |
|---|---|
| [PES2TS V7.0 RP-RL 冻结研究方案](plans/PES2TS_V7.0_RP-RL_冻结研究方案_v1.0_20261203.md) | **Frozen-Preregistered（2026-12-03）**：固定反应核+限制性松弛（执行经本地 ORCA 执行器，owner 2026-12-03 裁决）、单侧 IRC 全曲线教师（κ=0.5）、零初始化等变残差 Actor、特权 Critic、PPO+KL+Flow、Oracle/六臂消融、首批 5K 数据角色与成本模型 |
| [PES2TS V7.0 代码开发与并行实施计划](plans/PES2TS_V7.0_代码开发与并行实施计划_v1.0_20261203.md) | **Active-Proposed（v1.1）**：三板块文件级落点、`RelaxBackend` 协议与 `pes2ts_core/integration/local_orca/` 本地 ORCA 执行器（owner 2026-12-03 裁决；ACP-RP-1/2/3 延后）、Wave 0–4 工作包、四 Agent 并行、PPO 实现断言、PR/DoD 与 LOC 预算（28,000） |
| [PES2TS V7.0 代码体系：位置、规模与复用依赖](plans/PES2TS_V7.0_代码体系_位置规模与复用依赖_v1.0_20261203.md) | **Active-Proposed（v1.1）**：实测 129 文件/25,202 LOC，owner 批准 `MAX_ACTIVE_LOC` **28,000**（Wave 台账 170/220/900/1,170）、A/B/C/D 复用清单（含 dormant `generation/planning` 认领）、约 4,360 行新增估算、新→旧依赖矩阵（ORCA 执行由 `local_orca/` 本地执行器承担，ACP 仅模式参考）与 8 步整合顺序 |
| [PES2TS V7.0 逐层测试与 5K 并行压测方案](plans/PES2TS_V7.0_逐层测试与5K并行压测方案_v1.0_20261203.md) | **Frozen-Preregistered（v1.1）**：L0–L10 测试矩阵、本地 ORCA 8-episode smoke（owner 2026-12-03 裁决）→32 Oracle→128→512→5K 扩量门、24H 窗口熔断规则、本机 W 压力矩阵与停止条件、三本 episode 账分账 |
| `docs/plans/PES2TS_V5-V7_全阶段研发与Benchmark方案_v2.0_20261121.md` | **路线重规划（Active-Proposed）**：V5 离线架构 Benchmark / V6 真实闭环校准 / V7 RL 成本优化；12 里程碑 + Go/No-Go（V5 章已由下一行 v2.1 细化取代） |
| `docs/plans/PES2TS_V5_深度模型架构Benchmark方案_v2.1_20261122.md` | **V5 详细实验方案（Active-Proposed）**：14 架构/五大范式、V5.5 轨迹级数据冻结、四测试集 OOD、三层公平对照、122 次训练预算 |
| `docs/plans/PES2TS_V5后续阶段训练大纲_v1_20261123.md` | **V5 训练执行大纲（Active）**：工作盘点、V5.5 数据地基→V5.8 训练矩阵、122 run 预算、里程碑 Go/No-Go、WSL 稳定性前置与文档同步关系 |
| `docs/plans/PES2TS_本地数据资产整合与数据工程方案_v1_20261123.md` | **本地数据资产与数据工程（Active-Proposed）**：五类资产账本（Windows 139.5 GB + WSL 182 GB）、五层划分与能量/梯度通道登记、xTB 单点数据集三层接入工程（reader/index + 帧对齐视图 + G1 消费者）、V5/V6 落位矩阵、M1–M11 裁决与 D0–D5 执行路线 |
| `docs/plans/PES2TS_V5-V7_反应意图条件化与低维生长方案_v3.0_20261020.md` | V5 反应意图条件化主线（V5.5–V5.8 规划由 v2.0/v2.1 修订） |
| `docs/plans/PES2TS_V5.4.3_双Decoder_50K_全面开发与训练方案_v1.0_20261102.md` | 最近已执行战役方案（状态见文件头） |
| `docs/plans/PES2TS_V5.4.3_WP执行清单_v1.0_20261102.md` | 最近战役 WP 清单 |
| [PES2TS V6.1 开发设计文档](plans/PES2TS_V6.1_开发设计文档_v1.0_20261124.md) | **Active-Proposed**。xTB 特征库、M1/P3 接入和两条消融执行路线 |
| [PES2TS V6.1 开发与训练执行清单](plans/PES2TS_V6.1_开发与训练执行清单_v1.0_20261124.md) | **Active-Proposed**。DSH 数据、复现、筛选和冻结评测门禁 |
| `docs/plans/PES2TS_V5.3-MP_大规模MOVE-PROCESS联合训练计划_v1_20261021.md` | V5.3-MP 战役（已执行） |
| `docs/plans/PES2TS_V5.4.2_Backbone_50K_详细阶段实施方案_v1.0_20261029.md` | V5.4.2 战役（已执行） |
| `docs/plans/PES2TS_整体开发与发布方案_v2.md` | 项目级发布主方案 |
| `docs/plans/PES2TS_训练测试集划分标准_v1_20261120.md` | 数据划分与来源 |
| `docs/design/PES2TS_CODE_MAP_v3_20261123.md` | **代码地图 v3（Historical，停更）**：2026-11-23 五功能区时点快照；三板块布局后活地图 = 目录树 + `infra/governance/arch_guard.py` |
| `docs/design/PES2TS_CODE_MAP_v2_20261018.md` | 代码地图 v2（历史版；现行见 v3，v2 的 planned 区块已由 v3 收敛登记） |
| `docs/design/PES2TS_G_V_MAPPING_v1_20261018.md` | G–V 映射（生成物，勿手改） |
| `docs/design/PES2TS_科学叙事与论文技术总纲_v1_20261124.md` | **科学叙事母版 + 论文全文草稿（Active-Proposed，v1.3）**：§1 定位与统一理论命题、§2 背景；**§3–§8 即论文第 2–7 章完整正文**——物理假设与数学推导（微扰/低维有效 PES/逆向 IRC 参数化、H1–H3 与实验 I–III）、两阶段解耦模型架构（EGNN+事件图、等变方向基残差、复合损失、架构筛选与 V5.3-MP/V5.4.2/V5.4.3 实证）、数据与图论约束工程（Reaction-QM、首次接触教师、CRG/家族划分）、单端点闭环算法（**Algorithm 1**、TS 候选截取、OptTS/IRC 验真、D3 式成本分解）、五张主图验证方案（严格成功定义、TSR(B)/成本前沿、跨家族/跨泛函迁移）、BC→在线 RL 演进（CMDP、成本感知奖励、IQL）；§9–§12 为 Scope & Limitations、Conclusion、中英文摘要与 R1–R20 补充文献；§13 使用建议、§14 工程依据索引（含数值/协议锚点与"待执行"边界）；工程审计细节不入正文 |
| `docs/design/decisions/` | ADR-0001…0037（全部保留；0036 = 五功能区与单一训练引擎；0037 = V7.0 RP-RL 物理闭环与首批 5K 实验裁决） |

## 证据与运维

| 文档 | 说明 |
|---|---|
| `docs/archive_tree/` | 7 期 / 17 条目开发档案（历史结论入口） |
| `docs/agent_runs/README.md` | 战役编排/交接说明 |
| `docs/infra/PES2TS_WSL稳定运行与内存治理方案_v1_20261122.md` | **WSL 稳定运行与内存治理（Active）**：四层防线、阈值、SOP、preflight/回收/受限运行脚本 |
| `docs/infra/doc_audit/20261121/README.md` | 2026-11-21 全量文档审计证据 |
| `docs/reports/PES2TS_开发进度报告_v1_20261123.md` | **开发进度报告 v1（Evidence-ReadOnly，宪法×最新方案×仓库现状）**：G0–G4 能力进度（§11.5 四词）、V 轴 26 注册战役 + 计划 14 战役、里程碑 M0–M8、数据仓/划分/清理实测、代码库就绪度、治理漂移 G-01…G-12、重构工作包 R1–R7、风险与 owner 决策清单；供进一步重构使用 |
| `docs/reports/PES2TS_代码情况报告_v2_20261123.md` | **当前代码情况报告 v2（Active-Reference，重组后口径）**：五区账本（1,685 文件/1,027 `.py`/452,175 行）、四层契约实现度、健康度（lint/长函数/未接线/测试分层/门禁）、R1–R6 复审、owner 决策与工程待办、调整指南（改什么→动哪里→跑什么）、复现附录；取代 v1 |
| `docs/reports/PES2TS_代码探查报告_v1_20261123.md` | 代码清点与归档依据 v1（历史：重组前 991 文件/443,792 行清点、40 个疑似遗留模块分类、R1–R6 审计、四类归档建议）；现行口径见 v2 |
| [PES2TS V7.0 24H 执行报告](reports/PES2TS_V7.0_24H执行报告_20261203.md) | **Evidence-ReadOnly**：V7.0 RP-RL 24h 冲刺（Wave 0–PR07、L0–L7、744 条真实 ORCA 轨迹）的 commit/LOC 台账、门禁输出、四份核心报告指标（W\*=1；Oracle 99% CONVERGED 未否决；V7-A→V7-B 方向分 +0.074 显著；runner 路径 actor 零更新缺陷）、Day 2 预算与 Go/No-Go |
| [PES2TS V7.0 Day-2 24H Pilot 实证报告](reports/PES2TS_V7.0_Day2_24H_Pilot实证报告_20261205.md) | **Evidence-ReadOnly**：Day 2（2026-12-05）——LOC 30,052→29,764；P0「actor 零更新」根因 = `minibatch_size=1` × 按 minibatch 归一化优势（更正前报告推测）+ AdamW 默认 weight decay 掩盖停滞；Reward schema v2 与冻结尺度（`l_ref` 0.1535 Å / `d_ref` 0.4772 Å / `c_ref` 6.0）+ 2,671 教师子集锁档；六条虚拟轨迹排序全符合；旧失败 68 步真实重放（14/36 救助）；Stage 0 Frozen-BC 128 基线（进度 0.391，abort 46.1%）；Stage A 预热 200 ep **门禁 A 未通过**（explained_variance ≈ +0.0007）+ 宿主 commit 熔断 → **过夜 Pilot No-Go**，五项 owner 裁决项 |
| `docs/reports/PES2TS_代码分区重构执行记录_v1_20261123.md` | **五功能区重构执行记录（Evidence-ReadOnly）**：提交 `ccd31f2` 的 575 重命名/0 删除、迁移计数、四个合同与五道硬门、门禁实跑；§12 清场与冷存（2026-11-24） |

## 三板块清场（2026-11-24，提交 `45797cc`）

- **冷存**：`archive/`、`tests/legacy/`、`pes2ts_core/pesn/` 从 master 移出（清场提交 `45797cc`：764 文件，+428/−313,708 行）；完整历史保存在只读分支 `frozen/v4-v54-history` 与 tag `archive/pre-v55-legacy-20261123`、`archive/v5x-reorg-20261123`；`pes2ts_core/pesn/contracts/` 迁至 `pes2ts_core/contracts/`（活跃代码继续使用）。
- **活依赖**：数据读取迁至 `pes2ts_data/readers/`（v1.0.0，纯 numpy/pyarrow 只读）；唯一 R1 桥 = `pes2ts_data/truth_bridge.py`。
- **治理同步**：宪法 **v2.10**、`AGENT.md` **v4.0**（三板块/唯一入口/四条工程红线）、CODE_MAP v3 标 **Historical**、`check_docs_links.py` 增加 frozen-history WARN 策略（archive/tests-legacy/pesn/scripts/config-campaigns 历史链接不再阻断 CI）。清场后实测：`docs_consistency --strict` CLEAN（155 文件）、`check_docs_links` 0 error（167 docs，23 条 frozen-history 容忍）、`render_gv_map --check` current、`pytest -q tests/kernel` 44 passed。
| `docs/infra/doc_cleanup/20261121/README.md` | 本次清理证据与维护机制 |

## 历史

- 档案树索引：`docs/archive_tree/_INDEX.md`
- 已退役文档：从 `pre-doc-purge-20261121` tag 或 `git log --diff-filter=D` 恢复；退役流水见 `docs/infra/doc_cleanup/20261121/RETIRE_LOG.md`
