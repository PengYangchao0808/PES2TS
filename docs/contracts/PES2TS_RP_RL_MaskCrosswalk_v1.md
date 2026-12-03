# PES2TS RP-RL Mask Crosswalk v1（三套 active mask 显式对照）

> **状态**：Active-Normative（Wave 0 产物；仅适用于 ADR-0037 的 V7.0 研究原型，实现一致性由 L1 `U-PHY-02` 验收）
> **层级**：L1 版本化接口对照 / G4.0–G4.1
> **取代关系**：不取代任何合同；补充 [RP-RL Contract v1](PES2TS_RP_RL_Contract_v1.md) §2.1 的 mask 映射条款
> **上游依赖**：[RP-RL Contract v1](PES2TS_RP_RL_Contract_v1.md)、[ADR-0037 D7](../design/decisions/ADR-0037-V7.0-RP-RL物理闭环与首批5K实验.md)、[GeometryPolicyContract v2](PES2TS_GeometryPolicyContract_v2.md)
> **下游消费者**：`pes2ts_core/g1/active_core.py::select_active_core`、`pes2ts_v5/data/rp_views.py`、`models/rp_rl/actor.py` 的 frozen reference 投影、L1 测试 `U-PHY-02`
> **当前版本**：v1.0 @ 2026-12-03

## 1. 目的

V7 之前存在三套语义不同的“active/driver”原子集合。本对照表把它们显式区分，规定 V7 的**唯一合同 mask**，并给出把另外两套映射到合同 mask 的规则。任何 V7 代码不得隐式假设三者相等。

## 2. 三套 mask

| 名称 | 来源 | 定义 | 典型大小 | 用途 |
|---|---|---|---|---|
| **RP active core**（合同） | `pes2ts_core/g1/active_core.py::select_active_core` | 有向反应图键编辑边集合 ΔE 的原子并集；0-based 冻结原子顺序；episode 内不变 | \|ΔE 原子\| | Actor 动作维、Shield、约束冻结、奖励、所有因果消融 |
| **V6 forward-view key mask** | `pes2ts_v5/data/forward_view_build.py:163-169`（`key_atoms` = `intent.delta_b≠0` 键两端 ∪ `intent.cv_coordinates` 原子对，`CV_MAX=4`） | RP 原子 + CV 原子（当前视图额外纳入） | ≥ RP | V6 reference MOVE 前向的 key 集合；仅作 frozen reference 输入 |
| **Classic driver mask** | `pes2ts_core/generation/planning/chemical_control.py:9-10,36`（`K` = 全部 `role=="driver"` 原子并集，含转移 H 与每个成/断键两端；缺失 edit 端点即 `ChemicalControlError`） | 全部 driver 原子（历史闭环控制语义） | 通常 ≥ RP | 既有 Classic 回退与历史候选；不作 V7 Actor 动作维 |

## 3. 映射规则（Wave 0 冻结）

1. **合同 mask 是分母**：Actor 均值、std、采样动作、log-prob、教师目标位移与奖励一律只在 RP active core 上定义；非 RP 分量必须严格为 0。
2. **RP ⊆ forward-view key**：frozen reference 在原 forward-view 上前向，输出按原子 position 投影到 RP；被丢弃的 CV 原子分量记日志、不入损失。V6-BASE 与 V7-A 使用同一 RP mask。
3. **RP vs Classic driver**：逐 episode 断言 `RP ⊆ driver`；若 Classic driver 含 RP 以外原子，其动作不得进入 V7 动作空间，只能作为 Classic 回退候选的内部语义。
4. **下标语义**：所有 mask 使用冻结原子顺序的 0-based position；禁止用 map-id 作数组下标；原子置换须经显式映射回原顺序后再比较。
5. **断言位置**：`rp_views.build_actor_view` 入口断言 mask 形状/布尔 dtype/非空核；`select_active_core` 对空核 typed rejection。
6. **1-hop 扩展**：不是本合同的 mask 变体，只能作为独立 campaign 另立 config。

## 4. 验收

- L1 `U-PHY-02`：对每个 fixture 反应同时构造三套 mask，核对包含关系、映射后一致性、非 RP 均值/std/action = 0。
- 每个 episode 开始时记录三套 mask 的 SHA 到 run manifest；变化即失败。

## 5. 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0 | 2026-12-03 | Wave 0 首次成文：RP active core / V6 forward-view key mask / Classic driver mask 三表对照与映射规则。 |
