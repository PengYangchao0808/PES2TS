# PES2TS V6.1 开发与训练执行清单

> **状态**：Active-Proposed，待 DSH 逐项验收。  
> **层级**：L2 执行层 / 依赖顺序与放行。  
> **取代关系**：落地 V6.1 草案的执行清单，工程规格以配套设计为准。  
> **上游依赖**：[V6.1 开发设计文档](PES2TS_V6.1_开发设计文档_v1.0_20261124.md)、[开发宪法](../PES2TS_开发宪法_v1.md)、[ADR-0036](../design/decisions/ADR-0036-功能分区与单一训练引擎.md)。  
> **下游消费者**：DSH、训练执行者、冻结评测执行者。  
> **当前版本**：v1.0 @ 2026-11-24。

方案 1 使用现有 E/g 零重算，在 50k 池内完成 11 组消融。方案 2 在补齐并授权评测资产后验收冻结 dev 和 `family_holdout`，B/Q 两侧齐备才切 13 组。路径以仓库根为准，WSL 数据路径用绝对路径。`reader`、图批和评测 plan 接入完成后执行本清单中对应的新命令。每项勾选时在 runplan 填入证据路径、SHA 和完成日期。

## Milestone 1 · 数据与特征库

- [ ] **1.1 核对源通道与冻结集合**
  - 涉及文件 — `data/manifests/{xtb_singlepoints_train_fit_v1,pesn_irc_split_ids_v1,v53mp_split_50k_ids_v1}.json`，`/pes2ts_datastore/01_master_index/{datastore_registry.json,frame_crosswalk.parquet,xtb_row_ledger.parquet}`，`/pes2ts_datastore/02_core_tensors/xtb_channel/xtb_points.parquet`
  - 验证命令或判据 — 实读 Parquet footer 和结果样本，核对 Ha、Ha/Bohr、行数及源 SHA。50k 匹配成功帧 1,147,384 / 5,714,690，dev、family 成功覆盖为零；按曲线与帧分别计算。
  - 产出物 — `source_audit.json`，三集合覆盖账与源 SHA

- [ ] **1.2 冻结路线和备选产物资格**
  - 涉及文件 — 设计 §1、`config/data/splits.yaml`、`pes2ts_data/splits/policy.py`、`pes2ts_data/truth_bridge.py`
  - 验证命令或判据 — 方案 1 登记 `eg11` 与 `new_qc_calls=0`。方案 2 先验证可用存量，需新 QC 时把固定评测帧、X0、预算及用途送授权，获批后经 ACP。dev 访问单独登记。仅训练及两评测集合均有可验 B/Q、有共同覆盖时登记 `egbq13`。
  - 产出物 — `runplan.json`、评测帧清单与授权引用（方案 2）

- [ ] **1.3 实现按帧连接与派生字段**
  - 涉及文件 — 拟新增 `pes2ts_data/readers/xtb_features.py`、`tests/data/test_xtb_features.py`，现有 `pes2ts_data/readers/idx_v2.py`
  - 验证命令或判据 — `python -m pytest -q tests/data/test_xtb_features.py`。核对同键、原子序、每方向 X0、单位和 `F=-g*51.4221`。构造一次字段与 mask，失败状态保留原因。
  - 产出物 — `coverage.parquet`、派生数组、失败与覆盖分桶

- [ ] **1.4 冻结 CRG 配对表及规范化**
  - 涉及文件 — `pes2ts_data/readers/xtb_features.py`、`/pes2ts_datastore/03_feature_cache/<build_id>/`
  - 验证命令或判据 — 以 seed 17/29/43 冻结 inner-train/inner-val，按设计 §3 在各 seed 的训练有效值等权拟合。抽查未归一化、归一化与 read-only memmap consistency。按轨核对覆盖漏斗、排序样本与类别。
  - 产出物 — `feature_manifest.json`、`normalization_<seed>.json`、`.npy`、带 SHA 的配对名单

**Stop-and-Check Gate 1** · 先通过单位、配对、X0、防泄漏和可用分母断言。`confirm` 请求在读盘前拦截。方案 2 的额外资产仍缺时可继续共享的 E/F 开发，冻结评价和 B/Q 矩阵保持待放行。

## Milestone 2 · 接口扩展与 M00/P00 复现

- [ ] **2.1 归档源与离线输入合同登记**
  - 涉及文件 — `frozen/v4-v54-history`，`docs/contracts/PES2TS_MoveProcessContract_v1.md`、设计 §2/§4
  - 验证命令或判据 — `git rev-parse frozen/v4-v54-history` 对齐历史基点，定位三 seed A0 和 M1/P3 checkpoint、历史内层样本表及指标。QC sidecar 的许可、字段和用途登记到版本化离线合同后再启用。
  - 产出物 — `baseline_asset_manifest.json`、离线合同引用

- [ ] **2.2 接通图批、缓存和双轨前向**
  - 涉及文件 — 拟新增 `pes2ts_v5/models/dual_decoder/`、`pes2ts_v5/data/{dual_decoder_batches,curve_strata,decoder_cache}.py`，现有 `pes2ts_v5/data/resolve.py`、`pes2ts_v5/models/registry.py`
  - 验证命令或判据 — 用冻结版本的 `CoarseEncoder`、`LatentBridge`、M1/P3、分层采样和缓存身份。检查各输入宽度、轨间隔离、旋转/平移、零掩码、strict 迁移与 hit/miss。
  - 产出物 — 图批、模型与缓存测试记录、`context_parity.json`

- [ ] **2.3 接到单一训练与评测入口**
  - 涉及文件 — `pes2ts_v5/runner.py`、`pes2ts_v5/configs/schema.py`、`pes2ts_v5/training/trainer.py`，拟新增 `pes2ts_v5/{losses,evaluation}/dual_decoder.py`
  - 验证命令或判据 — `python -m pytest -q tests/v5/test_dual_decoder_qc.py`。`python -m pes2ts_v5.runner smoke --config <m00-or-p00.yaml>` 两轨各跑一遍，并回归 `config/experiments/smoke.yaml`。检查实际训练 loss、100/500 cadence、重启续训与原 sequence 路径。
  - 产出物 — 两轨 smoke 摘要、采样链、checkpoint 重启对账

- [ ] **2.4 历史纯几何 parity，再生成容量匹配基线配置**
  - 涉及文件 — `config/experiments/dual_decoder_qc*.yaml`、历史资产 manifest、冻结评测实现
  - 验证命令或判据 — 先以历史样本口径用 `python -m pes2ts_v5.runner eval --run-dir <m00-or-p00-parity-run-dir>` 重算历史 checkpoint。按设计 §6 核对五键输出、指标、纯几何训练 trace 和 seed；再为 matched cohort 写 `qc_groups: []` 配置。
  - 产出物 — `baseline_parity.json`、M00/P00 配置与同容量证明

- [ ] **2.5 运行活跃门禁**
  - 涉及文件 — `infra/governance/{arch_guard,docs_consistency,check_docs_links,render_gv_map}.py`、`tests/{kernel,data,v5}`
  - 验证命令或判据 — `python infra/governance/arch_guard.py --json`、`python infra/governance/docs_consistency.py --strict`、`python infra/governance/check_docs_links.py`、`python infra/governance/render_gv_map.py --check`、`python -m pytest -q tests/kernel tests/data tests/v5`。
  - 产出物 — 门禁日志与源码 revision

**Stop-and-Check Gate 2** · M00 与 P00 均通过 V5.4.3 同口径复现前，禁止启动 M01–M06、P01–P03 或 P01–P05。历史 checkpoint、数据视图或参考指标缺失即停，不能用 A0 的零残差检查替代 M1/P3 冠军复现。

## Milestone 3 · Screening 消融

- [ ] **3.1 冻结矩阵与 25% runplan**
  - 涉及文件 — 设计 §5，`config/experiments/dual_decoder_qc*.yaml`、`runplan.json`
  - 验证命令或判据 — 按 `matrix_id` 对齐组列。`eg11` 为 M00–M06、P00–P03，`egbq13` 为 M00–M06、P00–P05。seed 17、9,575 scheduled updates、8×4 分层、同轨相同样本/顺序/容量。冻结 Fold/normalizer/checkpoint 和标签 hash。
  - 产出物 — 已解析的 YAML、矩阵与用量 SHA

- [ ] **3.2 跑匹配基线与所有 screening 配置**
  - 涉及文件 — `pes2ts_v5.runner`、对应 YAML、`outputs/v5/runs/<run>/`
  - 验证命令或判据 — `python -m pes2ts_v5.runner train --config <run.yaml> --out-dir <run-dir>`。仅用该 seed 的 inner-val，全部配置与匹配基线成对。验证日志包含 scheduled 与实际更新数、无监督 skip、覆盖、失败/删失与成本。
  - 产出物 — 每 run `summary.json`、checkpoint、训练/评价账本

- [ ] **3.3 出筛选结论并冻结 finalists**
  - 涉及文件 — `pes2ts_v5/evaluation/dual_decoder.py`、设计 §5
  - 验证命令或判据 — 同 seed 点估计过主门和 guard。每轨基线加最多三份非空组合，记录保留、剪枝、仍待配对或删失及理由。方案 2 的 dev、family 此时不读取评测数据。
  - 产出物 — `ablation_summary.parquet` 的 screening 记录、`finalist_plan.json`

**Stop-and-Check Gate 3** · Screening 汇总、样本 SHA、已运行主对照与 finalist 名单齐全前，禁止启动全预算 3-seed。未通过的轨道记 `no_qc_gain`，可结束该轨的候选训练。

## Milestone 4 · Finalist 3-seed 与 family_holdout 冻结

- [ ] **4.1 跑三 seed 全预算**
  - 涉及文件 — `finalist_plan.json`、对应 YAML、`outputs/v5/runs/<run>/`
  - 验证命令或判据 — 每轨入围项与 M00/P00 重启独立训练，seed 17/29/43，38,300 scheduled updates。`python -m pes2ts_v5.runner train --config <run.yaml> --out-dir <run-dir>`。确认 seed 内配对、校准阈值和 10,000 次配对 bootstrap。
  - 产出物 — 完整三 seed 指标、成本、配对 CI 与入围判定

- [ ] **4.2 冻结评测输入**
  - 涉及文件 — `finalist_plan.json`、`evaluation_plan.json`、两份冻结名单、配对帧与授权账本
  - 验证命令或判据 — 方案 1 标 `not_evaluable_no_qc`，直接进入 4.4。方案 2 核对独立访问许可、family 无族泄漏、相同覆盖位置、阈值、候选与 checkpoint SHA；候选与验收规则先签固定。
  - 产出物 — 一次性评测 plan 或空覆盖状态记录

- [ ] **4.3 统一冻结评价（仅方案 2）**
  - 涉及文件 — `pes2ts_v5/runner.py`、`pes2ts_v5/evaluation/dual_decoder.py`、`evaluation_plan.json`
  - 验证命令或判据 — `python -m pes2ts_v5.runner eval --evaluation-plan <evaluation_plan.json>`。同一任务评价锁定的两集合与候选，核对 CRG-macro、family-macro、配对 CI、回退和覆盖分母。若非劣门失败，记阻断并封存本次结果。
  - 产出物 — `external_eval.json`、一次性访问账本、配对汇总

- [ ] **4.4 冻结交付**
  - 涉及文件 — `ablation_summary.parquet`、`selected_features.json`、所有 run/eval 摘要
  - 验证命令或判据 — 审核结果均可追溯至已跑的组合和真实预算。方案 1 最高 `pool_supported`，方案 2 过双评测门可记 `external_validated`，缺评测或有效负结果用设计 §5 状态。`confirm_read=false`。
  - 产出物 — 两轨特征选择结果与证据 SHA、覆盖和删失台账

**Stop-and-Check Gate 4** · 外部 QC 资产、配对样本或独立访问授权未齐，禁止执行 4.3。三 seed 内层门及方案 2 的冻结评测门均过，才登记跨家族验证完成。冻结评测结束后锁定结果。
