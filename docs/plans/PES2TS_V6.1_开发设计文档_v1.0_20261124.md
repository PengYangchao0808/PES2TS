# PES2TS V6.1 开发设计文档

> **状态**：Active-Proposed，供 DSH 实现与预注册。两条执行路线均已成文，实验放行见 §6。  
> **层级**：L2 执行层 / V6.1 离线数据与固定架构消融。  
> **取代关系**：落实《PES2TS V6.1 极简开发执行方案》，作废其 §2.10 独立训练器、采样器及 LMDB 目录方案。  
> **上游依赖**：[开发宪法](../PES2TS_开发宪法_v1.md)、[ADR-0036](../design/decisions/ADR-0036-功能分区与单一训练引擎.md)、[ADR-0034](../design/decisions/ADR-0034-V5.4.3-双Decoder与DecoderContextV1.md)、[MoveProcessContract v1](../contracts/PES2TS_MoveProcessContract_v1.md)、[数据工程方案 v1.1](PES2TS_本地数据资产整合与数据工程方案_v1_20261123.md)、[划分标准 v1](PES2TS_训练测试集划分标准_v1_20261120.md)。  
> **下游消费者**：DSH、[开发与训练执行清单](PES2TS_V6.1_开发与训练执行清单_v1.0_20261124.md)。  
> **当前版本**：v1.0 @ 2026-11-24，核查基点 `7f62bd48`，历史实现基点 `frozen/v4-v54-history` @ `8e956463`。

## 1. 版本目标与仓库实情对齐表

V6.1 交付 xTB 规范化特征库和固定 A0 EGNN、M1、P3 的特征消融。MOVE 和 PROCESS 分轨训练，沿用冻结标签、拓扑、教师尺度与损失。QC 输入只修正两轨的决策残差。

| 草案条目 | 仓库实情及本版裁决 |
|---|---|
| xTB 有 E/g/WBO/部分电荷 | WSL 实读 `/pes2ts_datastore/02_core_tensors/xtb_channel/xtb_points.parquet`，2,877,830 行 × 19 列，成功 2,877,433，失败 397。**[数据缺口] WBO 和部分电荷均未保存。** `charge` 在源登记中指总电荷。解压包的成功 JSONL 和逐帧日志已迁移或清理。 |
| 288 万帧覆盖三个集合 | 50k 池有 1,197,549 条源行、1,197,382 条成功源行，经 crosswalk 成功匹配 1,147,384 / 5,714,690 个 canonical 帧（20.08%），覆盖 50,000 / 50,000 条曲线。冻结 dev 0 / 589 条、0 / 67,963 canonical 帧（双向 135,926 positions）。`family_holdout` 0 / 9,573 条，现有 crosswalk 无该集合 canonical 帧分母。1,459,665 是完整 idx_v2 成功匹配总量，含训练池外曲线。 |
| 另建 raw 库和潜表征导出 | 原始通道沿用现有 Parquet，QC 热侧车沿用 `.npy` memmap 模式。旧 `PacketCache` 是有界内存 LRU，缓存 `FrameRecord`，持久化 QC 侧车与 latent cache 分开标识。 |
| 草案单位与径向压缩 | 源 `energy_hartree` 为 Ha，`gradient_hartree_per_bohr` 为 Ha/Bohr，独立 DFT 通道为 eV、eV/Å。统一在派生层转换一次。径向压缩为 `(force / np.maximum(norm, eps)) * np.arcsinh(norm / scale)`。 |
| 独立 Run 脚本、CRG 每批 32×4 | 活跃入口是 `pes2ts_v5.runner` 与 `V5Trainer`。V5.4.3 使用 `v541_curve_stratified_v1`，每批 8 曲线 × 4 帧、每曲线双向 2+2。按 §2 移植并保留历史复现口径，训练分组按 §5 执行。 |
| M1/P3 接口 | 历史 M1 `m1_features` 为 128 维不变量，读 `key_v[K,8,3]`，以八个系数合成 `δu`。历史 P3 输出 `delta_q_raw` 和 `delta_e` 两列，装配后 `order_score is q`。旧 decoder、采样、缓存及 bootstrap 均在冻结分支。 |
| QC 输入边界与 dev 用途 | `MoveProcessContract v1` §3.1 禁止能量/梯度进入旧 forward，现有 QC 资产登记为离线用途。新增离线 QC sidecar 按版本登记后方可接入。历史 dev 一次性访问已用，新的冻结评价须有本战役的独立访问登记。 |

| 路线 | 开发输入与冻结验收 |
|---|---|
| **方案 1 · 零重算** | P0 仅 `E/Fp/Fk/Fe`。11 组在 50k 池的锁定 inner-val 上筛选与复核。输出库内候选及剪枝结论，dev 和 family 的 QC 效果记 `not_evaluable_no_qc`，跨家族晋级保持待验证。 |
| **方案 2 · 补齐评测资产** | 优先接收已存在、逐帧可验证的 QC 产物。需要计算时先登记固定帧清单、合法 `X0`、预算与用途，经单独授权后走 ACP。训练/评测两侧若均能提供完整可用的 B/Q，则预注册 13 组。否则保留 11 组，按 E/F 资产的配对覆盖做冻结 dev 和族外评价。 |

本版覆盖来自实际 `xtb_points.parquet`、`01_master_index/frame_crosswalk.parquet` 与冻结名单复算。单位和迁移证据见[数据工程方案 §2.3、§11](PES2TS_本地数据资产整合与数据工程方案_v1_20261123.md#11-执行记录2026-11-23-落地)。模型和原跑量见 [V5.4.3 执行报告](../reports/PES2TS_V543_双Decoder_50K_实施与训练报告_20261106.md)。

## 2. 代码复用与增量改动映射表

历史源用 `git show 8e956463:<路径>` 只读核对。表内“新增”为 DSH 的拟实现路径。历史实现可移植纯函数和模型数学，活跃代码不 import 冻结树，也不移植历史训练循环或 CLI。

| 方式 | 路径与符号 | 变更及兼容要求 |
|---|---|---|
| 完全复用 | `pes2ts_data/registry.py::load_registry`、`pes2ts_data/readers/idx_v2.py::IdxV2Reader`、`pes2ts_data/splits/policy.py::{assert_sealed,assert_no_family_leak}`、`pes2ts_data/truth_bridge.py::load_irc_frames` | 读取数据仓身份、memmap、划分门禁和经批准的真值读取。已有 idx_v2 和 QC crosswalk 供普通池内构建使用。 |
| 完全复用 | `pes2ts_v5/training/trainer.py::{_optimizer_for,V5Trainer._backward,V5Trainer._optimizer_step}`、`pes2ts_v5/training/callbacks.py::{build_callbacks,CheckpointBest,CostLedger,ProvenanceLedger}` | 保留 AdamW、反向和 optimizer step 的唯一落点，沿用 checkpoint 与台账设施。 |
| 完全复用 | `pes2ts_v5/losses/registry.py::{register_loss,build_components}`、`pes2ts_v5/losses/components.py::{WeightedSumLoss,build_weighted_loss_from_config}` | 接入按轨注册的历史损失函数。现有 descriptor/sequence loss 保持原装配。 |
| 最小扩展 | `pes2ts_v5/configs/schema.py::{ExperimentConfig,DataConfig,TrainingConfig}`、`pes2ts_v5/data/resolve.py::resolve_dataset`、`pes2ts_v5/models/registry.py::{assert_model_config_runnable,build_model_from_config}` | 增加显式 `model.kind=dual_decoder`、图批 provider、更新步配置和严格校验。已有 YAML 缺省走原 sequence 路径。`idx_v2` 现有曲线哈希 smoke split 继续仅用于原实验，V6.1 用冻结名单。 |
| 最小扩展 | `pes2ts_v5/runner.py::{run_train,run_eval,run_smoke,build_parser}`、`pes2ts_v5/training/trainer.py::{V5Trainer.train,V5Trainer.evaluate,V5Trainer._check_contract,V5Trainer.save_checkpoint,V5Trainer.load_checkpoint}` | 通用入口按合同分发图批；在同一训练循环提供可选的逐 update 调度、绝对更新计数、无监督 skip、100/500 cadence 与重启恢复。缺省 epoch/sequence 行为保持兼容。QC 关闭时支持历史 M1/P3 复现。 |
| 最小扩展 | `pes2ts_v5/evaluation/single_step.py::{evaluate_model_batches,evaluate_single_step}`、`pes2ts_v5/evaluation/ood.py::evaluate_ood` | 用显式 profile 分发双轨指标；冻结评测需要独立授权，未知或不可用 split 列出 typed 状态。不得把 `evaluate_ood` 的默认 ID/valid fallback 当族外结果。 |
| 确需新增 | `pes2ts_data/readers/xtb_features.py` | 读取 Parquet、连接 crosswalk、定义 QC 数组、拟合与应用确定性规范化并写 memmap；离线构建以该模块为唯一入口。 |
| 确需新增 | `pes2ts_v5/data/dual_decoder_batches.py`、`pes2ts_v5/data/curve_strata.py` | 前者对接 `GraphBatch` 和标签旁路、整合侧车，后者移植 `v541_strata.py::{StrataIndex,batch_rng_v541,curve_batch_positions_v541}` 及 `key_atom_v53mp_train_v3.py::v53mp_pool_split` 依赖的冻结规则。采样算法仅在这一处实现。 |
| 确需新增 | `pes2ts_v5/models/dual_decoder/{coarse_encoder,latent_bridge,contracts,model,residual_mlp,graph_gnn,tokens}.py`、`pes2ts_v5/data/decoder_cache.py` | 移植 `models/v543/` 的 `CoarseEncoder`、`LatentBridge`、三个 V1 contexts、`V543Model.forward_context`、M1/P3 及其实际最小依赖。缺失的 A0 几何编码依赖随 `coarse_encoder` 接缝放入同一模型包，独立核对 checkpoint 严格加载。cache 文件移植 `offline/data/v543_feature_cache.py::{CacheIdentity,FrameRecord,PacketCache,split_context_by_graph,concat_contexts}` 语义。每个活跃文件遵守仓库行数门槛。 |
| 确需新增 | `pes2ts_v5/losses/dual_decoder.py`、`pes2ts_v5/evaluation/dual_decoder.py` | 按 `offline/training/v543_train.py::{move_track_loss,process_track_loss}` 移植无优化器的损失，按 `offline/evaluation/v543_eval.py::{frame_terms,evaluate_v543,paired_curve_bootstrap,paired_curve_bootstrap_multiseed}` 移植评价和配对重采样。后者复用历史统计内核，增加 §5 聚合与汇总。 |
| 确需新增 | `config/experiments/dual_decoder_qc*.yaml`、`tests/data/test_xtb_features.py`、`tests/v5/test_dual_decoder_qc.py` | 每次 run 一份完整 YAML。两处测试分别验数据与引擎。模板和数据集动态产物只在各自负责的位置落地。 |

损失沿用 `L_M=L_atom+0.5 L_pair+0.02 L_cos` 和 `L_P=0.5 L_rank+0.5 L_q+0.012385049119773344 L_endpoint`。PROCESS 保留独立的 progress、ordering 和 endpoint 掩码，有效 terminal 仍参与。端点正例权重按冻结估计器从同 seed 的 inner-train 拟合一次，所有同轨配置共用。历史 evaluator 中的 pair dead 与 §5 的原子 DZR 分开出值。旧 `CoarseEncoder` hook、strict A0 权重映射、`pair_edit/3.0` 源转换与五键输出均做 parity。

## 3. 冻结数据 Schema 与规范化规格

### 3.1 原始层与连接键

| 现有字段 | Shape / dtype | 单位与对称性 | 读取规则 |
|---|---|---|---|
| `xtb_frame_key`, `reaction_id`, `direction`, `coords_sha256` | scalar / string | 标识，旋转不入模型 | `direction=A/B` 是源分支。任务 fwd/rev 由有向 intent 决定。 |
| `frame_index`, `n_atoms` | scalar / int32、int16 | 索引与计数 | 源索引经 crosswalk 对齐，禁止直接当 `idx_v2_node_index`。 |
| `energy_hartree` | scalar / nullable float64 | Ha，SO(3) 不变 | 仅 `status=success`、`scf_converged=true` 且有限时有效。 |
| `gradient_hartree_per_bohr` | `[3N]` / nullable list<float32> | Ha/Bohr，SO(3) 等变 | 成功态、元素顺序已验、长度等于 `3N` 且全有限才可转为 `[N,3]`。 |
| `gradient_norm` | scalar / nullable float64 | Ha/Bohr，不变 | 全梯度诊断量，禁止作为独立组。 |
| `dft_energy_ev`, `dft_force_ev_per_angstrom` | scalar float64、`[3N]` list<float32>，可空 | eV、eV/Å | 配对源审计字段，不进入 QC sidecar。 |
| `status`, `scf_converged`, `failure_reason`, `result_sha256` | scalar / string、bool、nullable string、nullable string | 质量与归档 | 失败值在源保持 null。侧车只输出无效零与 mask。 |
| `scf_iterations`, `scf_log_sha256`, `has_dft_pair`, `shard` | scalar / nullable int16、nullable string、bool、int16 | 诊断与溯源 | 只作账本核对。日志 SHA 不能用来恢复电荷或 WBO。 |

在已有 crosswalk 上用 `global_frame_id:int64` 关联 canonical 帧，用 `xtb_frame_key` 连成功源行，交叉核对 `reaction_id`、`curve_id`、`idx_v2_node_index`、`coords_sha256`、原子序。以冻结 idx_v2 position 为训练行主键，绑定同曲线的 intent 与当前、起点节点。每个 position 仅一条；同物理帧可被两个合法 intent 引用。输出 `coverage.parquet`，逐 position 登记 `position/global_frame_id/x0_global_frame_id:int64`、`curve_id/crg_id/family_id/split/intent_direction:string`、各组可用布尔值与 `missing_reason:string`。未解析 x0 用 `-1` 并单列原因。归属字段只用于采样、汇总和匹配。

`X0` 从该有向任务已知的起点绑定，反向取反向任务自己的合法起点。逐方向核对 `curve_id`、intent provenance、方法签名（引擎版本/二进制/选项、总电荷、多重度、溶剂）与 `map_current_to_x0:int32[N]`。映射必须是全双射并通过元素、身份和键编辑端点断言。任一校验失败则相关差分掩码为 false，记录原因。几何输入保留当前构型；X0 只在侧车构建时用于已批准的同方法差分，禁止从未来帧、参考目标构型或轨迹极值凑基准。

### 3.2 派生层与热侧车

计算时将 `F=-51.4221*gradient` 转为 eV/Å。E 先以 float64 做 `27.211386*(E_t-E_0)`，再写 float32 eV。源单位和转换版本进 manifest，读取派生数组直接消费。成/断键事件 `(i,j,s)` 从 `LatentBridge.reconstruct_changed_pairs` 的合法有向拓扑取 canonical key-slot 顺序，`s=sign(ΔB_intent)`。不读取监督 `pair_edit` 或 `pair_index` 生成输入。

| 字段 / 组 | 每行 shape | 派生值单位、dtype / SO(3) | 定义与有效条件 |
|---|---|---|---|
| `delta_energy` / E | `[1]` | eV，f32 / S | 同方法当前减有向 X0，两帧成功且绑定合法。 |
| `force_event_signed` / Fp | `[M,1]` | eV/Å，f32 / S | `s*((F_i-F_j)·unit(r_j-r_i))/2`。两端力有效且键向量范数 > `1e-12 Å`。交换 i/j 后数值一致。 |
| `force_key`、`force_key_norm` / Fk | `[K,3]`、`[K,1]` | eV/Å，f32 / V、S | 按 `key_index` 取物理力与范数。热张量为径向压缩范数和八个单位基向量投影 `[K,9]`，基范数 ≤ `1e-12` 的投影掩码无效。 |
| `force_env_rms` / Fe | `[1]` | eV/Å，f32 / S | `sqrt(mean(dot(F_j,F_j)))`，`j ∉ K`。环境非空且全体环境原子力有效，否则 mask=false。 |
| `wbo_current`、`wbo_delta_signed` / B | `[M,1]` 各 | 无量纲，f32 / S | 仅 13 组版启用。当前 WBO 与 `s*(WBO_t-WBO_0)`。精确值状态 1。证实输出完整且已知打印阈值的未打印对状态 2，取阈值一半。未知状态 0，mask=false。若只有一端有效，当前与差分分别判定。保留 `wbo_status:uint8[M,2]`（当前、X0）。 |
| `charge_current`、`charge_delta` / Q | `[K,1]` 各 | e，f32 / S | 仅 13 组版启用。固定同一种部分电荷，取当前与相对 X0 差。每原子、每列独立校验。PROCESS 对两端产生均值与绝对差，分别用于当前和差分，两端均有效才输出。 |

P0 是所选矩阵的零重算可读字段。P1 留存横向力、局部邻域力及已存在的 FMO 元数据，首轮不读。排除追加 Fukui、IP/EA、Hessian、轨道重算及跨帧有限差分。

`/pes2ts_datastore/03_feature_cache/<build_id>/` 为拟新增的版本目录。每份 store 有 `feature_manifest.json`、`coverage.parquet`、`normalization_<seed>.json` 和 `.npy` 数组。用严格升序 `positions:int64[S]` 查行；`key_offsets,event_offsets:int64[S+1]` 分别界定变长块。原始/派生数组首维为 `S`、`ΣK` 或 `ΣM`，其余维见表，逐通道存同 shape `bool` mask。候选输入从热数组按 position gather，读取模式 `np.load(..., mmap_mode="r")`。不存在或停用组先掩码，再置精确零；真实物理零保持 mask=true。禁止 NaN 进模型、禁止把 mask 或 split 原样拼进 MLP。先写临时版本目录，校验结束后用完整 manifest 发布。manifest 记录源、crosswalk、split、CRG、合法 X0 绑定、转换、各分片内容、代码与 schema digest。

### 3.3 CRG 等权、训练掩码与变换

按 seed 和冻结 train/val 分派先切 CRG，再拟合。对每个尺度通道，用有效训练标量的绝对值，或 Fk 的 `||F||`，分配权重 `1/(G_valid*n_g)`，`n_g` 为该 CRG 的有效实体数，`G_valid` 为该通道有值的 CRG 数。以累计权重首次达到 0.5 的值取加权中位数；若为 0，在非零值上重新等权。尺度下限为 `1e-12`（相应物理单位）。全为有效零则记录 `degenerate_scale`，尺度用 1 个原单位、该通道保持零，候选须报告无信号。无有效值则拒绝该组入矩阵。排序、聚合和尺度计算用 float64，输出无量纲 f32。Screening 与同 seed 的 Finalist 用相同 inner-train 列表和统计，评测只读取已冻结的统计。

E、Fp、Fe 和 B/Q 各标量通道使用 `asinh(v/s)`，零保持零，无中心化。Fk 用 `norm=np.linalg.norm(force, axis=-1, keepdims=True)`，`F_tilde=(force/np.maximum(norm,eps))*np.arcsinh(norm/s_F)`，`eps=1e-12 eV/Å`，然后使用 `||F_tilde||` 和 `F_tilde·unit(key_v[:,k])`。Fp 先投影原始物理力，再压缩。Fe 先取原始范数 RMS，再压缩。事件到 MOVE 聚合取有效事件的逐通道均值，空集 mask=false。首轮关闭 dropout 和额外增强。

每轨建立固定配对样本表。要求当前单点成功、E 有效且至少一个 Fp 事件有效，MOVE 另要求全部关键原子的力可用。结构性无环境原子、零方向基及其余个别事件缺失留行并置零。按各轨原标签语义筛 eligibility。13 组版再要求至少一个 B 事件和一个 Q 关键原子的当前与差分通道均有效，PROCESS 要求至少一个事件两端的 Q 当前与差分均有效。逐层记录前后帧、曲线和 CRG 数、掩码覆盖与原因。历史 parity 用历史样本表，消融基线与候选用相同配对表。冻结评测对全帧表另报零回退结果及其覆盖，QC 增益按共同覆盖分母计算。

## 4. M1 / P3 最小接口扩展规格

- `CoarseEncoder.forward(forward_view) -> CoarsePacket`、`LatentBridge.build_context(packet, forward_view) -> DecoderContextV1` 保持历史语义。只读几何视图由 allowlist 构造，校验 `GraphBatch` 及 provenance。监督、索引元数据和 QC 都经独立旁路。encoder `.eval()` 且冻结，miss 构建一次、hit 跳过。已有几何缓存身份由有向帧、encoder、bridge、输入摘要、精度、代码绑定。QC 侧车缓存另绑 schema、source/crosswalk、X0、样本表、normalizer 和所选矩阵的 SHA。
- 新增版本化包装 `forward_context(ctx: DecoderContextV1, *, qc: DecoderQCInputsV1 | None = None)`。`DecoderQCInputsV1` 含彼此隔离的 move/process 视图。`qc=None` 走原前向。`key_v[K,8,3]` 与 key/pair token 行序沿用 V1；FK 可在取到 `key_v` 后计算，热缓存只可复用具同 frame/basis digest 的投影。原合同与原权重加载入口保留。
- M1 固定 `move_qc[K,12]` 及同 shape mask，列序 `E, Fp, Fk[9], Fe`。13 组矩阵改用 `[K,16]`，列序 `E,B[2],Q[2],Fp,Fk[9],Fe`。E/Fe 按 `key_graph` 广播，B/Fp 聚合到 incident key，Q 直接对齐。接入 `fc1`，几何宽度 128 与 `136→136→8` 保持。输出仍是八系数与 `key_v` 的张量收缩。参数数为 38,904（12 列）或 39,448（16 列）。
- P3 固定 `process_graph_qc[G,1]` 的 E 与 `process_pair_qc[M,1]` 的 Fp，各自同 shape mask。13 组版 pair 槽改为 `[M,7]`，顺序 `B[2],Q[4],Fp`。分别扩 `graph_proj` 与 `pair_proj` 输入，`key_proj`、56 维 hidden、两层消息、token 图、边特征和读出不变。参数数为 36,322 或 36,658。输出 `q=tanh(q0_raw+delta_q_raw)`、`endpoint_logit=endpoint0_logit+delta_e`、`order_score is q`。
- 按 `qc_groups` 从配置确定槽位，布尔 mask 与组开关取交集后 `where` 置零。每个矩阵内全 run 参数数相等。严格加载历史 checkpoint 时先逐键核对旧形状和 SHA，再显式给扩宽输入层补零列；禁止 `strict=False`。新训练从历史 seed 的相同初始化规则开始，几何列和原层初始值一致，新增列初始化为零，末层沿用历史零残差初始化。轨间与 encoder 梯度隔离。历史复现时使用原位移读出口径，cap 命中单独报；最终动作 cap 语义引用 MoveProcessContract 和既有合法动作层。

## 5. 消融实验配置与执行协议

| Run | 11 组矩阵（方案 1，或方案 2 仅 E/F）与唯一主对照 | 13 组矩阵（方案 2，B/Q 已放行）与唯一主对照 |
|---|---|---|
| M00 | `[]`，MOVE 容量匹配基线 | 同左 |
| M01 | `Fp` vs M00，独立事件力 | 同左 |
| M02 | `Fp+Fk` vs M01，加入关键原子力 | 同左 |
| M03 | `Fk` vs M00，独立关键原子力 | `Fp+Fk+B+Q` vs M02，联合电子结构增量 |
| M04 | `Fp+Fk+E` vs M02，条件能量增量 | 同左 |
| M05 | `E` vs M00，独立能量 | `Fp+Fk+B+Q+E` vs M03，电子结构条件下的能量 |
| M06 | `Fp+Fk+E+Fe` vs M04，环境力增量 | `Fp+Fk+B+Q+E+Fe` vs M05，环境力增量 |
| P00 | `[]`，PROCESS 容量匹配基线 | 同左 |
| P01 | `E` vs P00，独立能量 | `B` vs P00，独立连续键级 |
| P02 | `Fp` vs P00，独立事件力 | `B+Q` vs P01，电荷的条件增量 |
| P03 | `E+Fp` vs P02，事件力条件下的能量 | `B+Q+E` vs P02，电子结构条件下的能量 |
| P04 | — | `B+Q+Fp` vs P02，电子结构条件下的事件力 |
| P05 | — | `B+Q+Fp+E` vs P04，事件力与电子结构条件下的能量 |

补充配对可报 M02 vs M03（11 组版）、M05 vs M04 和 P05 vs P03（13 组版）、P03 vs P01（11 组版）。在 runplan 写入 `matrix_id=eg11|egbq13`，以 `(matrix_id, run_id, phase, seed)` 为唯一配置身份，禁止跨矩阵误配同号 run。

**单一引擎配置模板。** 下例为新增字段接线后的完整结构示意，`<...>` 必须替换为冻结产物路径或 SHA。原有 `runner` 子命令复用，尚未落地的字段以表 §2 为实施任务。

```yaml
experiment_id: dual-decoder-qc-eg11-m02-screen-s17
seed: 17
data:
  store_manifest: "idx_v2:/pes2ts_data/v53mp_50k_data/idx_v2"
  split_policy: frozen_crg_50k
  cohort_manifest: "<paired-cohort-manifest>"
  qc_feature_manifest: "<feature-manifest>"
model:
  kind: dual_decoder
  track: move
  decoder: M1
  encoder_checkpoint: "<seed17-frozen-a0>"
  qc_schema: eg11
  qc_groups: [Fp, Fk]
loss:
  components: [{name: dual_decoder_move, weight: 1.0}]
training:
  max_updates: 9575
  warmup_updates: 400
  val_every_updates: 100
  checkpoint_every_updates: 500
  batch_size: 32
  grad_accum: 1
  lr: 0.0003
  weight_decay: 0.0001
  grad_clip: 1.0
  amp: false
  optimizer: {name: adamw}
  callbacks: [checkpoint_best, cost_ledger, provenance_ledger, log]
  device: cpu
evaluation:
  splits: [valid]
  ood: []
  cpu_benchmark: false
```

`valid` 在此 profile 映射到该 seed 的 inner-val。PROCESS 改 `track/decoder/loss/qc_groups`。同预算共享 seed、初值、样本 manifest、排序构对、更新行号和 skip 规则，按 `(seed, update, salt)` 确定性抽样。按原 8×4、2+2 分层算法抽样。每 CRG 一曲线时直接抽曲线。同组有多曲线时先均匀抽 CRG，再在组内选一条可用曲线，保留分层和同向 fallback。历史复现保持逐曲线抽样。先以 CRG 切 20% inner-val，按轨冻结最多 8,192 positions 并保留配对排序样本。训练采样候选曲线若缺某方向，在构建配对表时登记排除。训练或评测集合缺方向、该轨必要的监督分母（MOVE 有效行，PROCESS 正负类和排序对）则停止对应步骤。全程记录样本、排序对和真实 optimizer update 数。恢复时核对绝对更新号、采样链、optimizer/checkpoint 身份。

1. **Screening**：seed 17，9,575 次 scheduled updates，400 步线性 warmup，随后恒 LR，按 25% 前缀预算。每 100 更新和末步验证。baseline 必跑。按下表筛各轨最多三份非空组合，优先保留通过初筛的全核心（`eg11` 的 M04/P03、`egbq13` 的 M05/P05）和最简候选，再按主指标改善补选。需验证单组边际时优先保留配对子，含基线每轨最多四组。以同 seed inner-val 最低有效轨道 loss 选 checkpoint，完全相同时取首次。初筛要求点估计满足非劣门且至少一项主指标达实质门槛。失败和预算删失原样入账。
2. **Finalist**：入围项含基线均从头训练，seed 17/29/43，38,300 次 scheduled updates（400 warmup + 37,900 flat），不按早停改变预算。按各 seed 内同帧、同样本权重配对。主指标改善要求三 seed 平均达到下表实质门、至少两 seed 达同一门、配对 95% CI 下界 > 0。所有 guard 的逐 seed 点估计在容差内。未入围的组不生成三 seed 证据。
3. **冻结评价**：方案 1 报 inner-val 库内结果与两套外部集合的空覆盖状态。方案 2 在候选、权重、checkpoint、阈值、样本清单和验收规则 SHA 锁定后，以同一任务批量计算 dev 与 family。拟扩展 `python -m pes2ts_v5.runner eval --evaluation-plan <evaluation_plan.json>`，与原 `--run-dir` 互斥，执行前校验授权并写入一次性访问账本。统一报 CRG-macro 及 family-macro。候选在两个冻结集合的主指标与 guard 须通过同一非劣容差，family 主指标的配对 CI 下界也须在非劣容差内，使用 family-macro 检查主要指标。内层选择结果先封存，外部评测仅验收或阻断该结论。`confirm` 始终封存。

| 轨道 | 主指标及实质改善 | 非劣容差及辅助指标 |
|---|---|---|
| MOVE | 原子位移 CRG-macro RMSE 相对减 ≥3%，或 `direction@3`、事件符号准确率升 ≥2 pp，或原子 DZR 减 ≥2 pp。 | RMSE 与 RMSE/Zero 相对增 ≤1%，`direction@3`、事件符号准确率各降 ≤1 pp，DZR 与 cap 命中率各增 ≤1 pp，平均 cosine 降 ≤0.01。 |
| PROCESS | `q` MAE 相对减 ≥3%，或同曲线同 intent ordering accuracy 升 ≥1 pp，或 false completion 减 ≥1 pp（存在冻结阈值时）。 | `q` MAE/RMSE 与 Brier 相对增 ≤1%，ordering 与 AUPRC 各降 ≤0.5 pp，Spearman 降 ≤0.005，false completion 增 ≤0.5 pp（存在冻结阈值时）。另报 AUROC、prevalence 及可评 CRG 计数。 |

沿用历史事件 `exact_delta_d` 与教师 top-3 指标，预测近零或平手计方向失败。原子 DZR 定义为 `P(||u_pred||<0.02 Å | ||u_teacher||>=0.04 Å)`，cap 命中计 `||u_pred||>=0.20 Å`。AUPRC 只在具备两类的组计算 macro，另报历史 pooled 口径。`false_completion` 是有效负例中 `sigmoid(logit)>=tau_end` 的比例。优先复用有凭据的冻结校准阈值。若历史阈值缺失，沿用 inner-val 校准规则，在基线的独立训练池内校准子表上达到 precision ≥0.9 后冻结，所有候选、dev、family 共用；无可行阈值就标 `unavailable`，该项退出晋级证据。

每项先在 CRG 内聚合有效分子/分母或历史指标，再等权平均 CRG；family-macro 在每家族先等权聚合其 CRG，再等权聚合家族。配对 bootstrap 固定 10,000 draws、seed root `20261102` 和同 CRG/成员/样本口径。内层按各 seed 自己的 CRG 重采样后按 draw 跨 seed 平均，禁止取三 seed 交集替代。外部同一帧表使用相同 cluster draws 跨 seed 配对，family 的 draw 在族内重采样 CRG。CI 报百分点或相对变化，数学分母为零时按绝对统计报告、相对门记不可判定。候选通过绝对基线门后，再用实际训练、配对评价过的主对照判断组边际。候选都通过时，方案 2 以族外主指标非劣且最少组优先，方案 1 按库内主指标非劣且最少组优先；同组数按列宽、运行 ID 顺序打破平局。Fe 只有通过对应增量对照才保留。未配对验证的边际标 `unverified`，禁止拼组上报。

每个 run 沿用 `summary.json` 与配置/成本账本。整轮产出 `ablation_summary.parquet`（矩阵、run、轨、阶段、seed、split、cohort SHA、覆盖、指标值、配对基线、delta、CI、判定、成本、checkpoint SHA），以及 `selected_features.json`（路线、矩阵、两轨最终已测 run/组、验证范围、证据/锁定摘要、晋级状态）。方案 1 晋级状态最高 `pool_supported`，方案 2 过全门才记 `external_validated`。有效负结果记 `no_qc_gain`，协议违规与运行失败单列。

## 6. 最小必跑单元测试与验收门禁

| # | 可自动化断言 | 放行证据 |
|---|---|---|
| 1 | 抽查实际 Parquet schema 与单位，失败行不可出有效特征。用手算梯度和合成键检验 `F=-g*51.4221`、E 差分、Fp 正号及 i/j 交换。 | 侧车 manifest 保留单位转换一次的记录，覆盖计数可复算。 |
| 2 | fwd/rev X0 绑定及 atom map 双射、元素、方法与原子身份校验。注入错误节点、目标帧、未来帧/标签及重复帧键均触发拒绝或指定 mask。 | 零未来信息和错误映射测试通过。 |
| 3 | 坐标、力和基同时随机 SO(3) 旋转并平移，M1 输出随旋转、P3 输出不变；测试非零残差、退化基、空环境、零力。fp32 `atol=1e-5, rtol=1e-5`。 | 分量计算、两轨装配均通过。 |
| 4 | 固定两个不同大小 CRG 验等权尺度，确认 dev/family 极值不改变拟合；启停组及 null、零基、空事件有效掩码逐列验证。 | 值和 mask 与手算相同，无 NaN/inf。 |
| 5 | 用历史同 seed 冻结 A0 与 M1/P3 checkpoint、位置、标签和 evaluator 对照。内层同 CPU/fp32 公共输出 `max_abs≤1e-6`，主指标绝对差 ≤`1e-5`，排序别名恒等；纯几何历史训练 trace 核对采样链、关键 cadence 与已保存主指标的绝对差 ≤`1e-4`。 | M00/P00 `baseline_parity.json` 齐全。历史资产缺失、不可定位或超界时停止候选实验。 |
| 6 | 缓存 hit/miss 以及 memmap 重读前向与 loss 一致，错误 SHA 被拒绝；固定 update 重启样本链、skip 与权重一致，encoder/非活跃轨无梯度。 | 重启和分轨 smoke 均过。 |
| 7 | 从 loader、builder、eval 请求 `confirm` 均在读盘前触发 `SEALED_SPLIT_ACCESS`；错分族、重复 position 和越界 QC schema 配置被拒绝。旧 sequence 配置和测试仍绿。 | `confirm_read=false`，防泄漏与向后兼容门通过。 |
| 8 | 在可手算 cohort 验筛选阈值、配对 bootstrap、阈值缺失、两路线的状态和 11/13 组矩阵唯一性；未授权或空覆盖的外部集合无法生成通过状态。 | `ablation_summary` 与 `selected_features.json` 可从相同输入重建。 |

开始 QC 前向前完成离线接口版本登记。运行顺序以清单为准：数据/接口门 → 历史复现门 → Screening 冻结门 → Finalist → 方案 2 的独立评测门。资料授权、无法配对和基线失败按明确原因停止对应步骤。
