# V7.0 Day-2 Pilot 证据包（2026-12-05 运行，2026-12-08 入库）

> **属性**：Evidence-ReadOnly（只读证据；文件内容逐字节复制自本地运行目录，未做任何编辑）
> **来源运行**：`outputs/v7/day2/`（Git 忽略区；`run_id=day2_warmup`，`code_commit=f283049`，`backend=local_orca_6_1_1`，`workers_W=4`）
> **入库理由**：[`PES2TS_V7.0_Day2_24H_Pilot实证报告_20261205.md`](../../PES2TS_V7.0_Day2_24H_Pilot实证报告_20261205.md) 的每个数字都引用 `outputs/v7/day2/*.json`；大体积轨迹/检查点不入库，故把本目录的十个小文件（合计 121 KB）作为可复核的最小证据集版本化。
> **不在本目录的东西**：ORCA 轨迹、`*.pt` 检查点、`day2_warmup_wsl_store.tar.gz`（56 MB）、`day2_warmup_report.json`（1.3 MB）等仍留在本地 `outputs/`，按 `outputs/README.md` 的存储策略不上传 GitHub。

## 文件清单与出处

| 文件 | 字节 | 原始路径（本地） | 支撑的结论 |
|---|---:|---|---|
| `day2_warmup_gate.json` | 1,343 | `outputs/v7/day2/day2_warmup_gate.json` | Stage A 五道门禁判定：`A1_explained_variance_gt_0.10=false`、`explained_variance_last5=0.000739`、A2–A5 为 true、`actor_frozen=true`、`critic_moved=true`、`GATE_A_PASS=false` |
| `stageA_store_diagnosis.json` | 719 | `outputs/v7/day2/stageA_store_diagnosis.json` | 预热 store 规模与失败分布：200 episode / 6,879 transition / 49,272 次 ORCA 梯度调用；`PHYSICAL_ABORT=98`、`BUDGET_STOP=98`、`EXTERNAL_TRUNCATION=4`；`physics_detail_persisted=0`（即 commit `2449fae` 修复的记录缺陷现场） |
| `stageA_failure_frames.json` | 20,932 | `outputs/v7/day2/replay/stageA_failure_frames.json` | 逐帧失败样本（用于 `GEOMETRY_FAIL=64` 的定位） |
| `converged_drift.json` | 4,591 | `outputs/v7/day2/replay/converged_drift.json` | 收敛步的漂移统计（`MAXITER_SOFT` 软失败语义核查） |
| `maxiter_soft_replay.json` | 37,752 | `outputs/v7/day2/replay/maxiter_soft_replay.json` | `MAXITER_SOFT`（20 次）重放明细，软熔断计数的原始凭证 |
| `day2_warmup_run_manifest.json` | 2,130 | `outputs/v7/day2/manifests/day2_warmup_run_manifest.json` | 运行指纹：`code_commit=f283049`、`teacher_subset_n_reactions=2543`、`workers_W=4`、actor 7,256 / critic 39,259 参数、冻结尺度 `l_max=0.08 / l_ref=0.15354 / d_ref=0.47718 / c_ref=6.0 / physical_abort_penalty=10.0` |
| `baseline_bc_128.json` | 48,958 | `outputs/v7/day2/baseline_bc_128.json` | Stage 0 Frozen-BC 基线在 128 episode 上的评估明细 |
| `host_samples.csv` | 3,343 | `outputs/v7/day2/host_samples.csv` | 宿主资源采样（`host_commit_min_gib=5.358` 熔断判定的原始序列） |
| `reward_calibration_bc320.json` | 2,167 | `outputs/v7/day2/reward_calibration_bc320.json` | Reward v2 在 320 条真实 BC episode（7,526 步）上的标定：`dq_perp` 占奖励绝对值 67%、单步奖励 P50=−0.0904、`term_means.perp=−0.3621` |
| `virtual_trajectories_v2.json` | 1,788 | `outputs/v7/day2/virtual_trajectories_v2.json` | 防投机制六条虚拟轨迹的回报（oracle +5.440 最高、跳步 +0.070、偏离分支 −16.977、路外 −38.198、提前终止 −8.867） |

## SHA-256（`sha256sum -c` 可直接校验）

```text
180a154ba07541483d052c27d15d9e4f46b4a2525433d4bd0ef16b97a8ae7c50  baseline_bc_128.json
b5ac0e7a1155cfe8889abfd2a11a623559d444fca5a912c2e6761bdef8f2ab1c  converged_drift.json
b8ad3baef22b91d7d1c9f8eafcab1c5a52c0782ba83e790c890d2e0badc5c644  day2_warmup_gate.json
0528f5cabf75165709588b136519965d86660636eba882591feaeb418ceaa6f6  day2_warmup_run_manifest.json
8496a12036f148f78a0a2394bc64ba02a6e2254f979f594b9ac54e6020db5300  host_samples.csv
1d321ad02b779761ab4998ba9552318205239919e7c53379a0ef66519e53ee11  maxiter_soft_replay.json
6de0965636fce2cda60f1ec3a29a39a00f208ec0445f18ca7cfed4687538e047  reward_calibration_bc320.json
a3d05de815d67387c48f20f0ce1b078735f43a25aa45d18ab0d14c655ad757d9  stageA_failure_frames.json
8cb2ad3e02afecda21de3cfc3801bcc40d38f467d12a2840d1f75b0e2f67c5d7  stageA_store_diagnosis.json
a6d6815525329b0cf75fa5fdd52b7213214ac808d2a5292a6b7c41036f1ae493  virtual_trajectories_v2.json
```

## 复核方式

```bash
# 1) 校验本目录未被改动
cd docs/reports/evidence/v7_day2_20261205 && sha256sum -c SHA256SUMS

# 2) 重放门禁判定（不需要 ORCA，只读 JSON）
python - <<'PY'
import json
g = json.load(open("day2_warmup_gate.json", encoding="utf-8"))
assert g["GATE_A_PASS"] is False
assert g["A1_explained_variance_gt_0.10"] is False
assert 0.0 < g["explained_variance_last5"] < 0.01
print("gate replay OK", g["explained_variance_last5"])
PY
```
