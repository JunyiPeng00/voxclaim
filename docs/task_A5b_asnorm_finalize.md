# CODEX TASK A.5b — AS-Norm 一致化 + 操作性头条定稿

你是挂在 LUMI 节点的 Executor。A.5 已 GREEN 但 S_full 是 **raw cosine 1.70%**（无 score-norm），与论文 1.07%（含 AS-Norm）差一截，且各打分器归一化口径不一致。
本任务：复刻**论文的 AS-Norm 配方**把 S_full 对齐 ≈1.07%，并对**所有打分器一致施加**，重出操作性领衔的主表，**定稿头条**。复用 A.5 缓存，便宜（多为 CPU 重打分）。回报 REPORT。

================================================================================
## 0. CONTEXT
- 设计源：`spktag/voxprofile/memory/project-speaker-reasoner.md`（A.5 结果 + 头条更正：禁用 AUC-excess 单一%，用操作性 EER/minDCF/Cllr）。
- A.5 产物（复用）：`spkreasoner/outputs/verbalizability_vox1o/`（cache 的 Vox1-O emb/vq25/f0、trial_scores、metrics）。
- **论文 AS-Norm 配方（要复刻的真相源）**：`spktag/voxprofile/src/benchmark/eval/sv_trials.py`
  - `topn_mean_std(embeddings, cohort, top_n)` + `score_trials_with_asnorm(...)`：cohort 先减 `mean_vec`，L2 归一，top_n 取 cohort 最高分，算 mean/std，做对称(enroll+test) AS-Norm。
  - cohort = **VoxCeleb2**（`build_cohort_records(corpus="voxceleb2")` / `encode_cohort_with_cache(cohort_corpus="voxceleb2")`），`score_norm_method` 默认 `"asnorm"`，`top_n`/`max_sv_cohort_speakers` 在 config.sv_trials。
  - 可能已有 cohort 缓存：`config.output_dir/sv_cache/voxceleb2_cohort.pt`（读到就复用，**须确认是 tab_main_ours_balanced 编码的**，否则重编）。
- 参考实现（同算法）：`/scratch/project_465002316/junyi/sv/CSL2026/wespeaker_hubert/wespeaker/bin/score_norm.py`（`get_mean_std`，top_n 默认 300）。

## 1. 任务一句话
用论文同款 AS-Norm（VoxCeleb2 cohort，mean-subtract，top_n）把 S_full 锁到 ≈1.07% EER，并对 S_T1/S_T2/S_T12/S_resid **一致施加**同款 score-norm，重出 4 度量主表（操作性领衔），定稿操作性头条。

================================================================================
## 2. ENVIRONMENT（同 A.5；GPU 轻，主要复用缓存重打分）
```bash
cd /pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner
source env.sh && singularity shell $SIF && source env.sh
```

## 3. DO-NOT-TOUCH
- voxprofile / sv 全只读（含 cohort 缓存、sv_trials.py）。新代码 `spkreasoner/src/spkreasoner/`，产物 `spkreasoner/outputs/verbalizability_vox1o_asnorm/`。
- 复刻 AS-Norm 算法可读 voxprofile/sv 代码，但**重打分是纯 spkreasoner 新代码**（可 import 自己的 A.5 模块，不 import voxprofile）。

## 4. STEP-0 GATE（任一不过停下回报）
1. A.5 缓存可读（Vox1-O emb 4708 utt + trial 37611）。
2. 拿到 VoxCeleb2 cohort embedding：优先复用 voxprofile 的 `voxceleb2_cohort.pt`（**核实是 balanced ckpt 编码 + 同预处理**）；
   不可复用则用 balanced ckpt 编码一份 disjoint VoxCeleb2 cohort（cohort 说话人不得与 Vox1-O test 重叠）。
3. **关键 sanity（保险丝）**：用复刻的 AS-Norm 对 S_full 打分 → Vox1-O EER **≈ 1.07%**（容差 ±0.1，匹配论文 Tab.4 balanced）。
   达不到→AS-Norm 配方/cohort/top_n/mean_vec 没对上，**停下回报**，别往下（否则一致化白做）。从 voxprofile config.sv_trials 找 top_n / cohort 规模复现。
   三项过才进 §5。

================================================================================
## 5. TASK
1. **复刻 AS-Norm**（对称 top-N，mean-subtract），先锁 S_full ≈1.07%（STEP-0 已验）。
2. **一致施加到所有打分器**：对 S_T1 / S_T2 / S_T12 / S_full / S_resid，各自用**该打分器对同一 cohort 的分数分布**做 AS-Norm（embedding 类用 emb-cohort 余弦；raw-feature 类 S_T1/S_T2/S_T12 用各自打分函数对 cohort 表征打分得 mean/std）。口径统一=公平。
3. **重出主表**：每打分器 norm 后的 **EER / minDCF(0.01) / Cllr(min&actual) / AUC**。
4. **定稿头条（操作性，不用 AUC 单一%）**：按更正口径——领衔 EER/minDCF/Cllr；命名弱（minDCF≈随机）、残差扛大头、T2 回收一截。AUC 仅附注"饱和端高估弱打分器"。
   报"可言说"时**同时给 1−Cllr / EER 缩减 / AUC 三个比值 + 明确标注分歧**，不挑单一数当卖点。
5. 复核 norm 后 **T2 增益仍在**（S_T1 vs S_T12 的 EER/Cllr delta）。

## 6. REPORT
- STATUS: GREEN/YELLOW/RED + 一句话（S_full 是否锁到 1.07、操作性头条是否成立）。
- 环境 + **S_full AS-Norm EER（须≈1.07%）** + cohort 来源（复用/重编、规模、top_n）。
- 主表（norm 后 5 打分器 × 4 度量）+ raw vs asnorm 对照（至少 S_full/S_resid）。
- 三个"可言说"比值 + 分歧标注；norm 后 T2 delta。
- 定稿头条句（操作性口径，按真实数字）。
- 产物（`outputs/verbalizability_vox1o_asnorm/`）+ 偏离处。
- GATE：金句是否定稿 → 推进 Task B。

## 7. GATE 判据（给 Orchestrator）
GREEN = S_full AS-Norm ≈1.07%(±0.1) 复现论文；所有打分器同款 norm 后主表重出；操作性头条成立（命名 minDCF 仍≈随机、残差仍主导）；T2 增益仍在 → 头条定稿，推进 Task B。
YELLOW = S_full 接近但未达 1.07 / 某打分器 norm 口径存疑 → 回报具体项。
RED = 复现不出 1.07（配方/cohort 错）→ 停，对 voxprofile sv_trials.py 配方逐项核（top_n、mean_vec、cohort corpus/规模、L2 时机）。
