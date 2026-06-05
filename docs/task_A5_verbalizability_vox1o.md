# CODEX TASK A.5 — 夯实"可言说性"金句：VoxCeleb1-O 非饱和口径

你是挂在 LUMI 节点的 Executor。Task A 已 GREEN，但其"50/50 可言说"是在**饱和的音频-音频代理**上量的（不同说话人→embedding 近乎完美可分，concept/residual AUC≈0.99）。
本任务把"可言说性"重测在**标准 VoxCeleb1-O** 上（含同人跨录音 + 同 trait 不同人对，非饱和），并改用**原始命名/音素学特征**做分解（去掉 embedding 子空间泄漏）。
目的：给 ICASSP 头条一个**可证伪、稳定、落在 canonical benchmark** 的"可言说 X%"。跑完回报 REPORT。

================================================================================
## 0. CONTEXT
- 设计源：`spktag/voxprofile/memory/project-speaker-reasoner.md`（Task A 结果 + 金句脆性 + 本 A.5 定义）。
- 本仓库：`spkreasoner/`（env.sh / setup_deps.sh / configs/paths.yaml / Task A 产物 `outputs/interp_gate_v1/` + 缓存 `outputs/cache/`）。
- Task A 硬结论保留：T2 对 Hard +7.4%（0.837→0.911）。本任务**不推翻它**，是把"可言说性"换到非饱和口径。

## 1. 任务一句话
在 VoxCeleb1-O（37,611 trial）上，比较一组**用原始特征的打分器**（命名 T1 / +T2 音素学 / full embedding / 残差）的 SV 表现（EER/minDCF/Cllr/AUC），
给出"命名+音素学解释了多少 SV 判别力、残差扛了多少"的**可证伪阶梯 + 敏感性**，作为 ICASSP 头条。

================================================================================
## 2. ENVIRONMENT（同 Task A）
```bash
cd /pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner
source env.sh && singularity shell $SIF && source env.sh
# 缺包同 Task A（librosa/praat-parselmouth/loralib 已在 .deps；如需 scikit-learn 等补进 requirements-extra.txt）
```
GPU 交互节点跑。

## 3. 外部只读输入
- Trial：`/scratch/project_465002316/junyi/sv/CSL2026/wespeaker_hubert/examples/voxceleb/v5_prune_and_pack/data/vox1/trials/vox1_O_cleaned.kaldi`（`enroll test target|nontarget`，37611 行）。
- 音频：同目录 `../wav.scp`（utt→wav 路径）或 `lmdb`→`/flash/project_465002316/junyi/lmdb/wespeaker_vox1.lmdb/`；`utt2spk` 给说话人标签。
- Balanced ckpt：`configs/paths.yaml` 的 `tab_main_ours_balanced/checkpoints/last.pt`（Task A 已定位）。
- 命名方向拟合用的 **disjoint 集**：Task A 已缓存的 3000 triplet utt 的 emb+VQ+F0（`outputs/cache/`），或 voxprofile train——**绝不在 Vox1-O test 上拟合命名方向**（防循环）。

## 4. DO-NOT-TOUCH
- voxprofile 与 sv/CSL2026 全只读；新代码 `spkreasoner/src/spkreasoner/`，产物 `spkreasoner/outputs/verbalizability_vox1o/`。
- REASONER/打分纯 spkreasoner 新代码，可读缓存；PREP 抽特征可临时上 voxprofile PYTHONPATH（同 Task A 边界）。

## 5. STEP-0 GATE（任一不过停下回报）
1. env OK；trial 文件 `wc -l`=37611；能从 wav.scp/lmdb 取到 Vox1-O 一条音频。
2. balanced ckpt 能对一条 Vox1-O 音频前向出 embedding，且**预处理与 Task A 一致**（采样率/单声道）。
3. **Sanity 锚**：用 full embedding cosine 在 Vox1-O 上跑出 EER ≈ **1.07%**（论文 Tab.4 Ours balanced）。
   若显著偏离（如 >2% 或 <0.5%）→ 预处理/ckpt/对齐有问题，**停下回报**，别继续（否则后续全错）。
   三项过才进 §6。

================================================================================
## 6. TASK
### 6a. PREP — 对 Vox1-O 全部 unique utt 抽特征（写 `outputs/verbalizability_vox1o/cache/`）
- `emb`（balanced ckpt，冻结）、`vq25`（voice_quality 全 25 维）、`f0dyn`（parselmouth）。约 ~4.7k utt。

### 6b. 命名方向拟合（在 disjoint 集，避免循环）
- 在 Task A 缓存（或 voxprofile train）上，回归 emb → [T1 命名 one-hot/序数 + T2 VQ25+F0] 得"命名对齐方向"；
  保存投影。**不碰 Vox1-O test**。

### 6c. 打分器（每条 trial 出分；纯原始特征，不用 embedding 命名子空间当 named）
- `S_T1`：原始类别 trait（gender/age/accent/pitch）的一致性 → 校准 LR 打分。
- `S_T2`：原始音素学（VQ25 + F0 动态）→ cosine/学到的打分。
- `S_T12`：T1+T2。
- `S_full`：full embedding cosine（可选 AS-Norm，先 raw cosine 对齐 1.07%）。
- `S_resid`：emb 减去 §6b 命名方向后的残差 cosine。

### 6d. 指标 + 可言说性阶梯
- 每个打分器报 **EER / minDCF(0.01) / Cllr(min&actual) / ROC-AUC**。
- **可言说性**：用 ≥2 个度量定义"命名+音素学达到 full 的几成"（例如 (a) 1−Cllr 比例、(b) AUC excess 比例、(c) EER 缩减比例），**报全部 3 个 → 敏感性**。
- 复核 **T2 增益在 canonical 上是否仍在**：S_T1 vs S_T12 的 EER/AUC delta。

## 7. REPORT
- STATUS: GREEN/YELLOW/RED + 一句话（可言说 X% 是否非饱和且跨度量稳定）。
- 环境 + **sanity：full-emb Vox1-O EER（须≈1.07%）**。
- 主表：S_T1 / S_T2 / S_T12 / S_full / S_resid 的 EER/minDCF/Cllr/AUC。
- 可言说性阶梯：3 种度量下的 X%（命名+音素学占比）+ 残差占比；T2 在 Vox1-O 的 delta。
- 一句话头条候选（按真实数字填）。
- 产物清单（`outputs/verbalizability_vox1o/`）+ 偏离处。
- GATE 判定：金句是否可进 ICASSP → 是否推进 Task B。

## 8. GATE 判据（给 Orchestrator）
GREEN = (a) full-emb 复现 ≈1.07% EER；(b) 命名-only 明显劣于 full（非饱和，命名 EER ≫ 1%）；(c) "可言说 X%" 跨 3 度量同号、量级稳定；(d) T2 在 Vox1-O 仍有正增益 → 金句可进论文，推进 Task B。
YELLOW = X% 跨度量摇摆大 / T2 增益在 canonical 上消失 → 回报，由 Principal 定调（换度量/换 T2 特征/补 AS-Norm）。
RED = full-emb 复现不出 1.07%（对齐错）或命名-only 也近 1%（仍饱和，不应发生）→ 停，查 PREP/对齐。
