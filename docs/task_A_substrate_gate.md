# CODEX TASK A — spkreasoner 证据底座 + System-0 基线（可解释性可行性 gate）

你是挂在 LUMI SLURM 节点的 Executor。只做本任务；所有新代码/产物落在 `spkreasoner/`；voxprofile 一律**只读**。
跑完回报结构化 REPORT。目标：建起三层证据底座 + 确定性 System-0 基线，并验证两条承重假设是否成立（gate）。

================================================================================
## 0. CONTEXT（先全读，磁盘核实优先于任何记忆/本 prompt）
- 本仓库设计真相源：`/pfs/lustrep1/scratch/project_465002316/junyi/spktag/voxprofile/memory/project-speaker-reasoner.md`
  （三层证据 T1/T2/T3、残差=正交分解+原型范例、LLM 只编排、两系统对照、本 Task A 定义）。
- 本仓库自身：`spkreasoner/README.md` + `spkreasoner/memory/MEMORY.md` + `spkreasoner/configs/paths.yaml`（外部只读输入）。
- 要复用的 voxprofile 代码（仅“特征抽取 PREP”阶段允许临时上 PYTHONPATH，见 §3 边界）：
  - dual-encoder 推理 / speaker embedding：`spktag/voxprofile/src/benchmark/`（找 embedding/检索入口）+ `src/models`。
  - voice-quality 25 维模型：`spktag/voxprofile/src/probes/voice_quality_wavlm.py`（输出 25 维，VOICE_QUALITY_LABELS）。
  - 现有确定性 reasoner（System-0 蓝本）：`src/reasoner/{schema,verifier,rule_based,acverify}.py`（trace=claim/plan/evidence/decision/verify）。

## 1. 任务一句话
对 3000 个 test triplet，建：T1 类别 trait（取自卡）、T2 语音学风格（voice-quality 25 维 + 新 F0 动态）、
T3 正交残差（speaker embedding 减去 T1+T2 可解释子空间）三层证据；每层出校准 LR；用**确定性固定策略**融合成
System-0 判决；产出 gate 指标：①T2 对 Hard 的增益 ②可言说性分解 X% ③Cllr 校准。

================================================================================
## 2. ENVIRONMENT（用本仓库新建的 overlay，不复用 voxprofile 的 .deps）
```bash
cd /pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner
source env.sh                 # module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827 + 设 $SIF + PYTHONPATH
singularity shell $SIF
source env.sh                 # 容器内再设一次（PYTHONPATH/caches）
python3 scripts/check_missing.py        # 看容器已有什么；把缺的（如 parselmouth/scikit-learn）写进 requirements-extra.txt
bash setup_deps.sh            # 只装缺的到 .deps/reasoner（gitignore）
```
在已分配 GPU 交互节点上跑（`squeue -u pengjuny` 找节点；`srun ... --jobid=<id> --overlap --pty $SHELL` 进去）。

## 3. DO-NOT-TOUCH / 边界（违反即失败）
- voxprofile 全部只读：不改/删其 `outputs/benchmark/` 4 个 KEEP、`models/`、`manifests/` canonical+rollback、任何 src。
- 不重训任何编码器、不跑 SV EER、不动 voxprofile 的 `.deps`。
- 新代码写 `spkreasoner/src/spkreasoner/`，产物写 `spkreasoner/outputs/`，prompt/doc 写 `spkreasoner/docs/`。
- **PREP 阶段允许**临时 `PYTHONPATH=…/voxprofile/src:$PYTHONPATH` 仅用于“抽 embedding / 抽 25 维 VQ”，
  把结果缓存成 npy/jsonl 到 `spkreasoner/outputs/cache/`。**REASONER 阶段必须是纯 spkreasoner 新代码**读缓存，
  不得 import voxprofile（保持仓库独立）。若需改 voxprofile 代码才能抽特征→停下回报，不要改它。

## 4. STEP-0 GATE（任一不过就停下回报，别硬跑）
1. `squeue -u pengjuny` 有可用 GPU 节点；`source env.sh` 后 `echo $SIF` 非空、容器内 `python3 -c "import torch; print(torch.__version__, torch.cuda.is_available())"` OK。
2. 读 `configs/paths.yaml`，`wc -l` 三个 manifest = 56692 / 3000(test) / …；否则 STOP。
3. 定位 balanced dual-encoder ckpt 子目录（读 voxprofile `outputs/.../pitch_v2_hf_nli_identity_v2_clean_paper_full/` 的 phase_4 summary，
   对应论文 Tab.4 Ours balanced=CF 93.84/Hard 72.53），能成功 load 且对 1 条音频前向出 embedding。
4. `voice_quality_wavlm` 对 1 条音频能出 25 维。
5. F0 库（parselmouth 或 pyworld）能对 1 条音频出 F0 序列。
   5 项全过才进 §5。

================================================================================
## 5. TASK
### 5a. PREP — 特征抽取（可复用 voxprofile，写缓存）
对 test triplet 涉及的所有 utterance（anchor + positive/hard 卡对应说话人的 enroll utt）抽并缓存到 `outputs/cache/`：
- `emb.npy`/索引：balanced ckpt 的 speaker embedding e（音频塔输出，冻结）。
- `vq25.jsonl`：voice-quality **全 25 维**（不是只 5 维 texture）。
- `f0dyn.jsonl`：新 F0 动态特征（mean/median/std/range/5–95 分位/declination 斜率/轮廓简单统计）。纯读音频、CPU 即可。
- T1 类别 trait（gender/age/accent/pitch）直接取自 cards（声明值）+（若有）voxprofile 缓存的 per-utt probe 输出；不新跑 probe。

### 5b. REASONER（纯 spkreasoner 新代码，读 §5a 缓存）
1. **T2 接线**：把 25 维 VQ + F0 动态组装成 T2 证据向量。
2. **T3 正交分解头**：把 e 线性回归到 [T1 one-hot/序数 + T2 向量] → 概念对齐子空间；e 在其正交补的投影 = 残差 r。
   保存投影矩阵 + 每条 utt 的 (concept_part, residual_part)。
3. **原型范例解释**：对每个 anchor，在 enroll 集残差子空间里找最近邻，记 nearest_exemplar_id + sim（ProtoPNet 最小版）。
4. **per-tier LR + 校准**：对 test 的 same/diff（来自 triplet 的 pos vs hard）分别用 T1 / T2 / T3 子空间打分；
   各层用 logistic 或 PAV 做分数→LR 校准；报 min Cllr 与 actual Cllr。
5. **System-0 固定策略融合**：确定性融合三层 LR（固定权重/和式，蓝本=voxprofile `rule_based.py`+`protocol_decision`，但扩到 3 层），
   出判决；复刻 voxprofile trace schema（claim/plan/evidence/decision）并扩 `residual` 证据类型（连续 LR + nearest_exemplar，不走离散 verdict）；
   过一遍 `verify_trace` 风格的自洽检查。

### 5c. GATE 指标（写 `outputs/interp_gate_v1/metrics.json` + 一页 `report.md`）
- **T2 增益**：3000 triplet 上 Hard 判别，「仅 T1」vs「T1+T2」的 accuracy/AUC delta。
- **可言说性分解**：概念子空间 vs 残差子空间各自的说话人判别力（如 Hard acc 或 1K gallery 风格 same/diff EER）→「命名解释 X%」。
- **校准**：三层 + System-0 融合的 min/actual Cllr。
- **System-0 基线数**：CF / Hard 判决 accuracy（供日后 System 1 Qwen 编排器对照）。
- **3 个 demo trace**：选 Hard triplet，展示 T1“像”但 T2/T3 把两人分开 + 指出承担判别的层 + 残差最近范例。

================================================================================
## 6. REPORT（回报用此结构）
- STATUS: GREEN / YELLOW / RED + 一句话（gate 是否通过）。
- 环境：节点、$SIF、容器 torch 版本、balanced ckpt 子目录名、三 manifest 行数核实、setup_deps 装了哪些缺包。
- PREP 统计：抽了多少 utt 的 emb/vq25/f0。
- 结果表：T2 对 Hard 的 delta；可言说性 X%（命名 vs 残差判别力）；min/actual Cllr；System-0 CF/Hard accuracy。
- 3 个 demo trace（claim / 三层证据+LR / decision / 残差最近范例）。
- 产物清单（`spkreasoner/outputs/` 下）+ 任何偏离本 prompt 处。
- GATE 判定：是否建议推进 Task B（System 1 = QwenTextPlanner 编排器叠在本底座上）。

## 7. GATE 判据（给 Orchestrator 用）
GREEN = T2 对 Hard 有正增益 且 残差分解给出非退化的可言说性数字 且 校准 Cllr 合理 → 推进 Task B。
YELLOW = 部分成立（如 T2 增益弱）→ 回报具体弱项，由 Principal 决定调 T2/T3 设计。
RED = T2 无增益 或 残差退化 或 无法校准 → 停，重审三层设计。
