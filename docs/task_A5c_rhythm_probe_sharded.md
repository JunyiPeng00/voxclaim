# CODEX TASK A.5c — T2 富化：rhythm/disfluency probe（ASR 可插拔: Qwen3-ASR 优先 / Whisper 回退 + parselmouth，7 节点分片）

你是挂在 LUMI 节点的 Executor。给 T2 加 rhythm/语速/停顿/disfluency probe（允许碰 ASR）。
**ASR 引擎可插拔**：优先 **Qwen3-ASR + Qwen3-ForcedAligner-0.6B**（word/char 级时间戳，精度更高，EN/ZH 都更好）；
STEP-0 自检不过则**自动回退 Whisper-large-v3**（return_timestamps="word"）。parselmouth 声学骨架始终在（保底）。
extraction **分 7 个节点并行**；合并后富化 T2={VQ25+F0+rhythm}，重测 verbalizability（raw cosine，与 A.5 可比）。**先于 A.5b**。回报 REPORT。

================================================================================
## 0. CONTEXT
- 设计源 spktag/voxprofile/memory/project-speaker-reasoner.md（A.5/A.5b 结果 + rhythm 两路融合定义）。
- A.5 产物复用：spkreasoner/outputs/verbalizability_vox1o/（Vox1-O 4708 utt 的 emb/vq25/f0 + scorers vox1o_verbalizability.py）；Task A cache outputs/cache/（3000 triplet utt）。
- **ASR 引擎（可插拔；Qwen3-ASR 已在 login 节点装好并 import 级验证通过）**：
  - 优先 **Qwen3-ASR**：code `third_party/Qwen3-ASR`，权重 `models/qwen3_asr/{Qwen3-ASR-1.7B, Qwen3-ForcedAligner-0.6B}`，包在 **`.deps/asr`**（qwen_asr 0.0.6 + parselmouth，--no-deps，干净）。
    入口 `from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner`。ForcedAligner 给 word/char 级时间戳（EN/ZH 都用）。
    **必须 2.7.1 容器 + `PYTHONPATH=$REPO/.deps/asr:$REPO/src`**（**勿用 .deps/reasoner**：其 numpy 2.4.6 会顶坏容器 torch）。
  - 回退 **Whisper-large-v3**（只读本地）：`spktag/voxprofile/models/hf/openai/whisper-large-v3`（return_timestamps="word"）。
  - **勿用** `asr/dllm_qwen/models/qwen3_asr_a2d_*`（Principal 自己的 diffusion-ASR 实验，非官方权重）。
- parselmouth 在 .deps/asr（声学骨架，始终用）。容器 2.7.1 已自带 torch/transformers/librosa/soundfile/nagisa/soynlp/accelerate/qwen_omni_utils/sox/vllm。
- 音频：Vox1-O utt → sv 项目 wav.scp/lmdb（wespeaker_vox1.lmdb）；triplet utt → voxprofile lmdb（同 A.5/A 口径）。
- 提示（可选省事）：voxprofile `outputs/reasoner/probe_cache` / `outputs/probes` 有挺过清理的 probe 缓存，可顺手查有无可复用特征（如 A.5 复用过 probe_timbre 的 25 维 VQ）。但**词/字级时间戳必须用 Qwen3-ASR**（旧 Whisper 转写是清洗文本、无时间戳，不可用）。

## 1. 任务一句话
对 ~7700 个 unique utt（Vox1-O 4708 + triplet 3000 去重）跑 Qwen3-ASR(或 Whisper 回退, 词/字时间戳)+parselmouth 抽 rhythm 特征（**64-shard sbatch 数组**），
合并 → T2:=concat(VQ25,F0,rhythm) → 重跑 A.5 的 5 个打分器（raw cosine）→ 报富化前后 T2(EER/Cllr/AUC) delta。

================================================================================
## 2. ENVIRONMENT + 提交（64-shard sbatch；容器统一 2.7.1）
**用 sbatch 数组提交，不占交互节点**。已写好 `slurm/rhythm_extract_64shard.sbatch`（照 voxprofile/slurm/04_technical_report_qwen3_32b.sbatch 样式：`--array=0-63` + NUM_TASKS=64 + job-local aiter/triton/MIOpen 缓存防锁）：
```bash
cd /pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner
sbatch slurm/rhythm_extract_64shard.sbatch          # 64 个 array 任务，每任务 1 GPU(small-g)
squeue -u pengjuny | grep spkr-rhythm               # 监控
```
- 容器固定 **PyTorch/2.7.1**；overlay 固定 **`.deps/asr`**（qwen_asr + parselmouth + loralib；**勿用 .deps/reasoner**，其 numpy 2.4.6 在 2.7.1 下顶坏 torch）。
- 每 array 任务 = shard `TASK_ID/NUM_TASKS`（`SLURM_ARRAY_TASK_ID`，NUM_TASKS=64）。分片：去重+排序 utt 全表按 `idx % NUM_TASKS == TASK_ID` 取本片（确定性、无重叠、全覆盖）。~7700 utt / 64 ≈ 120 utt/shard。
- 各任务写 `outputs/verbalizability_vox1o_rhythm/cache/rhythm.shard{TASK_ID}.jsonl`（lustre 共享，互不覆盖）。
- **你要建** `scripts/rhythm_extract_shard.py`：接 `--task-id/--num-tasks`，按上述分片跑 ASR(词/字时间戳)+parselmouth，写本 shard jsonl。sbatch 已按此签名调用。

## 3. DO-NOT-TOUCH
- voxprofile / sv 全只读（含 Whisper 权重、lmdb、wav.scp）。新代码 spkreasoner/src/spkreasoner/ + scripts/，产物 outputs/verbalizability_vox1o_rhythm/。
- 纯 spkreasoner 新代码（不 import voxprofile）。

## 4. STEP-0 GATE（任一不过停下回报；先单 array 任务 TASK_ID=0 验，再铺满 0-63）
1. **ASR 引擎 GPU 自检（import 已在 login 验证：torch2.7.1/transformers4.57.6/qwen_asr0.0.6/parselmouth0.4.7 OK；本步在 GPU 节点测真实推理）**：
   用 `from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner` 加载 1.7B + ForcedAligner-0.6B（device=cuda），对 1 条 EN 音频出转写 + **word/char 时间戳**；**优先不用 flash-attn**（eager/sdpa attn）。
   过→用 Qwen3-ASR；不过（flash-attn 硬依赖、ROCm 加载失败、显存不足）→**自动回退 whisper-large-v3**（return_timestamps="word"），REPORT 记明用了哪个引擎+回退原因。两者皆不可用才 STOP。
   可复用 `scripts/_verify_qwen3_asr.py`（import 级）作起点，再加一段 GPU 推理。
2. parselmouth 能对 1 条音频出 Intensity/Pitch/PointProcess（syllable-nuclei 可算）。
3. 能解析 Vox1-O 与 triplet 两类 utt 的音频路径；去重 utt 全表条数打印（应 ~5000–7700）。
4. A.5 缓存（emb/vq25/f0、trial 37611）可读。
   全过才铺 7 节点。

================================================================================
## 5. TASK
### 5a. PHASE 1 — rhythm 分片抽取（7 节点并行，`scripts/rhythm_extract_shard.py`）
对本片每条 utt 抽（写 rhythm.shard{i}.jsonl，每行 {utt_id, features..., availability}）：
- **ASR 路（Whisper-large-v3, word-timestamps）**：词级 token + 时间戳 → words_per_sec、articulation_rate(词/发声时长)、词间停顿数/均时长/占比、hesitation(长 gap 计数/占比)；filler(um/uh) 若转写出现则计，标 best-effort。
- **声学路（parselmouth）**：syllable-nuclei（intensity 峰 + voiced）→ syllable_rate；silent-pause 统计；nPVI/rPVI 节奏变异；filled-pause 声学候选（词间持续浊音/平 F0 段）。
- 每特征带 availability/质量标志（过短/噪/无语音→标低质不丢）。

### 5b. PHASE 2 — 合并 + 富化 + 重测（任一节点，全部分片完成后）
- 合并 7 个 shard → rhythm.jsonl（核验 utt 覆盖完整、无重复）。
- T2 := standardize(concat(VQ25, F0dyn, rhythm))。重跑 A.5 的 S_T1/S_T2/S_T12/S_full/S_resid（raw cosine，复用 vox1o_verbalizability 逻辑）。
- 报 4 度量 + **富化前(VQ25+F0) vs 后(+rhythm) 的 S_T2/S_T12 delta**（EER/Cllr/AUC）；rhythm 特征 availability 分布。

================================================================================
## 6. REPORT
- STATUS + 一句话（rhythm 是否改善/保持 T2、是否保留进 ICASSP）。
- 环境 + 7 节点分片完成情况（各 shard 条数、合并后总数）+ STEP-0。
- rhythm 特征列表 + availability；ASR/声学两路各自贡献（可做 rhythm-only 子集 EER 旁证）。
- 主表（富化后 5×4）+ 富化前后 T2 delta 对照。
- 产物清单 + 偏离。
- GATE 判定：保留 rhythm 进 ICASSP T2？→ 然后上 A.5b（AS-Norm 跑最终 T2）。

## 7. GATE 判据（给 Orchestrator）
GREEN = 富化后 S_T12 EER 改善或持平(不退>0.3pp) 且 rhythm availability 合理(多数 utt 有效) → 保留 rhythm，最终 T2 交 A.5b。
YELLOW = 改善微弱/availability 偏低 → 回报，Principal 定保留/降级(只留 rate+pause 稳健子集)/弃。
RED = 富化后明显变差 或 多数 utt 低质 → rhythm 在 VoxCeleb 不稳，弃，T2 维持 VQ25+F0（仍 GREEN，按原计划上 A.5b）。
