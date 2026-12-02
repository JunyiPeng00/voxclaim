# VoxClaim → CSL 2.0 重构与验证交接文档（Session Handoff）

**交接日期**：2026-12-02  
**适用对象**：后续接手本项目的开发者、科研合作者或自动化 Agent  
**目标项目**：VoxClaim (*Audio-LLMs Receive Speaker Identity Intact, Then Fabricate It*) — ICASSP v1 冻结基线解耦版 & CSL 2.0 期刊扩展版

---

## 1. 仓库拓扑与强安全红线（接手必读）

本项目采用 **Git Worktree 严格物理隔离**，严禁混淆两个目录：

| 目录 | 角色 | 分支 / Commit | 写权限约束 |
|---|---|---|---|
| `/scratch/project_465002316/junyi/spkreasoner` | **ICASSP 冻结原仓**（含 `paper/icassp/` 与冻结 `outputs/`） | `master @ ab3279c`（含原有未提交 `paper/` 与 E4 暂存改动） | **绝对只读（NEVER MODIFY）**。严禁写入、覆盖、git 操作或让脚本向其 `outputs/` 落盘。 |
| `/scratch/project_465002316/junyi/spkreasoner_csl_refactor` | **重构与 CSL 2.0 开发工作区** | `refactor/csl2-core @ 31dda57`（交接文档提交后为下一 commit） | **唯一允许修改和实验落盘的目录**；实验产物统一输出到 `outputs_v2/`。 |

> **关键防呆机制（已在 Phase 6B 落地）**：`examples/voxceleb/v1_icassp/run.sh` 的 Stage 4 已强制传递 `--summary-dir "$exp_dir/stage4_perlayer_summary"`，不会向冻结目录 `outputs/encoder_probe_perlayer/` 写入任何文件。今后新增任何脚本读取冻结数据时，都必须严格保证只读。

---

## 2. 跨服务器迁移完整操作指南（离开 LUMI 到新服务器）

> **重要提醒**：当前开发目录 `spkreasoner_csl_refactor` 是一个 **Git Worktree**（其 `.git` 文件指向 LUMI 绝对路径 `/scratch/project_465002316/junyi/spkreasoner/.git/worktrees/...`），且当前仓库未配置 `git remote`。**请勿直接 `scp`/`rsync` worktree 目录**，否则新服务器上的 git 历史会失效。请按以下 4 步干净迁移：

### Step 1：在 LUMI 上打包代码（完整 Git 历史）与最小冻结数据包（仅 ~90 MB）

```bash
# 1.1 打包完整 Git 历史为单文件 bundle（推荐，零依赖原 worktree 路径）
git -C /scratch/project_465002316/junyi/spkreasoner_csl_refactor \
  bundle create /scratch/project_465002316/junyi/voxclaim_csl2_refactor.bundle refactor/csl2-core
# （若新服务器可访问 GitHub/GitLab，也可直接 git remote add origin <URL> && git push -u origin refactor/csl2-core）

# 1.2 只读打包最小冻结数据包（~90 MB，足够跑通 ICASSP v1 Stage 1–4 + CSL v2 Pillar 1 全量 37,611 trials）
tar -czf /scratch/project_465002316/junyi/voxclaim_frozen_min_outputs.tar.gz \
  -C /scratch/project_465002316/junyi/spkreasoner \
  outputs/system2/calibration/calibration.json \
  outputs/system2/calibration/vox2_k10_pair_scores.npz \
  outputs/system2/b1_trial_lrs.jsonl \
  outputs/system2/b1_traces_full.jsonl \
  outputs/system2/metrics_b1.json \
  outputs/system2/dissociation_full/dissociation_metrics.json \
  outputs/system2/dissociation_full/demo_traces.jsonl \
  outputs/system2/dissociation_full/transcripts.jsonl \
  outputs/encoder_probe_perlayer/per_layer_eer

# 1.3（可选，~660 MB）若需在新服务器升级 Pillar 1 为逐属性细粒度特征，额外打包 verbalizability 缓存（不含 17 GB w2vbert）：
tar -czf /scratch/project_465002316/junyi/voxclaim_verbalizability_caches.tar.gz \
  -C /scratch/project_465002316/junyi/spkreasoner \
  outputs/verbalizability_vox1o \
  outputs/verbalizability_vox1o_asnorm \
  outputs/verbalizability_vox1o_asnorm_k10_sv \
  outputs/verbalizability_vox1o_ltf_ltas \
  outputs/verbalizability_vox1o_pitchfix \
  outputs/verbalizability_vox1o_rhythm
```

将上述 `.bundle` 与 `.tar.gz` 通过 `scp` / `rsync` 传输到目标服务器即可。

### Step 2：在新服务器克隆代码、解压数据并安装 Python 环境

支持任意 Linux 服务器（纯 CPU、NVIDIA CUDA 或 AMD ROCm），**无需 LUMI Singularity 容器**：

```bash
# 2.1 从 bundle 恢复为独立完整 Git 仓库
git clone voxclaim_csl2_refactor.bundle spkreasoner_csl_refactor -b refactor/csl2-core
cd spkreasoner_csl_refactor

# 2.2 解压冻结数据到同级只读目录（例如 ../voxclaim_frozen/outputs）
mkdir -p ../voxclaim_frozen
tar -xzf ../voxclaim_frozen_min_outputs.tar.gz -C ../voxclaim_frozen
chmod -R a-w ../voxclaim_frozen/outputs   # 可选：文件系统级设为只读保护

# 2.3 创建 Python >= 3.12 环境并安装依赖
conda create -n voxclaim python=3.12 -y && conda activate voxclaim
# 纯 CPU（单测 + ICASSP v1 等价验证 + CSL Pillar 1/2/4 评分）：
pip install -e ".[dev]"
# 含 GPU 模型与音频处理（Pillar 2/3 Audio-LLM 推理、LEACE 钩子、非名人音频重采样）：
pip install -e ".[dev,torch,audio]"
# （NVIDIA CUDA 请按机器驱动版本预先安装对应 torch wheel，再 pip install -e ".[dev,audio]"）
```

> **多核 CPU 提示**：在 64/128 核服务器上运行 `pytest` 或 `scikit-learn` 时，建议设置 `export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4`，避免 OpenBLAS 线程争用导致变慢。

### Step 3：新服务器落地后 3 步冒烟验收

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export FROZEN_OUT="$(cd ../voxclaim_frozen/outputs && pwd -P)"

# 3.1 全量单元测试（预期：56 passed）
pytest -p no:cacheprovider -q

# 3.2 ICASSP v1 冻结版 37,611 trials 全量等价性 + Stage 1–4 实跑（预期：overall_pass: true, exit 0）
bash examples/voxceleb/v1_icassp/run.sh --stage 1 --stop-stage 4 --frozen-outputs "$FROZEN_OUT"

# 3.3 CSL 2.0 Pillar 1 实跑（去掉 --max-trials 即跑全量 37,611 trials）
bash examples/voxceleb/v2/run.sh --stage 1 --stop-stage 2 --frozen-outputs "$FROZEN_OUT" --max-trials 4000
```

### Step 4：代码中残留的 6 处 LUMI 默认路径与新服务器覆盖方式

核心 CLI 与 WeSpeaker 配方均支持参数显式传参，无需改源码即可在新服务器运行；以下列出所有含 LUMI 默认路径的模块及覆盖方式：

| 文件与行号 | 默认 LUMI 路径 | 新服务器覆盖方式 |
|---|---|---|
| `src/spkreasoner/core/errata.py:144` | `/scratch/project_465002316/junyi/spkreasoner/outputs` | 传 `--frozen-outputs <新路径>` |
| `src/spkreasoner/system2/data.py:27` | `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner` | 设环境变量 `export SPKREASONER_MAIN_REPO=<新路径>` |
| `src/spkreasoner/system2/orchestrate.py:56-64` | Qwen3-Omni HF 权重、Vox1 数据、LMDB 默认路径 | 通过 CLI 显式传入 `--model-path` / manifest 路径 |
| `src/spkreasoner/encoder_probe/common.py:18` | `/scratch/project_465002316/junyi/spktag/voxprofile` | 传 `--voxprofile-root <新路径>` |
| `src/spkreasoner/encoder_probe/data.py:10` | `.../vox1/trials` | 新语料优先使用 `AudioManifestResolver`（`examples/non_celebrity/v1/`） |
| `examples/voxceleb/{v1_icassp,v2}/run.sh` | 自动探测 `$REPO_ROOT/outputs` 或 `../spkreasoner/outputs` | 显式传 `--frozen-outputs <新路径> --exp-dir <输出路径>` |

---

## 2B. LUMI 原环境复现命令与契约同步规范

若仍在 LUMI 登录节点/计算节点复现：

```bash
SIF=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.4-python-3.12-pytorch-v2.7.1.sif
WORKTREE=/scratch/project_465002316/junyi/spkreasoner_csl_refactor

singularity exec -B /scratch,/pfs "$SIF" bash -c "
set -euo pipefail
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
cd '$WORKTREE'
export PYTHONPATH='$WORKTREE/src'
python3 -m pytest -p no:cacheprovider -q
"
```

### 提交前必跑：契约表同步（已内置到仓库 `tools/`）
`tests/test_reorganization_contracts.py` 会比对 `git ls-files --stage`（Git 暂存区）与 `tests/contracts/reorganization_interfaces.tsv`。在新服务器或 LUMI 上新增或修改受跟踪文件后，提交前按以下顺序执行：

```bash
git add -A                                   # 1. 先将改动加入暂存区
python3 tools/sync_reorg_contracts.py .      # 2. 按暂存区同步契约清单
git add tests/contracts/reorganization_interfaces.tsv tests/test_reorganization_contracts.py
pytest -p no:cacheprovider -q                # 3. 验收 100% 通过后 git commit
```

---

## 3. WeSpeaker 五层解耦架构总览

架构参考 `wenet-e2e/wespeaker`，并通过 `tests/test_phase6_wespeaker_layers_and_parity.py` 的 AST 静态依赖检查与无 `torch` 懒加载单测持续守护：

| 层级 | 包 / 目录 | 核心职责 | 依赖规则 |
|---|---|---|---|
| **Layer 0** | `src/spkreasoner/core/`<br>`src/spkreasoner/utils/` | 纯数学叶节点：`metrics.py`（精确线性插值 EER、legacy EER、tie-grouped minDCF、PAV $C_{\text{llr}}^{\min}$）、`calibration.py`（类平衡 log-LR 与 7-mask 融合）、`residual.py`、`scores.py`、`traits.py`、`errata.py` | 严禁导入 `system2`、`encoder_probe`、`models`、`eval`、`bin`（仅 `core/errata.py` 作为只读历史审计辅助显式豁免） |
| **Layer 1** | `src/spkreasoner/dataset/`<br>`src/spkreasoner/features/` | 数据集无关清单解析 `AudioManifestResolver`（Kaldi/TSV/JSONL，抗混叠 `scipy.signal.resample_poly`，拒绝 Kaldi 管道注入）与特征提取 | 仅依赖 Layer 0 |
| **Layer 2** | `src/spkreasoner/models/`<br>`src/spkreasoner/encoder_probe/` | `models/__init__.py` 采用 PEP-562 懒加载（无 `torch` 可导入）；编码器适配器、MHFA/SVHead、checkpoint 安全加载、E5 逐层探针 `perlayer.py`、因果探针 `causal_probe.py`（Control-Task、归一化 Online MDL、仿射预条件 3-way LEACE、可重置 `DecoderHookController`） | 依赖 Layer 0–1 |
| **Layer 3** | `src/spkreasoner/eval/dissociation.py`<br>`src/spkreasoner/system2/` | 无 GPU 词边界 ASR 锚定 `eval.dissociation`；System-2 核心：`verifier.py`（默认严格校验 `verify_tier_llrs=True` 且零边界判决符号一致）、`trace_ops.py`（带免责声明感知的 `detect_perceptual_claim` 与符号对齐的 `calibrated_decisive_tier`）、`pillar1.py`、`interventions.py`、`over_reliance.py` | 依赖 Layer 0–2；`interventions.py` 直接依赖 `eval.dissociation`，不再依赖根单体 `e4_dissociation.py` |
| **Layer 4** | `src/spkreasoner/bin/` | 统一 CLI 入口：`eval_v1_icassp`、`run_errata`、`compute_metrics`、`eval_pillar1`、`eval_interventions`、`eval_causal_probe`、`eval_over_reliance`（已注册至 `pyproject.toml` `[project.scripts]`） | 编排 Layer 0–3 |
| **Layer 5** | `examples/` | 多阶段 WeSpeaker 配方：<br>- `examples/voxceleb/v1_icassp/`（ICASSP v1 解耦复现与等价校验）<br>- `examples/voxceleb/v2/`（CSL 2.0 期刊全流程）<br>- `examples/non_celebrity/v1/`（非名人语料模板：VCTK / CNCeleb）<br>- `examples/voxceleb/v1/`（原契约锁定目录，保持不动） | 仅调用 Layer 4 CLI |

> **遗留代码说明**：`src/spkreasoner/` 根目录下仍保留 11 个 ICASSP 历史脚本单体模块（~9,400 LOC，以及 `encoder_probe/scoring.py`），仅用于兼容历史复现脚本，解耦后的 `v1_icassp` 和 `v2` 均不依赖它们。所有可选依赖（`parselmouth`、`lmdb`、`soundfile`）已做懒加载防护，全包 100% 模块在容器内可直接 import。

---

## 4. 重构提交历史（`refactor/csl2-core`）

| Commit | 阶段 | 核心交付 |
|---|---|---|
| `81d3d52` | Phase 1 | 提取 Layer 0 数学叶节点，修复 PAV / minDCF / 说话人排除 |
| `0c9a5b6`..`e850f4c` | Phase 2 | 加固 System-2 schema/verifier/planner，构建 Pillar 1 & 2 引擎 |
| `8838590`..`9bd7167` | Phase 3 | 模块化 `encoder_probe`，新增非名人解析器、LEACE/MDL 探针与 Over-Reliance RCT 引擎 |
| `3c2ee43` | Phase 4 | 按 CSL 压力测试修正 Pillar 1–3（操作性鸿沟、通道 $C_{\text{llr}}$、positivity 分层、交叉 bootstrap） |
| `666b0bb` | Phase 5A | 修复 Astra 首轮审计 7 项 P0 + 15 项 P1 数学/统计缺陷，引入 WeSpeaker `bin/dataset/models/utils` |
| `b15ed17` | Phase 5B | 闭环 `opus5.5` 门禁 5 项尾项（符号对齐 decisive tier、默认严苛 verifier、显式阈值策略、fail-closed RCT、可重置 LEACE hook）；通过 `opus5.5` **`PASS`** |
| `f171735` | Phase 6 | 完成 WeSpeaker 五层严格解耦、`eval_v1_icassp` + `v1_icassp/run.sh`、37,611 条数据等价验证与 `docs/csl2_research_design.md` |
| `31dda57` | Phase 6B | 闭环 `fable` + `astra` 二轮联合检出的 5 项工程发布阻塞 bug + 升级默认 3-way 互斥 LEACE 评估，**56/56 容器 pytest 全过** |

---

## 5. 已验证数据结果与当前产物清单

所有最新实跑产物位于 `/scratch/project_465002316/junyi/spkreasoner_csl_refactor/outputs_v2/`：

1. **ICASSP v1 全量等价性（37,611 trials）**：
   - `outputs_v2/voxceleb_v1_icassp/stage1_v1_parity.json`
     - `overall_pass = true`
     - `max_tier_llr_abs_diff = 0.0`
     - `max_metric_parity_diff_vs_frozen = 0.0`（覆盖 7 个 mask 的 legacy EER / AUC / $C_{\text{llr}}^{\text{act}}$ / minDCF）
     - `strict_verify_pass = 37,611 / 37,611`（含零边界判决符号一致检查）
     - `conflict_traces = 8,954`，`opposing_decisive_attributions = 0`
     - E4 demo 词边界 ASR 锚定：`5 / 5 GROUNDED`
   - `outputs_v2/voxceleb_v1_icassp/stage2_icassp_errata.json`：量化冻结 T1 AS-Norm 极端下尾（`-380,963.03`）与 `coef = 1.86e-6`（B1 融合 `5.4e-6`）退化。
   - `outputs_v2/voxceleb_v1_icassp/stage3_b1_full_metrics.json`：Full-mask 插值 EER = `1.2020%`，PAV $C_{\text{llr}}^{\min}$ = `0.04387`，actual $C_{\text{llr}}$ = `0.08370`，minDCF(0.01) = `0.17092`。
   - `outputs_v2/voxceleb_v1_icassp/stage4_perlayer_summary/per_layer_summary.{md,json}`：4 编码器 U 型/深度峰值曲线（`qwen3_omni` L21 `14.174%`、`qwen2_audio` L20 `39.123%`、`audio_flamingo_3` L21 `29.545%`、`salmonn` L21 `32.518%`），冻结目录零改动。

2. **CSL 2.0 Pillar 1 试点实跑（4,000 trial 子样本）**：
   - `outputs_v2/voxceleb_v2/stage2_pillar1.json`
   - 严格双端说话人互斥 CV：`train_test_speaker_overlap = 0`，`n_eval = 2,425`（2,027 target / 398 non-target）
   - `logistic`：可言说 EER `16.33%` vs 全表征 `0.64%`（`vfrac = 0.5107`）
   - `hist_gbdt`：可言说 EER `14.07%` vs 全表征 `0.60%`（`vfrac = 0.5490`）
   - `mlp`：可言说 EER `15.64%` vs 全表征 `0.79%`（`vfrac = 0.5430`；注：MLP 全表征校准损失偏高 `0.307`，全量实验需复核正则化/早停）

---

## 6. 多模型独立核验记录与 Scratch 审计报告路径

审计日志保存在 `/users/pengjuny/.gemini/antigravity/brain/7fd6f0fd-0b4f-4a4c-822f-d09a95e37e62/scratch/`：

| 核验模型 | 审计对象 | 结论 | 报告路径 | 状态 |
|---|---|---|---|---|
| `opus5.5` | Phase 5B (`b15ed17`) | **`GATE_VERDICT: PASS`** | `scratch/opus55_phase5b_gate.md` | 已通过 |
| `fable` | Phase 6 (`f171735`) | **`PASS_WITH_CAVEATS`**（独立重算 37,611 trials 误差 $\le 2\times 10^{-16}$） | `scratch/fable_phase6_verify.md` | 2 项 P0 均已在 `31dda57` 修复 |
| `astra` (`gpt-6-astra`) | Phase 6 (`f171735`) | **`FAIL`**（4 项工程 bug + 期刊科学建议） | `scratch/astra_phase6_verify.md` | 4 项工程 bug + 3-way LEACE 均已在 `31dda57` 修复并有单测锁定 |

**Phase 6B (`31dda57`) 修复清单（均已由 `test_phase6b_fable_and_astra_blockers_fixed` 覆盖）**：
1. `perlayer.py summarize` 新增 `--summary-dir`，`v1_icassp/run.sh` Stage 4 改为严格只读冻结目录。
2. `eval_v1_icassp.py` 新增 `overall_pass` 并在校验失败时返回退出码 `1`。
3. `system2/verifier.py` 同时校验 `abs(observed - expected) <= atol` 与 `expected_decision == observed_decision`。
4. `system2/over_reliance.py` 遍历全部计划 `answer_key` 条目与臂，输出 `num_planned_items`、`num_unrated_items`、`missing_rating_cells`、`missing_arms`、`verdict_only_control_available`。
5. `bin/eval_interventions.py score` 新增 `--transcripts-jsonl` 以启用 CLI 文本锚定评分。
6. `encoder_probe/causal_probe.py` `evaluate_leace_out_of_sample` 默认采用严格三路互斥切分（`disjoint_3way`：`eraser_train` / `probe_train` / `holdout`）。

---

## 7. 下一阶段优先级任务清单（面向 CSL 2.0 投稿）

完整科学问题（核心双侧瓶颈命题与 RQ1–RQ4 / H1–H4）见 `docs/csl2_research_design.md`。建议按以下 4 步顺序推进：

### P0 — Pillar 1 全量实验与特征升级（CPU / 现有缓存，可立即启动）
- [ ] 在全量 **37,611** 条 Vox1-O trials 上运行 `examples/voxceleb/v2/run.sh --stage 1 --stop-stage 2`（消除 4,000 子样本中的 target/non-target 偏斜），并补充 **Vox1-H 与同性别试次对照**。
- [ ] 将 Pillar 1 输入从 2 维压缩标量（`t1_score`, `score_T2`）升级为**逐属性细粒度特征向量**，避免信息瓶颈归因于前置标量压缩；补充重复折 / bootstrap 置信区间。
- [ ] 针对 `explanation_channel_cllr` 增加 `verdict_only` 与 `score_only` 消融对照，并排查 `mlp` 在全表征上校准损失偏高（`0.307`）的问题。
- [ ] 论文中透明披露：冻结 T1 的 AS-Norm 下尾退化，以及冻结 B1 traces 中 `"T3"` 字段实际存储的是 `S_full_asnorm` 而非正交残差。

### P1 — Pillar 2 正交反事实 Audio-LLM 真实推理（LUMI GPU Slurm 作业）
- [ ] 使用 `spkreasoner.bin.eval_interventions build`（带 `--admissible-threshold-range`）生成 ~1,200–2,400 条近/远阈值平衡反事实包。
- [ ] 在 **Qwen3-Omni**、**Qwen2-Audio**、**Audio-Flamingo-3** 上运行真实推理，收集回复并通过 `eval_interventions score --transcripts-jsonl ...` 分层报告 `deployment_support` vs `stress_test` 下的声学编造率、假属性复读率与 ASR 词汇锚定率。

### P2 — Pillar 3 解码器机制定位与非名人泛化（LUMI GPU Slurm 作业）
- [ ] 利用 `DecoderHookController.attach_capture` 提取 Vox1-O 与 **VCTK 同文本异说话人最小对**（经 `examples/non_celebrity/v1/`）在编码器 → 适配器 → 解码器各层的 prefill 音频 token 状态。
- [ ] 逐层运行 `eval_causal_probe`（Control-Task Selectivity、Online MDL、`disjoint_3way` LEACE + 非线性残差探针）。
- [ ] **重要对照补齐**：除等秩随机擦除外，增加**L2 失真量匹配的随机子空间对照**，并在真实解码器生成时测量 **WER / PPL 流畅度控制**，同时明确区分 E5 无头余弦 EER（14–45%）与有监督 MHFA 探针 EER（0.23–2.94%）。

### P3 — Pillar 4 人类过度依赖盲测 RCT
- [ ] 在招募评委前完成**参与者维度的统计功效分析**（3 名评委不足以支撑人群级泛化结论）。
- [ ] 扩展 `eval_over_reliance sample` 导出**物理分离的评委盲测 JSON 与锁定的 `answer_key` JSON**，并实体化盲测音频文件（`blind_audio/OR_XXXX_{enroll,test}.wav`）。
- [ ] 增加**长度/不确定度匹配对照臂**以隔离解释篇幅和语气置信度混杂，完成后用 `eval_over_reliance score` 计算双向交叉 Bootstrap 对比区间。

---

## 8. 已知环境限制与运维注意事项

1. **LUMI `uan04` `codex` 沙盒限制**：登录节点运行 `codex exec` 时内部 `bwrap` 会因命名空间/临时文件系统触发 `ENOSPC`；严禁使用 `--dangerously-bypass-approvals-and-sandbox` 或 `-s danger-full-access`，如需调用 `gpt-6-astra` 审计，保持 `-s read-only` 并通过标准输入喂送代码与容器实跑原文，或在具备正常用户命名空间的节点运行。
2. **可选重型依赖**：容器默认环境未预装 `parselmouth`（Praat），相关模块已懒加载保护；若需重新提取 Praat/声学韵律特征，请在对应 conda/venv 或专属容器内运行。
3. **测试与契约验证标准**：任何合并到主线前的修改，必须满足：
   - 容器内 `python3 -m pytest -p no:cacheprovider -q` **100% 通过**（当前 56/56）；
   - `examples/voxceleb/v1_icassp/run.sh --stage 1 --stop-stage 4` 退出码 `0` 且 `overall_pass: true`；
   - `/scratch/project_465002316/junyi/spkreasoner` `git status` 与冻结 `outputs/` mtime 零变化。
