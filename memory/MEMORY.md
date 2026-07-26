# spkreasoner — Project Memory (Index)

最后更新: 2026-06-04

> 本仓库 = SpeakerCard-1M 的 Part 1「可解释 speaker reasoner」独立实现。
> **设计真相源仍在** `spktag/voxprofile/memory/project-speaker-reasoner.md`（含三层证据/残差路线/LLM 角色等决策）。
> 本 MEMORY 只记本仓库自身的事实（独立性、环境、外部输入）。行动前 `ls`/`wc -l` 核实磁盘。

## 仓库定位
- 路径: `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner`（spktag 的兄弟目录，独立 git）。
- **不依赖 voxprofile 代码**；只读其 manifests/ckpt/lmdb 作外部输入（见 `configs/paths.yaml`）。

## 环境（speaker-card `.deps` overlay 模式）
- 容器: `module purge; module load LUMI; module load PyTorch/2.7.1-rocm-6.2.4-python-3.12-singularity-20250827; singularity shell $SIF`。
- 本地只装额外包到 `./.deps/reasoner`（`pip --target`），靠 `PYTHONPATH` 叠加；`env.sh` 一键设好。
- 工作流: `check_missing.py` 看容器已有 → 只把缺的写进 `requirements-extra.txt` → `setup_deps.sh`。
- secrets 走 gitignored `secrets.env`（**不进 git**；voxprofile 的 Readme.txt 有明文 key,建议轮换）。

## ★ 关键路径 / TODO → docs/TODO.md
- 单一行动清单在 `docs/TODO.md`：进行中=编码器-probe(6节点等回报);下一个=System 2 reasoner build(top档 make-or-break);留 camera-ready=K=10→对齐SLT cohort精确1.07%(换 cohort 须全梯重跑,非全音频)、ICASSP 起草、related_work 存档、ExPO(真实近邻)划界。

## ★ CANONICAL pitch/F0 计算(R8 修正后;勿用 probe_pitch 基础)
- **T1 pitch = multitool 三系统共识**(Praat+CREPE+RMVPE, median_of_valid_tool_medians, floor75/ceil500)→pitch_bucket。
  勿用 probe_pitch 基础单工具(octave-doubling 退化 74% very_high)。
- **T2 F0 dynamics = CREPE-lite contour**(crepe_lite_contour:floor75_ceil500, octave-robust),非 Praat to_pitch。
- 实现 R8 `scripts/pitch_f0_fix_shard.py` → `outputs/verbalizability_vox1o_pitchfix/cache/pitch_f0_by_vox.jsonl`。
  sanity 健康分布(Vox1-O high+very_high~24% 非 73%)。SV 测量三口径对齐:multitool pitch / CREPE F0 / full-utterance embedding。

## paper/ 文献定位(2026-06-05)
- `paper/related_work_positioning.md`:ICASSP "Speaker Reasoner" 贡献定位 + 7 领域 landmark + 3 最近邻区分 + reviewer 堵点(web-verified URLs,起草核 DOI)。
- ⚠ 最近邻:**PhiNet(phinet2026, arXiv 2604.01590, IEEE TASLP 2026)** 最贴脸(forensic-motivated 音素可解释,与我们 productive tension) · **ExPO(ma2025expo, SPL 2025, 同组)** · **SpeakerLLM(2605.15044, 训 audio-LLM 做 SV-reasoning+trace)** · Audio-Maestro/SpeakerSleuth/speech-aware-LLM SV(2603.10827, LALM 自感知自定案,我们感知归工具)。
- ✅ **引用全核(2026-06-07 WebSearch/WebFetch)**:⚠ PhiNet 2026-06-05 被**误判虚构、其实是真的**,已恢复为最贴脸近邻(教训:宣布虚构前先 WebFetch)。ExPO/ren2025allmsv/Audio-Maestro/SpeakerSleuth/SpeakerLLM/speech-aware-LLM-SV/Qwen3-Omni/Vox-Profile/de Jong-Lendle 全真实;refs.bib 两条 author=Anonymous 已填真作者。⚠ **refs.bib↔speaker_reasoner.tex cite key 大面积 desync,改写时 reconcile。**
- 新颖净判:①首次"可言说性=操作性校准的验证预算分解"(非泄漏探针/属性可恢复性) ②首次 forensic LR+音频LLM编排(感知归工具)+可验证 trace+残差范例 合成 SV 推理器。诚实卖点:不超 dual-encoder,贡献在可解释+校准+可验证。

## 设计要点（详见 voxprofile 的 project-speaker-reasoner.md）
- 三层证据 T1 类别 trait / T2 语音学风格(voice-quality 25 维+F0 动态) / T3 不可说残差(正交分解+原型范例)。
- **分工锁定**: 感知→工具probe; 决策&校准分数→确定性 LR 融合头(Cllr); **编排+解释→LLM(audio-LLM agent MiMo)**。
  LLM 只 规划查哪些 probe / 交叉质询 / 写 forensic 报告 / 渲染证据强度措辞; verify_trace 保 faithfulness+感知权威归工具。
- 第一步 = Task A 确定性可行性 gate(接 20 维 voice_quality + F0 probe + 残差分解 + 报 T2 增益/可言说性/Cllr)。

## 外部只读输入（configs/paths.yaml；2026-06-04 行数）
- cards 56692 · cf 220405 · triplets 189201/747/3000 · dualenc ckpt 7 last.pt(用 balanced) · lmdb 音频 · models/。

## 状态
- 2026-06-04: 仓库 scaffold + env overlay 建好。尚未 `setup_deps`(需进容器)、尚未写 src 逻辑、未首次 commit。
- 2026-06-04: **Task A 草稿已写** `docs/task_A_substrate_gate.md`（三层证据底座+System-0 基线+gate；PREP 可复用 voxprofile 抽特征写缓存,REASONER 纯本仓库代码读缓存）。等 Principal 派发 Codex。
- 2026-06-04: **Task B 草稿已写** `docs/task_B_system1_qwen_orchestrator.md`（System 1=Qwen 文本编排器,叠 Task A 底座,GPU 轻只跑文本推理）。
  ⚠ 关键洞察:System0/1 共用 LR 头→证据全揭示必打平;**编排价值只在 预算{1,2,3,full} 下自适应选证据+效率+取证路径**,Task B 围此评测。依赖 Task A GREEN。
- 2026-06-04: **Task A 跑通 GREEN**(outputs/interp_gate_v1/),但 Orchestrator 判读发现**金句脆性**:50/50 可言说是在**饱和区(音频-音频 SV 代理,AUC≈0.99)**量的,换定义会变~91%,与论文 cross-modal Hard 72.53 不可比。
  硬结论 T2 +7.4%(0.837→0.911)站得住。**下一步=Task A.5 夯实金句,再上 Task B**。详见 voxprofile project-speaker-reasoner.md。
- 2026-06-04: **Task A.5 草稿已写** `docs/task_A5_verbalizability_vox1o.md`：换标准 **VoxCeleb1-O**(37611 trial,非饱和)+ 原始特征打分器(去 embedding 子空间泄漏)+ sanity 锚 full-emb EER≈1.07% + 可言说 X% 跨 3 度量敏感性。Trial 文件已核实可达(wav.scp/lmdb/utt2spk 齐)。
- 2026-06-04: **Task A.5 跑通**(outputs/verbalizability_vox1o/)。去饱和成功(命名 EER 18-24% / full 1.70% / 残差 5.43%),T2 canonical −5.5pp EER 站得住。
  ⚠ Orchestrator 更正头条:REPORT 的"80.2% AUC-excess 可言说"=度量假象;操作性 EER/minDCF/Cllr 一致说**命名弱(minDCF≈0.99≈随机)**,正式头条改"身份绝大部分不可言说"。收尾=AS-Norm 一致化(参考 sv 项目)对齐 1.07 + 报告全列 4 度量操作性领衔。详见 voxprofile project-speaker-reasoner.md。
- 阶梯: System 0(确定性固定策略,Task A 产出) → System 1(Qwen 文本编排,Task B) → System 2(音频编排,后续)。
- **发表计划**: ICASSP=底座+System0+System1(audio-blind,=Task A+B); TASLP=+System2(Task C)+全阶梯+全实验。
  锚点=底座金句(可言说性 X%+forensic 校准+可解释不掉点);System0 必留(承重+对照),非只做 System1。
  anti-spoofing(Part 2)不并入 TASLP,另开论文。详见 voxprofile project-speaker-reasoner.md「发表计划」。
