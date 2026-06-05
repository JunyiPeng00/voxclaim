# SESSION HANDOFF — spkreasoner / System 2「Speaker Reasoner」(ICASSP)

> 直接把本文件贴给下一个 session 作接手 prompt。**重点 = System 2 构建**。最后更新: 2026-06-05。
> 遵循 `/scratch/project_465002316/junyi/RESEARCH_SESSION_METHODOLOGY.md`（三层角色 / gate-driven / 磁盘核实优先于记忆）。

---

## 你的角色
你是 **Orchestrator**。Principal=用户（jypeng00：跑 SLURM、挂 codex 到节点、定方向）；Executors=codex（挂节点、执行自包含 dispatch、回报 REPORT）。
**你不亲自烧算力**，只判读结果（GREEN/YELLOW/RED）、起草 codex dispatch、维护 memory、守关键路径。

## 第一动作（务必先做）
1. **读全这三处**（单一真相源）：
   - `spktag/voxprofile/memory/project-speaker-reasoner.md`（**设计真相源**：三层证据、System 2 spec+ROUTE A override、发表计划 v3、R7/R8 根因、canonical pitch/F0）。
   - 本仓库 `memory/MEMORY.md`（独立性/环境/canonical pitch）+ `docs/TODO.md`（**单一行动清单**：已封板 / 在飞 / 下一个）。
   - 本仓库 `paper/related_work_positioning.md`（贡献定位+近邻区分+reviewer 堵点）。
2. **磁盘核实**：`squeue -u pengjuny`、`ls spkreasoner-sys2/outputs/system2/`、读 report.md。本 handoff 可能过时。

## 项目一句话
**spkreasoner = 可解释 Speaker Reasoner**（Part 1，独立仓库 `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner`，只读 voxprofile）。
把说话人验证做成**逐层校准 LR 比对 → forensic trace 指出哪层（常是残差）定的案**，焊接 verbalizability 头条。论文 = ICASSP。

## 发表计划（locked v3）
- **ICASSP** = verbalizability 底座（已 final）+ **System 2「Speaker Reasoner」(ROUTE A)** + 编码器-probe 机制支撑 = method+resource。
- **TASLP** = 编排器全框架（System 0/1/2 预算对照 + agentic loop + 跨语言 EN/ZH + forensic trace 人评 + 完整校准）= method。
- anti-spoofing（Part 2/EGAR）**不并入**，另开论文（见 voxprofile `project-antispoof-direction.md`）。

---

## 当前真实状态（2026-06-05 核实）

### 底座（C1，已 final，封板）
- Vox1-O SV-full + AS-Norm K=10 最终梯：**S_T1 22.33% / S_T12(+LTF) 18.42% / S_full 1.165% / S_resid 4.586%（EER）**。
- 头条：**身份绝大部分不可言说**——命名+音素学操作点近随机（minDCF≈0.99/Cllr≈0.57），残差扛验证；已排除 pitch artifact（R8 三系统共识 pitch），加 LTF/LTAS 只 <1pp、只解释残差 R²=2.5%。
- A.5c rhythm=RED(弃)；A.6 LTF KEEP(-0.66pp)，LTAS marginal。

### System 2（C2，**当前焦点**）— ROUTE A 已锁
> **ROUTE A**（见 dispatch 顶部 + spec override）：System 2 = **确定性验证-reasoner 核心 + 每 trial 1 次 Qwen3-Omni 解释调用**（audio ON，**只把工具证据叙述成 forensic 报告**）。**agentic reveal/cross-examine loop + System 0/1/2 预算对照 → 全部 DEFER 到 TASLP，本轮不建。** 保 Qwen3-Omni（非文本）= 与 TASLP 模型连续（同模型 audio-off=System1/on=System2 留 TASLP）+「听过的鉴定人」叙事；实质判决确定性，音频只给叙事不给决策。

- **B1（确定性核心）= DONE GREEN**（在 worktree `spkreasoner-sys2` 分支 `system2`）：
  - 三层融合 EER **1.212%**（≈底座 1.165）、verify_trace faithfulness **100%**、3 个 demo hard trace、Cllr 0.0837。
  - **融合系数 T1≈0 / T2 0.075 / T3 0.984**（Vox2 539k trial 校准）→ **决策几乎全在残差，verbalizability 写进了权重**（论文可用的硬证据）。
  - 产物：`spkreasoner-sys2/outputs/system2/{metrics.json,report.md,b1_*,calibration/}`。
- **B2（ROUTE A 单次 Qwen3-Omni 解释）= 待跑**（下一个 session 的头号任务）：
  - 在 150–300 个 hard trial（同性别/同口音不同人，seed 固定）上跑 1 次 Qwen3-Omni（audio ON）写 forensic trace；
    报 **faithfulness pass rate**（①LLM 判决==融合头判决 ②引用的数都来自工具 ③**无杜撰值、无"听起来像"这类感知主张**，违者 fail）+ 3–5 个 demo trace（可解释高光图）。
  - 需 Qwen3-Omni-30B-A3B（voxprofile `qwen3_omni_standalone` 加载器，deps 在 voxprofile `.deps/lalm_eval`，**非** spkreasoner `.deps/asr`）+ GPU。
  - dispatch 已写：`docs/_codex_system2_dispatch.txt`（ROUTE A 版）。运行：
    `cd spkreasoner && codex exec --dangerously-bypass-approvals-and-sandbox < docs/_codex_system2_dispatch.txt`（codex 自建 worktree）。

### 在飞 / 等回报
- **编码器-probe 实验**：6 节点 `19056912/19056910/19056911/19056895/19056894/19056893`（standard-g，**仍在跑**）。
  目的=各开源音频 LLM 编码器+MHFA+SV 头 vs WavLM-MHFA 1.165%，机制证"瓶颈在 speaker-invariant 编码器"→焊"别让 LLM 感知，只编排/解释"。回报时 Orchestrator 判 GREEN/YELLOW/RED。dispatch=`docs/_codex_encoderprobe_dispatch.txt`。

---

## DO-NOT-TOUCH / 铁律
- **铁律（验证版）**：感知→确定性比对器工具；决策+校准分数→校准 LR 融合头；**解释→Qwen3-Omni（audio ON 但只叙述工具证据，绝不产值/不定分/不做感知主张）**。"听得见，但不靠耳朵定案。"违反即失败。
- **canonical pitch/F0**（R8，勿退回坏 pitch）：T1=multitool 三系统共识(Praat+CREPE+RMVPE, median_of_valid_tool_medians, floor75/ceil500)；T2 F0=CREPE-lite contour(floor75)。勿用 probe_pitch 基础（74% very_high 退化）。
- **env 统一 2.7.1 + `.deps/asr`**（qwen_asr+parselmouth+loralib）；**勿用 `.deps/reasoner`**（numpy 冲突坏 torch）；勿用 2.6.0。
- **voxprofile + sv/CSL2026 一律只读**；新代码/产物落 spkreasoner（System 2 在 worktree `spkreasoner-sys2`）。
- **SV backbone 不换**（WavLM-Base+MHFA，1.165%）；贡献≠accuracy（三层融合不超 dual-encoder，贡献在可解释+校准+可验证）。

## HOLD / 已知问题
- **git 卫生**：主 repo `spkreasoner` **从未 commit** → worktree 文件未被跟踪、outputs gitignore。**建议先给主 repo 做一次 commit（至少 src/）**，否则 worktree 代码 merge 不回、易丢。
- **K=10 vs 论文 1.07%**：K=10 给 1.165%，在 [1.07±0.10] fuse 内，相对故事不变；**精确对齐 SLT cohort 配置留 camera-ready**（换 cohort=全 5-scorer 梯重跑，最后一次性做）。
- **LTAS 去留**：marginal，LTF 确定 KEEP；终判可留到写作期。
- **ExPO（ma2025expo, IEEE SPL 2025）**：最贴脸的并行工作（音素可解释 SV），需精读+精确划界。⚠ 原写的"PhiNet（arXiv 2604.01590）"=**虚构幻觉 id，已全仓清除**换 ExPO；其余 arXiv id/DOI 起草时一律 IRON RULE 重核。

## 下一步（open，按 TODO）
1. **派发 B2（ROUTE A 单次 Qwen3-Omni 解释）** → 判 faithfulness + demo trace 质量（决定 ICASSP 可解释高光能否立 → Top-3%/6%）。
2. **编码器-probe 回报** → 判 GREEN/YELLOW/RED（机制支撑）。
3. （Principal 定"先做实验不写文章"）实验齐后再起草 ICASSP 底座论文（数字已 final）。

## 一句话
底座封板（身份绝大部分不可言说，融合权重 T3 0.984 是硬证据）；System 2 走 **ROUTE A**（确定性核心 DONE GREEN 1.212%/faithful 100%，**剩 B2 单次 Qwen3-Omni 解释待跑**）；编码器-probe 在飞。接手先读三处 memory + squeue 核实，**头号任务 = 跑 B2 并判 faithfulness/可解释高光**。
