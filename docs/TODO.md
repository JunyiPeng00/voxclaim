# spkreasoner — TODO / 关键路径

> 单一行动清单。设计真相源 = `spktag/voxprofile/memory/project-speaker-reasoner.md`；本文件只列"要做什么"。
> 最后更新: 2026-06-04。规矩: 先做实验、不写文章(Principal 定)。

## ✅ 已封板 (DONE)
- [x] **底座 verbalizability 梯** (Vox1-O SV-full + AS-Norm K=10): S_T1 22.33 / S_T12(+LTF) 18.42 / S_full 1.165 / S_resid 4.586 (%)。头条=身份绝大部分不可言说。
- [x] **canonical pitch/F0**: T1=multitool 3 系统共识(Praat+CREPE+RMVPE); T2 F0=CREPE-lite contour(floor75)。勿用 probe_pitch 基础(R8)。
- [x] **SV backbone = WavLM-Base+MHFA** (不换更强 SV; 贡献≠accuracy)。
- [x] **env 统一 2.7.1 + .deps/asr**; Qwen3-ASR 装好(third_party + models/qwen3_asr + .deps/asr)。
- [x] A.5c rhythm = **RED**(弃); A.6 **LTF KEEP**(-0.66pp), LTAS marginal; 残差解释 R²=2.5%。

## 🔄 进行中 (IN PROGRESS)
- [ ] **编码器-probe 实验** (6 节点 19056912/910/911/895/894/893): 各开源音频 LLM 编码器+MHFA+SV 头 vs WavLM-MHFA 1.165%。**等回报 → Orchestrator 判 GREEN/YELLOW/RED**(机制结论"瓶颈在 speaker-invariant 编码器"→焊"别让 LLM 感知,只编排")。dispatch=docs/_codex_encoderprobe_dispatch.txt。

## ⭐ 下一个实验 (NEXT — top 档 make-or-break)
- [x] **B1 确定性核心 = DONE GREEN**(2026-06-05 Orchestrator 独立核实, worktree `spkreasoner-sys2`/branch `system2`, outputs/system2/):
      三层融合 EER **1.212%** / T3-alone **1.165%**(=full-emb sanity 靶) / verify_trace **100%** / Cllr 0.0837 / 3 demo trace。
      **融合系数 T1+T2+T3 = [-0.0016, 0.0755, 0.9838]**(Vox2 K10 校准)→ T1≈0/T2 0.075/**T3 0.984**=判别力几乎全在残差=verbalizability 写进权重=论文硬证据。
- [x] **B2 单次 Qwen3-Omni 解释 = DONE GREEN**(2026-06-05, Orchestrator 核实 report_b2.md): Qwen3-Omni 真跑(audio on, 0 回退) 3000/3000, **faithfulness 98.80%**; 唯一失败=`fabricated_exemplar_id`×36(**无**判决/数字杜撰, **无感知主张**→铁律守住); 5 hard demo(T1≈0 / T2 弱支持同人=**误导** / T3 −10~−11.5 定案 reject)=逐案可解释高光成。fix: exemplar ID 程序化填入→~100%。 **→ ICASSP 两贡献(C1 底座 + C2 reasoner)实验全齐。** dispatch=docs/_codex_b2_qwen3omni_dispatch.txt。
  - (历史 build 细节，已完成) 上一轮 codex 只 scaffold 没建 Omni 调用：
      `system2/b2.py` 只有 `run_b2_system0`(确定性 budget eval); `run.py` 无 omni 子命令; `metrics_b2_system0.json->llm_systems` 硬编码 "not_run";
      planner.py 那个 action 解析器是 TASLP agentic-loop 脚手架(ROUTE A 不用)。**故 B2 = 建 Omni runner + faithfulness scorer 再上 GPU 跑**,不是"直接跑"。
  - **新 dispatch(B2-only)已写** `docs/_codex_system2_b2omni_dispatch.txt`:复用 B1 产物(b1_traces_full.jsonl=v2 证据对象/b2_subset.jsonl 3000) →
      建 system2/b2_omni.py(复用 voxprofile `Qwen3Omni` 加载器=Qwen3OmniMoeThinker;扩 generate 收 enroll+test 双音频) → 采样 150-300(默认200,seed606060,过采 hard 同性别同口音 nontarget) →
      单次 Omni(audio ON,只叙述工具证据,铁律:不产值/不定 verdict/无感知主张) → faithfulness 3 判据(verdict==头 / 数字来自工具 / 无杜撰&无感知主张) + 3-5 hard demo。
  - **env 是上轮没碰的坑**:用 voxprofile `.deps/lalm_eval`(非 spkreasoner .deps/asr)+ 镜像 voxprofile/slurm/07_qwen3_omni_standalone_32shard.sbatch env;model=voxprofile/models/hf/Qwen/Qwen3-Omni-30B-A3B-Instruct;eager attn(flash-attn ROCm 坑)。
  - **保留 Qwen3-Omni(非文本)** = 与 TASLP 模型连续 + "听过的鉴定人"叙事;实质判决确定性,音频只给叙事。**agentic loop + System0/1/2 预算对照 → TASLP**。
  - 运行(Principal,GPU 节点): `cd spkreasoner && codex exec --dangerously-bypass-approvals-and-sandbox < docs/_codex_system2_b2omni_dispatch.txt`。
  - 关键产出 = **可解释高光**(难例 trace: T1/T2 一致但 T3 残差+范例判不同人 + faithfulness pass rate) → 决定能否上 Top-3%/6%。

## ⏳ 留到 camera-ready (DEFERRED)
- [ ] **K=10 → 对齐 SLT cohort 配置, 精确复现 1.07%** (字节级对齐 SLT, 去"1.165 vs 1.07"脚注)。
  - 现状 K=10 给 1.165%, **在 [1.07±0.10] fuse 内, 相对故事不变** → 实验期不动。
  - 精确解 = 对齐 voxprofile `config.sv_trials` 的 `max_sv_cohort_speakers`/`top_n`(**非"全音频"**; 全音频≈百万 utt, 为 0.1pp 不值)。
  - ⚠ 换 cohort = **全 5-scorer 梯重跑**(所有 scorer 同 cohort, 不能 K=10/full 混表) → 最后一次性做。
- [ ] **ICASSP 底座论文起草** (Methods + SV-full/AS-Norm 协议 + canonical pitch/F0 + verbalizability + forensic framing + 最终表; 数字已 final)。
- [ ] **related_work_positioning.md** 存档 (本轮 lit-review 产出: 贡献句 + 三近邻区分 + 7 领域 landmark + reviewer 堵点)。
- [x] ~~PhiNet (arXiv 2604.01590) 精读 + 精确划界~~ 已废(虚构 id): 最贴脸并行工作 = 真实 **ExPO (ma2025expo, IEEE SPL 2025)**; §related 划界已落地 (ExPO 仅音素可解释 vs 我们证残差扛 + LR 融合 + 预算 + faithfulness)。
- [ ] LTAS 去留终判(marginal; LTF 确定 KEEP)。

## 📄 发表计划 (locked v3)
- **ICASSP** = 底座(final) + System 2 reasoner + 编码器-probe 机制支撑 = method+resource。
- **TASLP** = 编排器全框架(System 0/1 对照 + System 2 + 预算曲线 + 跨语言 EN/ZH + forensic trace 人评 + 完整校准) = method。

## 🔮 未来 (FUTURE — 另开论文)
- [ ] **Part 2 anti-spoofing (EGAR)**: 见 memory project-antispoof-direction.md。不并入本线。
