# CODEX TASK B — spkreasoner System 1：Qwen 文本编排器（只编排，不感知/不定分）

你是挂在 LUMI SLURM 节点的 Executor。在 Task A 的底座上加一个 **Qwen 文本 LLM 编排器**，跑通并对照 System-0。
所有新代码/产物落在 `spkreasoner/`；voxprofile 一律只读。跑完回报结构化 REPORT。

================================================================================
## 0. CONTEXT（先全读）
- 设计真相源：`spktag/voxprofile/memory/project-speaker-reasoner.md`（三层证据 / LLM 只编排 / 两系统对照 / 阶梯 System0→1→2）。
- 本仓库：`spkreasoner/README.md` + `memory/MEMORY.md` + `docs/task_A_substrate_gate.md`（Task A 已建的底座，你直接复用其产物）。
- System-0 蓝本（固定策略）：voxprofile `src/reasoner/{rule_based,acverify,schema,verifier}.py`（`cross_check_set` 固定选 target+2 sibling；`protocol_decision`）。

## 1. 任务一句话
在 Task A 底座（三层证据 + per-tier 校准 LR + 确定性 LR 融合头 + System-0）之上，加一个 **Qwen 文本编排器**：
它**只读结构化证据、不输入音频**，自适应决定**揭示哪些证据 / 何时停**，再写 forensic trace；
**判决与校准分数仍由确定性 LR 头**给（不由 LLM）。核心对照 = **预算约束下 自适应揭示(System 1) vs 固定揭示(System 0)**。

## ⚠ 关键设计洞察（决定本任务怎么做才有意义）
System 0 与 System 1 **共用同一个 LR 决策头**；证据**全揭示**时两者答案恒等。
→ 编排的价值只在 **(a) 预算约束下选对证据子集 (b) 用更少 tool 调用达到同等正确 (c) 可解释的取证路径**。
本任务**必须在多预算 {1,2,3,full} 下评测**，且报效率与升级行为，**不要只比 full-evidence 准确率**（那必然打平）。

================================================================================
## 2. ENVIRONMENT
```bash
cd /pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner
source env.sh && singularity shell $SIF && source env.sh
python3 scripts/check_missing.py   # Qwen 推理可能需 vllm/transformers/accelerate；缺的写进 requirements-extra.txt
bash setup_deps.sh
```
- **本任务 GPU 很轻**：无音频处理（复用 Task A 的 `outputs/cache/` 证据），只需 Qwen **文本**推理。
- Qwen 模型：先查 voxprofile `models/` 里本地可用的 Qwen3 instruct（**文本**，非 audio）。
  优先用较小的（如 Qwen3-8B/4B-Instruct）跑 3000×若干步循环；不够再上 32B。可用 vLLM 或 transformers 起服务，temp=0。

## 3. DEPENDENCY（必须先满足）
- **Task A 已 GREEN** 且其产物在 `spkreasoner/outputs/`：per-trial 三层证据、per-tier 校准 LR、LR 融合头、System-0 判决、calibration 参数。
- 若 Task A 未跑/未 GREEN → 停下回报，不要在此重建底座。

## 4. DO-NOT-TOUCH / 边界
- voxprofile 全只读（同 Task A）。新代码 `spkreasoner/src/spkreasoner/`，产物 `spkreasoner/outputs/system1/`。
- **REASONER/编排器是纯 spkreasoner 新代码，不 import voxprofile**（可读 Task A 缓存）。
- **音频绝不进 LLM**；**LLM 不产出 trace 里的属性值**（值来自 Task A 工具）；**LLM 不产出校准分数**（走确定性头）。违反即失败。

## 5. STEP-0 GATE（任一不过停下回报）
1. env OK（同 Task A STEP-0 1）。
2. Task A 产物齐：能读到 per-trial 三层证据 + LR 头 + calibration + System-0 判决。
3. Qwen 文本模型能 load 且对一个测试 prompt 输出可解析的结构化 tool-call（参考 voxprofile `agent.py::parse_tool_calls` 的解析风格，但这是新代码）。
   3 项过才进 §6。

================================================================================
## 6. TASK
### 6a. 工具揭示接口（确定性 evidence provider，LLM 永不见音频）
把 Task A 的 per-trial 三层证据包成"按需揭示"的工具集：`reveal(tier_or_probe)` → 返回该条证据
`{tier, name, value/summary, conf, per_tier_LR, provenance}`。工具菜单 = T1 各 trait + T2(voice_quality_25 / f0_dynamics) + T3(residual_compat + nearest_exemplar)。
**执行是确定性查表**（读 Task A 缓存），不算音频、不调 LLM。

### 6b. QwenTextPlanner（agentic 编排循环）
- 输入给 Qwen：claim（验证问题 + 候选卡**声明的** trait 值，纯文本）+ 已揭示证据(结构化) + 工具菜单 + 剩余预算。**不含音频、不含答案。**
- 每步 Qwen 输出：一个 `reveal(...)` 工具调用 或 `STOP`。temp=0、schema 约束、malformed 重试一次（仿 agent.py 的 repair）。
- 循环至 STOP 或预算耗尽。记录**取证路径**（揭示顺序）。
- 提供两种 explanation 配置以便消融：(i) Qwen 写 forensic trace 措辞；(ii) 模板化 trace（LLM 纯调度）。默认 (i)，但都产出。

### 6c. 判决 = 共享确定性 LR 头（不是 LLM）
- 对**已揭示**证据子集跑 Task A 的 LR 融合头 → 校准分数 + 判决。LLM 在 trace 里可陈述判决，但**官方判决取自头**。

### 6d. Faithfulness 验证器（扩 verify_trace 风格）
检查：①LLM 陈述判决 == LR 头判决；②trace 里每个属性值都来自揭示工具（无 LLM 杜撰）；③解释只引用已揭示证据。报通过率。

### 6e. 对照harness — 多预算 自适应 vs 固定
对 3000 test triplet（CF + Hard），在预算 B∈{1,2,3,full} 下各跑：
- **System 1（自适应）**：Qwen 选要揭示的 B 条证据。
- **System 0（固定）**：voxprofile `cross_check_set` 风格固定选 B 条（target+siblings；Hard 用固定集）。
- 两者都用**同一 LR 头**对所揭示子集判决。

================================================================================
## 7. METRICS（写 `outputs/system1/metrics.json` + `report.md`）
- **预算曲线**：每个 B 下 CF/Hard accuracy，自适应 vs 固定（重点看 B=1,2 小预算自适应是否占优）。
- **效率**：达到"正确且置信"判决所需平均 tool 数（自适应 vs 固定）。
- **升级行为**：Hard（粗 trait 塌缩）trial 上，自适应是否比 easy-CF 更多揭示 T2/T3（取证路径统计）。
- **Cllr**：各预算下 自适应 vs 固定。
- **Faithfulness 通过率**；**explanation 消融**：LLM 措辞 vs 模板对最终判决/Cllr 无影响（应一致，验证"只编排不定分"）。
- **3 个 demo 取证路径**：Hard case，展示 Qwen 如何 T1 不决→升级 T2/T3→指出承担判别层→残差最近范例。

## 8. REPORT（用此结构）
- STATUS: GREEN/YELLOW/RED + 一句话（System 1 是否在小预算/效率/可解释上胜过 System 0）。
- 环境：节点、$SIF、用的 Qwen 模型与服务方式、缺包安装、Task A 产物核实。
- 预算曲线表（CF/Hard，自适应 vs 固定，B=1/2/3/full）+ 效率表 + Cllr 表 + 升级行为统计 + faithfulness 通过率 + explanation 消融。
- 3 个 demo 取证路径。
- 产物清单（`outputs/system1/`）+ 偏离处。
- 判定：System 1 是否成立 → 是否推进 System 2（音频编排器）/ 是否值得 LoRA-SFT 教编排。

## 9. GATE 判据（给 Orchestrator）
GREEN = 小预算(B=1,2)下自适应揭示 accuracy 明显 > 固定，**或**同等 accuracy 用更少 tool；且 faithfulness 高、升级行为合理、
explanation 消融证明 LLM 不影响判分 → System 1 成立，可上 System 2 / 考虑 SFT。
YELLOW = 仅效率或仅可解释占优、accuracy 打平 → 仍可作为"可解释取证路径"卖点，回报由 Principal 定调。
RED = 自适应不优于固定 且 取证路径无意义 → 文本编排增益不足，重审（是否需音频编排 System 2 才有增益，或换更强 Qwen/加 SFT）。
