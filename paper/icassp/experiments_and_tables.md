# ICASSP — 实验清单 + 表格规划 (Speaker Reasoner)

> 配合 `speaker_reasoner.tex`。标 ✅=已有最终数 / 🔴=待跑 / 🟡=在飞。数字真相源在 voxprofile memory + spkreasoner outputs。

## 一、论文需要的表/图（5 个）

| # | 表/图 | 内容 | 状态 | 数据源 |
|---|---|---|---|---|
| **T1** | Tab.1 **Verbalizability budget** | 5 行(T1 / T2 / T1+T2 / Residual / Full) × EER/minDCF/Cllr/AUC + 文中报 3 个可言说比值(1−Cllr 44% / EER缩减 63% / AUC 79%,标分歧) | ✅ | `outputs/verbalizability_vox1o_ltf_ltas/metrics_full_ladder.json` |
| **T2** | Tab.2 **Forensic due-diligence**(可紧凑/可并入文字) | (a) pitch artifact: 单工具 vs 3 系统共识→very_high 占比 74%→24%,T1 仍近随机; (b) 音素特征消融 on T1+T2: +rhythm(RED,−害)/+LTF(−0.66pp)/+LTAS(marginal)/残差解释 R²=2.5% | ✅ | A.5c(rhythm)+A.6(LTF/LTAS,R²)+R8(pitch 分布) |
| **T3** | Tab.3 **Speaker Reasoner** | 行: compare_T1/T2/T3 各自 LR + 3 层融合 + Full(参照); 列 EER/Cllr。+ 融合权重 [T1 −0.00, T2 0.08, **T3 0.98**] + verify_trace faithfulness 100% + **B2 Omni faithfulness pass rate** | B1 ✅ / **B2 🔴** | B1 `outputs/system2/metrics_b1.json`; B2 待跑 |
| **T4** | Tab.4 **Encoder probe** | 行: 各开源音频 LLM 编码器(Qwen2-Audio/AF3/MiMo/Kimi/Qwen3-Omni)+ WavLM-Base 参照, +MHFA+SV 头; 列 Vox1-O EER(冻结 lower-bound + MHFA-trained) | 🟡 在飞 | encoder-probe(6 节点) |
| **F1** | Fig.1 **Example forensic trace** | 难例(同性别同口音不同人): T1/T2 弱-same, T3 残差低+最近范例=不同人→fuse 强-different | 确定性 ✅ / Omni 版 🔴 | B1 demo + B2 待跑 |
| (可选) | Fig.2 **fusion weights/budget bar** | 柱状: named vs residual 判别力, 或 [T1/T2/T3]=[0,0.08,0.98] 权重图(头条视觉) | ✅(数据有) | T3 fusion |

## 二、实验状态

### ✅ 已完成(最终数,可直接写)
- **E1 Verbalizability 梯**(→T1): S_T1 22.33 / S_T2 25.38 / S_T12(+LTF) 18.42 / S_resid 4.59 / S_full 1.16 (EER%)。
- **E2 Forensic due-diligence**(→T2): pitch artifact 排除 + rhythm RED + LTF KEEP + LTAS marginal + 残差 R² 2.5%。
- **E3 Reasoner B1**(→T3,F1): 3 层融合 1.21% / Cllr 0.084 / 权重 T3=0.98 / verify 100% / 3 demo trace。

### 🔴 待跑(决定论文完整性)
- **E4 = B2 Qwen3-Omni forensic 解释**(→ 填 T3 的 Omni faithfulness + F1 的 Omni 版)。**唯一阻塞 ICASSP 完整性的实验 = 头号任务**。
  dispatch `docs/_codex_system2_b2omni_dispatch.txt`(GPU 节点)。产出: 150–300 hard trial 的 faithfulness pass rate + 3–5 demo。
- **E5 = Encoder probe**(→T4)🟡 在飞: 等回报判 GREEN/YELLOW/RED。**强支撑但非阻塞**——没它论文仍立在 T1+T3。

### ⏳ camera-ready / TASLP(本轮不做)
- K=10 → 对齐 SLT cohort 精确 1.07%(换 cohort=T1/T3 全重跑,最后一次)。
- TASLP: System 0/1/2 预算对照 + agentic loop + 跨语言 EN/ZH + forensic trace 人评 + 完整校准。

## 三、ICASSP 完整性判据(什么时候"实验齐了")
- **必需**: T1(✅) + T3 含 B2(🔴) + F1(B2 版🔴) → **只差 B2**。
- **强化**: T2(✅,reviewer-proof 头条) + T4(🟡 encoder-probe,机制支撑)。
- **结论**: 跑完 **B2** = ICASSP 实验主体齐;encoder-probe 回来再补 T4。其余 camera-ready/TASLP。

## 四、写作侧待办(非实验)
- [ ] B2 数出来后填 `speaker_reasoner.tex` 的两处 `[TBD: B2]` + F1 Omni 版。
- [ ] encoder-probe 回来填 `[TBD: encoder-probe]` + 加 Tab.4。
- [x] ~~PhiNet(2604.01590)~~ 已废(虚构 id):最近邻确定为真实的 **ExPO (ma2025expo, IEEE SPL 2025)**;§related 划界已写定(ExPO 仅音素可解释;我们证残差扛判别 + LR 融合 + verbalizability 预算 + faithfulness + 残差范例)。
- [ ] refs.bib 全条 DOI/arXiv id 核验(IRON RULE)。
- [ ] 作者块/affiliation 填实;字数压到 spconf 4 页。
