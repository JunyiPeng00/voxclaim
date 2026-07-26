# Offline reference verification ledger

Scope: bounded offline verification of every entry in `paper/icassp/refs.bib`.
The only evidence consulted was the five paths named in the dispatch. The
current `refs.bib` value was never treated as evidence for itself. A
matching-key comparison means that the named field and value agree literally
with the same key in `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner/paper/icassp/refs.bib`.

Status vocabulary:

- `VERIFIED_OFFLINE`: the value is established by bounded local evidence.
- `NOT_APPLICABLE`: the locally verified venue is an arXiv preprint, so
  conventional proceedings/journal page numbers do not apply.
- `OFFLINE_UNRESOLVED`: bounded local evidence does not establish the exact
  value (including an absent DOI). No value was guessed.

## STEP-0 and coverage

- BibTeX entries: 33; unique BibTeX keys: 33; duplicate keys: none.
- Manuscript citation occurrences: 40; unique manuscript citation keys: 28.
- Unresolved manuscript citation keys: none.
- Uncited bibliography keys: `chu2024qwen2audio`,
  `chung2018voxceleb2`, `tang2024salmonn`, `wang2023wespeaker`,
  `xiong2025thinkingwithsound`.
- Ledger rows below: 33, one per bibliography key.

## Verification ledger

| Key | Cited? | Entry type | Venue status | Pages status | DOI status | Exact local evidence | Action | Final status |
|---|---:|---|---|---|---|---|---|---|
| `snyder2018x` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`5329--5333`) | OFFLINE_UNRESOLVED (absent) | Matching key in `/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner/paper/icassp/refs.bib` agrees on `booktitle` and `pages`; neither bounded comparison source supplies a DOI. | None. | OFFLINE_UNRESOLVED |
| `desplanques2020ecapa` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`3830--3834`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `chen2022wavlm` | yes | article | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`1505--1518`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `journal` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `peng2023attention` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`555--562`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `nagrani2017voxceleb` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`2616--2620`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `chung2018voxceleb2` | no | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`1086--1090`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `wang2023wespeaker` | no | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`1--5`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `brummer2006application` | yes | article | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`230--275`) | VERIFIED_OFFLINE (`10.1016/j.csl.2005.08.001`) | Matching sibling-worktree key agrees literally on `journal`, `pages`, and `doi`. | None. | VERIFIED_OFFLINE |
| `matejka2017asnorm` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`1567--1571`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `gonzalez2007forensic` | yes | article | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`2104--2115`) | VERIFIED_OFFLINE (`10.1109/TASL.2007.902747`) | Matching sibling-worktree key agrees literally on `journal`, `pages`, and `doi`. | None. | VERIFIED_OFFLINE |
| `dejonglendle2022` | yes | incollection | OFFLINE_UNRESOLVED (book title verified; exact publisher not established) | OFFLINE_UNRESOLVED (first page `257` verified; end page `304` not established in permitted PDF pages) | OFFLINE_UNRESOLVED (`_9`/`_99` conflict) | `paper/de Jong-Lendle (2022) - speaker identification.pdf`, chapter first page (printed p. 257), prints the literal URL `https://doi.org/10.1007/978-3-030-84330-4_9`. In conflict, `paper/related_work_positioning.md` lines 84–85 and 144 print `10.1007/978-3-030-84330-4_99` and claim prior verification. Bounded offline evidence does not resolve the DOI. | Restored the pre-task `_99` solely to undo task 002's unsupported `_99`-to-`_9` change; retained it pending authoritative verification without asserting that `_99` is correct. No venue/page edit. | OFFLINE_UNRESOLVED |
| `ma2025expo` | yes | article | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`731--735`) | VERIFIED_OFFLINE (`10.1109/LSP.2025.3530850`) | Matching sibling-worktree key agrees literally on `journal`, `pages`, and `doi`; `paper/related_work_positioning.md` lines 55–56 and 139 independently identify IEEE SPL 2025 and the same DOI. | None. | VERIFIED_OFFLINE |
| `phinet2026` | yes | article | VERIFIED_OFFLINE | OFFLINE_UNRESOLVED (absent) | OFFLINE_UNRESOLVED (absent) | `paper/related_work_positioning.md` lines 55, 131–132, and 140 identify the key, IEEE TASLP 2026, and arXiv 2604.01590, but give no pages or DOI. | None. | OFFLINE_UNRESOLVED |
| `williams2019speaker` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`3945--3949`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `feng2025voxprofile` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on the arXiv-preprint venue; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `burkhardt2023agegender` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on the arXiv-preprint venue; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `ren2025allmsv` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on arXiv 2509.19755; `paper/related_work_positioning.md` line 141 also identifies that key/identifier. No bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `tan2026speakerllm` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on arXiv 2605.15044; `paper/related_work_positioning.md` lines 57 and 141 independently identify it. No bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `anon2026speakeraware` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on arXiv 2603.10827; `paper/related_work_positioning.md` lines 58 and 141 independently identify it. No bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `audiomaestro2025` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | `paper/related_work_positioning.md` lines 58 and 141 identify Audio-Maestro with arXiv 2510.11454; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `speakersleuth2026` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | `paper/related_work_positioning.md` lines 58 and 141 identify SpeakerSleuth with arXiv 2601.04029; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `xiong2025thinkingwithsound` | no | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on the arXiv-preprint venue; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `tang2024salmonn` | no | inproceedings | VERIFIED_OFFLINE | OFFLINE_UNRESOLVED (absent) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on ICLR and the arXiv note, but neither source establishes pages or DOI. | None. | OFFLINE_UNRESOLVED |
| `chu2024qwen2audio` | no | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on the arXiv-preprint venue; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `qwenteam2025qwen3omni` | yes | article | VERIFIED_OFFLINE (arXiv preprint) | NOT_APPLICABLE | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on the arXiv-preprint venue; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `lightman2024lets` | yes | inproceedings | VERIFIED_OFFLINE | OFFLINE_UNRESOLVED (absent) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on ICLR and the arXiv note, but neither source establishes pages or DOI. | None. | OFFLINE_UNRESOLVED |
| `kim2018crepe` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`161--165`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `wei2023rmvpe` | yes | inproceedings | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`5421--5425`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `booktitle` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `boersma2001praat` | yes | article | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`341--345`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `journal` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `teixeira2013vocal` | yes | article | VERIFIED_OFFLINE | VERIFIED_OFFLINE (`1112--1122`) | OFFLINE_UNRESOLVED (absent) | Matching sibling-worktree key agrees on `journal` and `pages`; no bounded DOI evidence. | None. | OFFLINE_UNRESOLVED |
| `peng2026speakercard` | yes | article | OFFLINE_UNRESOLVED | OFFLINE_UNRESOLVED (absent) | OFFLINE_UNRESOLVED (absent) | No matching sibling key and no metadata for this key in the other bounded local sources. The current entry/comment is not self-evidence. | None. | OFFLINE_UNRESOLVED |
| `nolan2005formant` | yes | article | OFFLINE_UNRESOLVED | OFFLINE_UNRESOLVED | OFFLINE_UNRESOLVED | No matching sibling key and no exact venue/pages/DOI metadata for this work in the other bounded local sources. The current entry/comment is not self-evidence. | None. | OFFLINE_UNRESOLVED |
| `gold2011practices` | yes | article | OFFLINE_UNRESOLVED | OFFLINE_UNRESOLVED | OFFLINE_UNRESOLVED | `paper/related_work_positioning.md` line 145 names Gold & French (2011) only as a chapter sub-reference and explicitly says to verify full references/DOIs later; it does not establish the current venue/pages/DOI. No matching sibling key. | None. | OFFLINE_UNRESOLVED |

## Unresolved items requiring later authorization

There are 30 `OFFLINE_UNRESOLVED` entries and 3 fully
`VERIFIED_OFFLINE` entries. The DOI-status correction for
`dejonglendle2022` does not change those final-entry counts because that entry
was already `OFFLINE_UNRESOLVED` for its exact publisher and end page. If the
Principal wants these remaining fields resolved, they require a later
Principal-authorized online verification pass. No online lookup was performed
here.

- Missing/unverified DOI (30): `snyder2018x`, `desplanques2020ecapa`,
  `chen2022wavlm`, `peng2023attention`, `nagrani2017voxceleb`,
  `chung2018voxceleb2`, `wang2023wespeaker`, `matejka2017asnorm`,
  `dejonglendle2022`, `phinet2026`, `williams2019speaker`, `feng2025voxprofile`,
  `burkhardt2023agegender`, `ren2025allmsv`, `tan2026speakerllm`,
  `anon2026speakeraware`, `audiomaestro2025`, `speakersleuth2026`,
  `xiong2025thinkingwithsound`, `tang2024salmonn`,
  `chu2024qwen2audio`, `qwenteam2025qwen3omni`,
  `lightman2024lets`, `kim2018crepe`, `wei2023rmvpe`,
  `boersma2001praat`, `teixeira2013vocal`, `peng2026speakercard`,
  `nolan2005formant`, `gold2011practices`.
- Unverified pages: `dejonglendle2022` (end page only),
  `phinet2026`, `tang2024salmonn`, `lightman2024lets`,
  `peng2026speakercard`, `nolan2005formant`, `gold2011practices`.
  The ten locally verified arXiv-only entries are explicitly
  `NOT_APPLICABLE`, not unresolved, for conventional pages.
- Unverified venue details: `dejonglendle2022` (exact publisher only),
  `peng2026speakercard`, `nolan2005formant`, `gold2011practices`.

## BibTeX changes made

| Key | Field | Before | After | Exact evidence |
|---|---|---|---|---|
| `dejonglendle2022` | `doi` | `10.1007/978-3-030-84330-4_9` | `10.1007/978-3-030-84330-4_99` | The PDF chapter first page prints the DOI URL ending `_9`, while `paper/related_work_positioning.md` lines 84–85 and 144 print `_99` and claim prior verification. `_99` was restored solely to undo task 002's unsupported change and is retained pending authoritative verification, not asserted correct. |

The adjacent verified-DOI comment was replaced with a neutral statement that
the `_9`/`_99` conflict is unresolved and the pre-task `_99` is retained
pending authoritative verification. No other bibliography field was changed
by this correction.
