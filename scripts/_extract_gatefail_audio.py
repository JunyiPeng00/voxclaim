from __future__ import annotations
import io, json, glob, re
from pathlib import Path
import numpy as np
import lmdb, soundfile as sf

ROOT = Path("/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner")
BK = ROOT / "outputs/system2/orch_shards/backup_20260605_204657_sample400_gatefail"
OUT = ROOT / "outputs/system2/audio_for_listening"
OUT.mkdir(parents=True, exist_ok=True)
VOX1_LMDB = Path("/scratch/project_465002316/junyi/spktag/dataset/lmdb/wespeaker_vox1.lmdb")
VOX1O_ROOT = Path("/scratch/project_465002316/junyi/sv/CSL2026/wespeaker_hubert/examples/voxceleb/v5_prune_and_pack/data/vox1")

wav_scp: dict[str, str] = {}
scp = VOX1O_ROOT / "wav.scp"
if scp.exists():
    for line in scp.open("r", encoding="utf-8"):
        line = line.rstrip("\n")
        if line:
            k, v = line.split(maxsplit=1)
            wav_scp[k] = v

env = lmdb.open(str(VOX1_LMDB), readonly=True, lock=False, readahead=False, max_readers=8)

def key_candidates(utt: str) -> list[str]:
    base = utt[:-4] if utt.endswith(".wav") else utt
    out: list[str] = []
    for k in [wav_scp.get(utt, ""), utt, base, f"voxceleb1/{utt}", f"voxceleb1/{base}"]:
        if k and k not in out:
            out.append(k)
    return out

def load_wav(utt: str):
    with env.begin() as txn:
        for k in key_candidates(utt):
            data = txn.get(k.encode("utf-8"))
            if data is None:
                continue
            audio, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
            return audio.mean(axis=1).astype(np.float32), int(sr)
    return None, None

def san(u: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", u).strip("_")

s2 = sorted(glob.glob(str(BK / "*system2*")))[0]
s1 = sorted(glob.glob(str(BK / "*system1*")))[0]
S1 = {}
for l in open(s1):
    d = json.loads(l); S1[d.get("trial_id")] = d
rows = [json.loads(l) for l in open(s2)]

md = ["# System2 (audio-on) — 14 gate-fail trials: audio files + FULL LLM output", ""]
manifest = []
for i, d in enumerate(rows):
    tid = d.get("trial_id"); lab = "SAME" if d.get("label") == 1 else "DIFF"
    enroll, test = d.get("enroll"), d.get("test")
    n = d.get("narration", {}) or {}
    s1n = (S1.get(tid, {}).get("narration", {}) or {})
    saved = {}
    for role, utt in [("enroll", enroll), ("test", test)]:
        y, sr = load_wav(utt)
        if y is None:
            saved[role] = f"NOT_FOUND: {utt}"; continue
        fn = OUT / f"trial{tid}_{lab}_{role}_{san(utt)}.wav"
        sf.write(str(fn), y, sr)
        saved[role] = f"{fn.name}  ({len(y)/sr:.1f}s)"
    md += [
        f"## [{i}] trial {tid} — {lab} — verdict={d.get('verdict')}  fused_log_lr={d.get('fused_log_lr'):.3f}",
        f"- enroll: `{enroll}`  -> `{saved.get('enroll')}`",
        f"- test:   `{test}`  -> `{saved.get('test')}`",
        "",
        "**S2 planner_note (audio-on, the suspect free text):**",
        "> " + (n.get("planner_note", "") or "").replace("\n", " "),
        "",
        "**S2 final report (numbers/exemplars are templated = real):**",
        "> " + (n.get("report", "") or "").replace("\n", " "),
        "",
        "**S1 planner_note (audio-off, SAME trial, for contrast):**",
        "> " + (s1n.get("planner_note", "") or "").replace("\n", " "),
        "", "---", "",
    ]
    manifest.append({"i": i, "trial": tid, "label": lab, "enroll": enroll, "test": test, "saved": saved})

(OUT / "llm_outputs_full.md").write_text("\n".join(md), encoding="utf-8")
json.dump(manifest, open(OUT / "manifest.json", "w"), indent=1)
print("WROTE", OUT)
n_wav = len(list(OUT.glob("*.wav")))
print(f"{n_wav} wav files")
for f in sorted(OUT.glob("*.wav")):
    print(" ", f.name)
