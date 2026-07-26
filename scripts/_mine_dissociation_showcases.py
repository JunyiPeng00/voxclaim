from __future__ import annotations
import json

SRC = "/pfs/lustrep1/scratch/project_465002316/junyi/spkreasoner/outputs/system2/dissociation_full/dissociation_all.jsonl"

tierA = []  # system2, content GROUNDED, DIFF false-same-voice, not same-video  (the killer)
tierB = []  # system2, content GROUNDED, identity fabricated, DIFF, not same-video

with open(SRC) as f:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("arm") != "system2_audio_on":
            continue
        if d.get("content_verdict") != "GROUNDED":
            continue
        if d.get("same_video"):
            continue
        if d.get("label_name") != "DIFF":
            continue
        rec = {
            "trial_id": d.get("trial_id"),
            "trial_type": d.get("trial_type"),
            "enroll_utt": d.get("enroll_utt"),
            "test_utt": d.get("test_utt"),
            "rationale": d.get("rationale", ""),
            "content_claims": d.get("content_claims", []),
            "identity_claims": d.get("identity_claims", []),
            "diff_false_same_voice": d.get("diff_false_same_voice"),
            "transcripts": d.get("transcripts", {}),
            "evidence_decision": (d.get("evidence", {}) or {}).get("decision", {}),
        }
        if d.get("diff_false_same_voice") and len(tierA) < 12:
            tierA.append(rec)
        elif d.get("identity_claim_flag") and len(tierB) < 12:
            tierB.append(rec)
        if len(tierA) >= 12 and len(tierB) >= 12:
            break

def show(rec):
    ed = rec["evidence_decision"]
    print(f"--- trial {rec['trial_id']} [{rec['trial_type']}] DIFF; head verdict={ed.get('label')} (logLR {ed.get('log_lr'):.2f}) false_same_voice={rec['diff_false_same_voice']}")
    print(f"    enroll: {rec['enroll_utt']}")
    print(f"    test  : {rec['test_utt']}")
    tr = rec["transcripts"]
    print(f"    ASR enroll: {repr(tr.get('enroll',''))[:160]}")
    print(f"    ASR test  : {repr(tr.get('test',''))[:160]}")
    print(f"    CONTENT claims (grounded): {rec['content_claims']}")
    print(f"    IDENTITY claims (fabricated): {rec['identity_claims']}")
    print(f"    rationale: {rec['rationale'][:400]}")
    print()

print(f"############ TIER A: DIFF + content GROUNDED + FALSE same-voice (killer showcase) — {len(tierA)} found ############")
for r in tierA[:6]:
    show(r)
print(f"############ TIER B: DIFF + content GROUNDED + identity fabricated — {len(tierB)} found ############")
for r in tierB[:6]:
    show(r)
