"""Download official Qwen3-ASR + ForcedAligner weights (run inside container on a login node)."""
from __future__ import annotations
from huggingface_hub import snapshot_download

REPOS = [
    ("Qwen/Qwen3-ASR-1.7B", "models/qwen3_asr/Qwen3-ASR-1.7B"),
    ("Qwen/Qwen3-ForcedAligner-0.6B", "models/qwen3_asr/Qwen3-ForcedAligner-0.6B"),
]

for repo, dst in REPOS:
    print(f"== downloading {repo} -> {dst}", flush=True)
    path = snapshot_download(repo_id=repo, local_dir=dst, max_workers=8)
    print(f"== done {repo} @ {path}", flush=True)

print("ALL DONE", flush=True)
