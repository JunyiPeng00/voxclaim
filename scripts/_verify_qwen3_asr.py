import json, os, importlib
import torch, transformers, parselmouth, qwen_asr

print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("parselmouth", parselmouth.__version__)
print("qwen_asr", qwen_asr.__file__)

# inference entrypoints
mod = importlib.import_module("qwen_asr")
names = [a for a in dir(mod) if not a.startswith("_")]
print("qwen_asr top-level:", names)
for cand in ["Qwen3ASRModel", "Qwen3ForcedAligner"]:
    print("  has", cand, ":", hasattr(mod, cand))

# weight config metadata (no GPU)
for d in ["models/qwen3_asr/Qwen3-ASR-1.7B", "models/qwen3_asr/Qwen3-ForcedAligner-0.6B"]:
    cfg = os.path.join(d, "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        print(d, "->", c.get("model_type"), "| n_safetensors:", len([f for f in os.listdir(d) if f.endswith(".safetensors")]))
    else:
        print(d, "-> NO config.json")
print("VERIFY_OK")
