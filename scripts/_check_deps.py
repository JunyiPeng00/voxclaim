import importlib
mods = ["torch","torchaudio","transformers","huggingface_hub","numpy","scipy","sklearn",
        "yaml","librosa","soundfile","lmdb","loralib","safetensors","parselmouth",
        "nagisa","soynlp","accelerate","qwen_omni_utils","sox","vllm","einops","tqdm","numba"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"{m:16s} {getattr(mod, '__version__', '?')}")
    except Exception:
        print(f"{m:16s} MISSING")
