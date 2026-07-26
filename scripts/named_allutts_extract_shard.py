from __future__ import annotations

print("[named-allutts-wrapper] importing spkreasoner.named_allutts", flush=True)
from spkreasoner.named_allutts import extract_shard_main
print("[named-allutts-wrapper] import complete", flush=True)


if __name__ == "__main__":
    raise SystemExit(extract_shard_main())
