from __future__ import annotations


def main() -> int:
    print("[named-allutts-build] import start", flush=True)
    from spkreasoner.named_allutts import build_manifest_main

    print("[named-allutts-build] import complete", flush=True)
    return build_manifest_main()


if __name__ == "__main__":
    raise SystemExit(main())
