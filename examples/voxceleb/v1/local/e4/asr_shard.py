from __future__ import annotations

from spkreasoner.e4_dissociation import main


if __name__ == "__main__":
    raise SystemExit(main(["asr-shard", *(__import__("sys").argv[1:])]))
