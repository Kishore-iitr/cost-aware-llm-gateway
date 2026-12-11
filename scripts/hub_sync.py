"""Sync run outputs with the private Hugging Face repo (see src/llmrouter/hub.py). Free.

    uv run scripts/hub_sync.py check                                    # create repo, test write
    uv run scripts/hub_sync.py push --local results --remote results
    uv run scripts/hub_sync.py push --local data/partial --remote partial
    uv run scripts/hub_sync.py pull --remote results --local results     # on the laptop, to commit
    uv run scripts/hub_sync.py pull --remote partial --local data/partial

Needs HF_TOKEN with write access (env or .env). HF_RUNS_REPO overrides the repo id.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from llmrouter import ROOT, hub


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", choices=["check", "push", "pull"])
    ap.add_argument("--local", help="local folder (relative to the repo root, or absolute)")
    ap.add_argument("--remote", help="folder in the Hub repo: results or partial")
    ap.add_argument("--message", default="sync")
    args = ap.parse_args()
    load_dotenv(ROOT / ".env")

    repo_id = hub.runs_repo()
    if args.action == "check":
        try:
            hub.ensure_repo(repo_id)
        except Exception as e:  # noqa: BLE001 - any failure means "can't write"
            print(
                f"Can't write to https://huggingface.co/datasets/{repo_id} "
                f"({type(e).__name__}: {e}).\nHF_TOKEN needs write access: huggingface.co -> "
                "Settings -> Access Tokens -> a token with 'Write'."
            )
            return 1
        print(f"OK: outputs sync to private repo https://huggingface.co/datasets/{repo_id}")
        return 0
    if not (args.local and args.remote):
        print("push/pull need --local and --remote")
        return 2
    local = Path(args.local) if Path(args.local).is_absolute() else ROOT / args.local
    if args.action == "push":
        hub.push(local, args.remote, repo_id, args.message)
        print(f"pushed {local} -> {repo_id}/{args.remote}")
    else:
        n = hub.pull(args.remote, local, repo_id)
        print(f"pulled {n} files {repo_id}/{args.remote} -> {local}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
