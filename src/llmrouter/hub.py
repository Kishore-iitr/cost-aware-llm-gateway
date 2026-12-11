"""Keep Kaggle outputs on a private Hugging Face repo, so a lost session loses nothing (free).

The repo mirrors two folders:
  results/   run JSONs + per-item files (results/runs, results/pilot)
  partial/   labeling checkpoints (data/partial/*.jsonl), appended after every item
The Kaggle notebook pulls both at the start, so Run All resumes and skips finished tiers, and
pushes while it works. Locally, `scripts/hub_sync.py pull` brings the results into the repo.
Same pattern as project 01 (finetuning-small-llm).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

REPO_NAME = "cost-aware-llm-gateway-runs"
README = """---
tags: [run-outputs]
---

# Run outputs for cost-aware-llm-gateway (private)

Synced from Kaggle by `scripts/hub_sync.py`: `results/` (run records) and `partial/`
(labeling checkpoints). Code: https://github.com/Kishore-iitr/cost-aware-llm-gateway
"""


def api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN") or None)


def runs_repo() -> str:
    """HF_RUNS_REPO, else <your user>/cost-aware-llm-gateway-runs."""
    return os.environ.get("HF_RUNS_REPO") or f"{api().whoami()['name']}/{REPO_NAME}"


def ensure_repo(repo_id: str) -> None:
    """Create the private repo if needed and prove the token can write to it."""
    a = api()
    a.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    a.upload_file(
        path_or_fileobj=README.encode(),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="sync check",
    )


def push(local: Path, remote: str, repo_id: str, message: str = "sync", wait: bool = True):
    """Upload a folder (only changed files are transferred). wait=False returns a future."""
    if not Path(local).exists():
        return None
    return api().upload_folder(
        folder_path=str(local),
        path_in_repo=remote,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=message,
        ignore_patterns=["smoke/*", "**/__pycache__/*"],
        run_as_future=not wait,
    )


def push_file(local: Path, path_in_repo: str, repo_id: str, message: str = "sync") -> None:
    """Upload one file (a checkpoint or a run record)."""
    if Path(local).exists():
        api().upload_file(
            path_or_fileobj=str(local),
            path_in_repo=path_in_repo,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=message,
        )


class PeriodicPush:
    """Push one file every `every_s` seconds in a background thread, and once more on stop().
    Upload errors are printed and retried next time; they never stop the labeling run."""

    def __init__(self, local: Path, path_in_repo: str, repo_id: str, every_s: float = 600):
        import threading

        self.local, self.path_in_repo, self.repo_id, self.every_s = (
            Path(local),
            path_in_repo,
            repo_id,
            every_s,
        )
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _push(self) -> None:
        try:
            push_file(self.local, self.path_in_repo, self.repo_id, f"checkpoint {self.local.name}")
        except Exception as e:  # noqa: BLE001 - keep labeling; retry at the next tick
            print(f"[hub] push of {self.local.name} failed ({type(e).__name__}: {e}); will retry")

    def _loop(self) -> None:
        while not self._stop.wait(self.every_s):
            self._push()

    def start(self) -> PeriodicPush:
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._push()


def pull(remote: str, local: Path, repo_id: str) -> int:
    """Download `remote/` from the repo into `local/` (merging). Returns files copied."""
    from huggingface_hub import snapshot_download

    prefix = remote.rstrip("/") + "/"
    files = [f for f in api().list_repo_files(repo_id, repo_type="dataset") if f.startswith(prefix)]
    if not files:
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        snapshot_download(
            repo_id,
            repo_type="dataset",
            allow_patterns=[f"{prefix}**"],
            local_dir=tmp,
            token=os.environ.get("HF_TOKEN") or None,
        )
        Path(local).mkdir(parents=True, exist_ok=True)
        shutil.copytree(Path(tmp) / remote, local, dirs_exist_ok=True)
    return len(files)
