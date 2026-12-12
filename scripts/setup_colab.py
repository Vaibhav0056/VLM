"""Install VLM dependencies without replacing the runtime's PyTorch build."""

import argparse
from collections import deque
import os
import shutil
import subprocess
import sys
from pathlib import Path


def run(*args, cwd):
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def run_logged(command, cwd):
    recent = deque(maxlen=12)
    environment = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_MININTERVAL="2")
    with subprocess.Popen(command, cwd=cwd, env=environment, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, errors="replace") as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            if line.strip():
                recent.append(line.rstrip())
        code = process.wait()
    if code:
        details = "\n".join(recent)
        raise RuntimeError(f"{' '.join(map(str, command))} exited with code {code}\n{details}")


def setup_notebook(repo, config, *, use_drive=True, allow_cpu=False):
    from google.colab import drive, userdata

    if use_drive:
        drive.mount("/content/drive")
    try:
        token = userdata.get("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = token
    except (userdata.SecretNotFoundError, userdata.NotebookAccessError):
        pass
    missing = [path for path in (Path("requirements.txt"), config) if not (repo / path).is_file()]
    if missing:
        commit = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
        raise FileNotFoundError(
            f"Colab checked out {commit}. Missing: {', '.join(map(str, missing))}. "
            "Push these files to the selected branch and rerun setup with UPDATE_REPO = True."
        )
    command = [sys.executable, "scripts/setup_colab.py", "--config", str(config)]
    if allow_cpu:
        command.append("--allow-cpu")
    run_logged(command, repo)


class NotebookRun:
    def __init__(self, repo, profile, storage, samples=(None, None, None), *,
                 persist_cache=False):
        self.repo = repo
        self.storage = storage
        self.persist_cache = persist_cache
        subset = "-".join("default" if value is None else str(value) for value in samples)
        self.tag = f"{profile}-{subset}"
        self.config = f"configs/{profile}.yaml"
        self.data = storage / "datasets" / self.tag
        self.run = storage / "runs" / "reference_v2" / self.tag
        self.results = storage / "results" / self.tag
        self.cache = Path("/content/vlm-cache") / self.tag
        self.overrides = [f"data_root={self.data}", f"run_root={self.run}",
                          f"results_root={self.results}", f"cache.root={self.cache}"]
        self.overrides.extend(f"dataset.{name}={value}"
                              for name, value in zip(("train", "validation", "test"), samples)
                              if value is not None)

    def cli(self, *arguments, settings=()):
        command = [sys.executable, "-m", "vlm_v2.cli", "--config", self.config]
        for override in (*self.overrides, *settings):
            command.extend(["--set", override])
        return run_logged([*command, *map(str, arguments)], self.repo)

    def cache_features(self):
        for split in ("train", "validation", "test"):
            local = self.cache / split
            remote = self.storage / "caches" / self.tag / split
            if self.persist_cache and remote.is_dir():
                sync_cache(remote, local)
            self.cli("cache", "--split", split)
            if self.persist_cache:
                sync_cache(local, remote)


def sync_cache(source, destination):
    if shutil.which("rsync"):
        destination.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-rt", "--omit-dir-times",
                        str(source) + "/", str(destination) + "/"], check=True)
    else:
        shutil.copytree(source, destination, dirs_exist_ok=True, copy_function=shutil.copyfile)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--config", default="configs/colab_t4.yaml")
    args = parser.parse_args()
    if sys.version_info < (3, 12):
        raise RuntimeError("Python 3.12 or later is required")
    import torch
    from packaging.version import Version

    if Version(torch.__version__) < Version("2.9"):
        raise RuntimeError("Select a runtime with PyTorch 2.9 or later")
    if not args.allow_cpu and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before installing the Colab training dependencies")
    root = Path(__file__).resolve().parents[1]
    run("-m", "pip", "install", "-r", "requirements.txt", f"torch=={torch.__version__}", cwd=root)
    run("-m", "nltk.downloader", "wordnet", cwd=root)
    run("-m", "vlm_v2.cli", "--config", args.config, "environment", cwd=root)


if __name__ == "__main__":
    main()
