"""Install VLM dependencies without replacing the runtime's PyTorch build."""

import argparse
import subprocess
import sys
from pathlib import Path


def run(*args, cwd):
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--demo", action="store_true")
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
    command = ["-m", "pip", "install", "-r", "requirements-colab.txt", "-r", "requirements-eval.txt"]
    if args.dev:
        command.extend(["pytest>=8,<10", "nbformat>=5.10,<6"])
    if args.demo:
        command.append("gradio>=6,<7")
    run(*command, cwd=root)
    run("-m", "nltk.downloader", "wordnet", cwd=root)
    run("-m", "vlm_v2.cli", "--config", args.config, "environment", cwd=root)


if __name__ == "__main__":
    main()
