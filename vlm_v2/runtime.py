import csv
import io
import json
import math
import platform
import random
import subprocess
from importlib.metadata import version

import numpy as np
import torch

from .io import atomic_write, write_json


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def device_for(cfg):
    if cfg.device == "cpu":
        return torch.device("cpu")
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested but PyTorch reports no CUDA GPU")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def precision_for(cfg, device):
    if device.type == "cpu" or cfg.precision == "fp32":
        return torch.float32
    if cfg.precision in {"auto", "bf16"} and torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def hardware(device):
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_vram": torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None,
        "cuda": torch.version.cuda,
        "packages": {package: version(package) for package in
                     ("torch", "transformers", "peft", "accelerate", "datasets", "numpy")},
    }


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def counts(model, groups):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable, "trainable_percent": 100 * trainable / total,
            "groups": {name: {"total": sum(parameter.numel() for parameter in params),
                              "trainable": sum(parameter.numel() for parameter in params if parameter.requires_grad)}
                       for name, params in groups.items()}}


def cosine_schedule(optimizer, total, warmup_fraction):
    warmup = min(int(total * warmup_fraction), total - 1)

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1, (step - warmup) / max(1, total - warmup))
        return (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def log_epochs(root, history):
    if not history:
        return
    (root / "epochs.jsonl").parent.mkdir(parents=True, exist_ok=True)
    atomic_write(root / "epochs.jsonl", lambda stream: stream.write(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in history).encode()
    ))
    columns = list(dict.fromkeys(key for row in history for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(history)
    atomic_write(root / "epochs.csv", lambda output: output.write(stream.getvalue().encode()))


class Tracking:
    def __init__(self, cfg, root, metadata):
        write_json(root / "run.json", metadata)
        self.tensorboard = self.wandb = None
        if cfg.tensorboard:
            from torch.utils.tensorboard import SummaryWriter
            self.tensorboard = SummaryWriter(str(root / "tensorboard"))
        if cfg.wandb:
            import wandb
            self.wandb = wandb.init(project="vlm-v2", id=metadata["run_id"], resume="allow",
                                    config=metadata["config"])

    def log(self, row):
        numeric = {key: value for key, value in row.items() if isinstance(value, (int, float))}
        if self.tensorboard:
            for key, value in numeric.items():
                self.tensorboard.add_scalar(key, value, row["epoch"])
        if self.wandb:
            self.wandb.log(numeric, step=row["epoch"])

    def close(self):
        if self.tensorboard:
            self.tensorboard.close()
        if self.wandb:
            self.wandb.finish()
