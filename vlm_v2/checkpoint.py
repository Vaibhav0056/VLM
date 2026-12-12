import random
import warnings
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch

from .io import file_digest, read_json, save_torch, write_json


def rng_state():
    kind, keys, position, gaussian, value = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (kind, keys.tolist(), position, gaussian, value),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    kind, keys, position, gaussian, value = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype="uint32"), position, gaussian, value))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(state["cuda"])
        else:
            warnings.warn("CUDA device count changed; exact RNG restoration is unavailable", stacklevel=2)


def read_checkpoint(path, stage=None, architecture="reference_v2"):
    state = torch.load(path, weights_only=True, map_location="cpu")
    meta = state.get("metadata", {})
    if meta.get("format") != 1 or meta.get("architecture") != architecture:
        raise ValueError(f"Expected a versioned {architecture} checkpoint at {path}; found {meta.get('architecture', 'legacy/unversioned')}")
    if stage is not None and meta.get("stage") != stage:
        raise ValueError(f"Expected a Stage {stage} checkpoint at {path}; found Stage {meta.get('stage')}")
    return state


class Checkpoints:
    def __init__(self, root, stage, keep=2):
        self.root = Path(root) / f"stage{stage}"
        self.index = self.root / "index.json"
        self.stage = stage
        self.keep = keep

    def entries(self):
        return read_json(self.index) if self.index.exists() else {"latest": [], "best": None}

    def resolve(self, selection="latest", *, corrupt_fallback=True):
        if selection not in {"latest", "best"}:
            return Path(selection)
        manifest = self.entries()
        entries = manifest["latest"] if selection == "latest" else [manifest["best"]]
        for index, entry in enumerate(entry for entry in entries if entry):
            path = self.root / entry["file"]
            if path.is_file() and file_digest(path) == entry["sha256"]:
                if index:
                    warnings.warn(f"Latest checkpoint damaged; resuming from {path}", stacklevel=2)
                return path
            if not corrupt_fallback:
                raise ValueError(f"Corrupt {selection} checkpoint at {path}")
        if any(entries):
            raise ValueError(f"No valid {selection} checkpoint in {self.root}")
        return None

    def save(self, state, *, best=False):
        self.root.mkdir(parents=True, exist_ok=True)
        name = f"step-{state['step']:08d}-{uuid4().hex[:8]}.pt"
        path = self.root / name
        save_torch(path, state)
        entry = {"file": name, "sha256": file_digest(path)}
        if "epoch" in state:
            entry["progress"] = {
                "completed_epochs": state["epoch"],
                "batch_offset": state["offset"],
                "optimizer_step": state["step"],
                "phase": state["phase"],
                "complete": state["done"],
            }
        manifest = self.entries()
        manifest["latest"] = [entry, *manifest["latest"]][:self.keep]
        if best:
            manifest["best"] = entry
        write_json(self.index, manifest)
        protected = {item["file"] for item in [*manifest["latest"], manifest["best"]] if item}
        for stale in self.root.glob("step-*.pt"):
            if stale.name not in protected:
                try:
                    stale.unlink()
                except OSError:
                    warnings.warn(f"Could not prune {stale}", stacklevel=2)
        return path
