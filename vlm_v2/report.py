import csv
import json
from pathlib import Path

from .io import read_json


def saved_run_summary(run_root, results_root):
    run_root, results_root = Path(run_root), Path(results_root)
    stages = {}
    for stage in (1, 2):
        root = run_root / f"stage{stage}"
        log = root / "epochs.jsonl"
        index = root / "index.json"
        entry = {}
        if log.is_file():
            lines = log.read_text(encoding="utf-8").splitlines()
            if lines:
                entry["last_completed_epoch"] = json.loads(lines[-1])
                entry["epoch_log"] = str(log)
        if index.is_file():
            manifest = read_json(index)
            if manifest["latest"]:
                latest = manifest["latest"][0]
                entry["latest_checkpoint"] = str(root / latest["file"])
                if progress := latest.get("progress"):
                    entry["checkpoint_progress"] = progress
            if best := manifest["best"]:
                entry["best_checkpoint"] = str(root / best["file"])
        stages[f"stage{stage}"] = entry

    summary = {"training": stages}
    metrics = results_root / "v2" / "metrics.json"
    predictions = metrics.with_name("predictions.csv")
    if metrics.is_file():
        summary["evaluation"] = read_json(metrics)
        summary["metrics_file"] = str(metrics)
    if predictions.is_file():
        summary["predictions_file"] = str(predictions)
    archives = sorted((run_root / "exports").glob("*.zip"), key=lambda path: path.stat().st_mtime, reverse=True)
    summary["export_archives"] = [str(path) for path in archives]
    return summary


def training_plots(root, destination, stage=None):
    import matplotlib.pyplot as plt

    root, destination = Path(root), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    specs = {
        1: [("Loss", ("train_loss", "validation_loss")),
            ("Retrieval recall", ("i2t_r1", "i2t_r5", "i2t_r10", "t2i_r1", "t2i_r5", "t2i_r10", "mean_recall"))],
        2: [("Loss", ("train_loss", "validation_loss")), ("Perplexity", ("perplexity",))],
    }
    paths = []
    for number in (1, 2) if stage is None else (stage,):
        source = root / f"stage{number}" / "epochs.csv"
        if not source.exists():
            continue
        with source.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        for label, keys in specs[number]:
            fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
            for key in keys:
                observed = [(int(row["epoch"]), float(row[key])) for row in rows if row.get(key)]
                if observed:
                    x, y = zip(*observed)
                    ax.plot(x, y, marker="o", label=key.replace("_", " "))
            ax.set(xlabel="Epoch", ylabel=label, title=f"Stage {number} {label.lower()}")
            ax.grid(alpha=0.25)
            if len(keys) > 1:
                ax.legend(frameon=False, fontsize=8)
            path = destination / f"stage{number}_{label.lower().replace(' ', '_')}.png"
            fig.savefig(path, dpi=180)
            plt.close(fig)
            paths.append(path)
    return paths


def evaluation_plots(root):
    import matplotlib.pyplot as plt
    import numpy as np

    root = Path(root)
    datasets = [read_json(root / model / "metrics.json") for model in ("v1", "v2")
                if (root / model / "metrics.json").is_file()]
    if not datasets:
        return []
    if len(datasets) > 1:
        from .evaluate import compare
        compare(root)
    paths = []
    for title, keys, key_path, units in (
        ("Caption scores", ("BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "SPICE"),
         ("conditions", "correct"), "Score"),
        ("Inference latency", ("encode_seconds", "first_token_seconds", "generation_seconds"),
         ("latency",), "Seconds"),
        ("Trainable parameters", ("trainable_percent",), ("parameters",), "Percent"),
    ):
        groups = []
        for dataset in datasets:
            values = dataset
            for key in key_path:
                values = values.get(key, {})
            groups.append(values)
        selected = [key for key in keys if any(group.get(key) is not None for group in groups)]
        if not selected:
            continue
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        x = np.arange(len(selected))
        width = 0.75 / len(datasets)
        for index, (dataset, group) in enumerate(zip(datasets, groups)):
            indices = [i for i, key in enumerate(selected) if group.get(key) is not None]
            ax.bar(x[indices] + (index - (len(datasets) - 1) / 2) * width,
                   [group[selected[i]] for i in indices], width,
                   label=f"{dataset['model'].upper()} ({dataset['device']})" if key_path[0] == "latency"
                   else dataset["model"].upper())
        ax.set_xticks(x, [key.replace("_seconds", "").replace("_", " ") for key in selected], rotation=15)
        ax.set(title=title, ylabel=units)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False)
        path = root / f"{title.lower().replace(' ', '_')}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths.append(path)
    return paths
