import argparse
import json
import shutil
from pathlib import Path

from .config import load_config


def json_print(message):
    print(json.dumps(message, ensure_ascii=True, indent=2, default=str))


def best_stage(cfg, stage):
    from .checkpoint import Checkpoints
    path = Checkpoints(cfg.run_root, stage).resolve("best")
    if path is None:
        raise FileNotFoundError(f"No Stage {stage} best checkpoint in {cfg.run_root}")
    return path


def parser():
    cli = argparse.ArgumentParser(description="VLM captioning and reference-inspired training")
    cli.add_argument("--config", default="configs/colab_t4.yaml")
    cli.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("environment")
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--split", choices=("train", "validation", "test"), action="append")
    verify = commands.add_parser("verify-data")
    verify.add_argument("--pixels", action="store_true")
    cache = commands.add_parser("cache")
    cache.add_argument("--verify", action="store_true")
    cache.add_argument("--split", choices=("train", "validation", "test"), action="append")
    for name in ("stage1", "stage2"):
        stage = commands.add_parser(name)
        stage.add_argument("--resume", default="latest", help="latest, none, or checkpoint path")
        if name == "stage2":
            stage.add_argument("--stage1", default="best")
    retrieval = commands.add_parser("retrieval")
    retrieval.add_argument("--stage1", default="best")
    retrieval.add_argument("--legacy")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--source")
    evaluate.add_argument("--stage1", default="best")
    evaluate.add_argument("--legacy-test", type=Path, help="Match the V1 test CSV to the full test manifest")
    evaluate.add_argument("--no-grounding", action="store_true")
    evaluate.add_argument("--no-retrieval", action="store_true")
    commands.add_parser("compare")
    plots = commands.add_parser("plots")
    plots.add_argument("--stage", choices=(1, 2), type=int)
    plots.add_argument("--evaluation", action="store_true")
    inspect = commands.add_parser("inspect")
    inspect.add_argument("stage", choices=(1, 2), type=int)
    inspect.add_argument("--selection", default="best")
    qformer = commands.add_parser("export-qformer")
    qformer.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export")
    export.add_argument("--source")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--merge", action="store_true")
    export.add_argument("--metrics", type=Path)
    export.add_argument("--probe", type=Path, default=Path("sample.png"))
    export.add_argument("--archive", action="store_true")
    caption = commands.add_parser("caption")
    caption.add_argument("images", type=Path, nargs="+")
    caption.add_argument("--source")
    caption.add_argument("--batch", type=int, default=4)
    caption.add_argument("--grounding", action="store_true")
    caption.add_argument("--benchmark", action="store_true")
    pipeline = commands.add_parser("pipeline")
    pipeline.add_argument("--resume", default="latest")
    pipeline.add_argument("--skip", action="append", default=[],
                          choices=("prepare", "cache", "stage1", "stage2", "evaluate", "export"))
    pipeline.add_argument("--export-dir", type=Path)
    pipeline.add_argument("--archive", action="store_true")
    return cli


def cache_data(cfg, splits, verify_only=False):
    from .cache import vision_cache
    from .model import VisionEncoder
    from .runtime import device_for
    device = device_for(cfg)
    vision = VisionEncoder.load(cfg.model.vision).to(device)
    for split in splits:
        cache = vision_cache(cfg, split, vision, build=not verify_only, device=device)
        if verify_only:
            cache.verify()
        print(f"{split}: {len(cache.ids)} entries, {cache.shape}, {cache.path}")


def run_pipeline(cfg, args):
    from .checkpoint import Checkpoints
    from .data import prepare_data
    from .evaluate import evaluate
    from .inference import export_model
    from .io import digest, file_digest, read_json, write_json
    from .report import training_plots
    from .runtime import device_for
    from .train import run_stage

    if "prepare" not in args.skip:
        json_print(prepare_data(cfg))
    if "cache" not in args.skip:
        cache_data(cfg, cfg.dataset.available_splits)
    for stage in (1, 2):
        if f"stage{stage}" not in args.skip:
            print(run_stage(cfg, stage, args.resume))
    training_plots(cfg.run_root, cfg.run_root / "plots")

    enabled = {"evaluate", "export"} - set(args.skip)
    if not enabled:
        return
    source = best_stage(cfg, 2)
    manifest = cfg.run_root / "pipeline.json"
    receipts = read_json(manifest) if manifest.exists() else {}
    metrics = cfg.results_root / "v2" / "metrics.json"
    predictions = metrics.with_name("predictions.csv")
    if "evaluate" in enabled:
        from .data import fingerprint
        from .evaluate import select_test
        evaluation_key = digest([file_digest(source), fingerprint(select_test(cfg)),
                                 cfg.generation.model_dump(), cfg.evaluation.model_dump(),
                                 str(device_for(cfg)), cfg.seed, str(cfg.results_root.resolve()),
                                 Checkpoints(cfg.run_root, 1).entries()["best"]])
        saved = receipts.get("evaluation", {})
        if (saved.get("key") != evaluation_key or not metrics.exists() or not predictions.exists()
                or file_digest(metrics) != saved.get("metrics") or file_digest(predictions) != saved.get("predictions")):
            evaluate(cfg, source)
            receipts["evaluation"] = {"key": evaluation_key, "metrics": file_digest(metrics),
                                      "predictions": file_digest(predictions)}
            write_json(manifest, receipts)
        else:
            print(f"Evaluation already complete at {metrics}")
    if "export" in enabled:
        source_hash = file_digest(source)
        matching_metrics = metrics if metrics.exists() and (
            Path(read_json(metrics)["checkpoint"]).resolve() == source.resolve()
        ) else None
        metrics_hash = file_digest(matching_metrics) if matching_metrics else None
        export_key = digest([source_hash, metrics_hash])
        destination = args.export_dir or cfg.run_root / "exports" / f"best-{export_key[:12]}"
        if not destination.exists():
            export_model(source, destination, metrics=matching_metrics, probe=Path("sample.png"), device=device_for(cfg))
        else:
            saved = read_json(destination / "model.json")
            evaluation = destination / "evaluation.json"
            saved_metrics = file_digest(evaluation) if evaluation.exists() else None
            required = ["qformer.safetensors", "projector.safetensors", "tokenizer", "processor", "adapter"]
            if (saved.get("source_sha256") != source_hash or saved_metrics != metrics_hash
                    or not all((destination / name).exists() for name in required)):
                raise ValueError(f"Existing export differs from the requested checkpoint or metrics: {destination}")
            print(f"Export already exists at {destination}")
        archive = destination.with_suffix(".zip")
        if args.archive and not archive.exists():
            archive_export(destination)
        print(destination)


def archive_export(path):
    from uuid import uuid4
    temporary = path.with_name(f".{path.name}-{uuid4().hex[:8]}")
    archive = Path(shutil.make_archive(str(temporary), "zip", path.parent, path.name))
    archive.replace(path.with_suffix(".zip"))
    print(path.with_suffix(".zip"))


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    cfg = load_config(args.config, args.set)
    command = args.command
    if command == "environment":
        import platform
        import psutil
        from .runtime import device_for, hardware, precision_for
        device = device_for(cfg)
        json_print(hardware(device) | {"available_ram": psutil.virtual_memory().available,
                                       "free_disk": shutil.disk_usage(".").free,
                                       "precision": str(precision_for(cfg, device)), "machine": platform.machine()})
    elif command in {"prepare", "verify-data", "cache"}:
        from .data import prepare_data, verify
        if command == "prepare":
            json_print(prepare_data(cfg, args.split))
        elif command == "verify-data":
            json_print(verify(cfg.data_root, cfg.dataset.available_splits, pixels=args.pixels))
        else:
            cache_data(cfg, args.split or cfg.dataset.available_splits, args.verify)
    elif command in {"stage1", "stage2"}:
        from .train import run_stage
        print(run_stage(cfg, int(command[-1]), args.resume, getattr(args, "stage1", "best")))
    elif command in {"evaluate", "compare", "retrieval"}:
        from .evaluate import compare, evaluate, test_retrieval
        if command == "evaluate":
            json_print(evaluate(cfg, args.source or best_stage(cfg, 2), stage1=args.stage1,
                                legacy_test=args.legacy_test, grounding=not args.no_grounding,
                                run_retrieval=not args.no_retrieval))
        elif command == "compare":
            json_print(compare(cfg.results_root))
        else:
            json_print(test_retrieval(cfg, args.stage1, args.legacy))
    elif command in {"inspect", "export-qformer"}:
        from safetensors.torch import save_file
        from .checkpoint import Checkpoints, read_checkpoint
        from .io import write_json
        if command == "inspect":
            path = Checkpoints(cfg.run_root, args.stage).resolve(args.selection)
            if path is None:
                cli.error("No checkpoint matched")
            state = read_checkpoint(path, args.stage)
            json_print({"path": path, "epoch": state["epoch"], "phase": state["phase"],
                        "step": state["step"], "best": state["best"], "dimensions": state["metadata"]["dimensions"]})
        else:
            path = best_stage(cfg, 1)
            state = read_checkpoint(path, stage=1)
            args.output.mkdir(parents=True, exist_ok=False)
            save_file(state["weights"]["qformer"], args.output / "qformer.safetensors")
            write_json(args.output / "metadata.json", state["metadata"])
    elif command == "plots":
        from .report import evaluation_plots, training_plots
        json_print(evaluation_plots(cfg.results_root) if args.evaluation else
                   training_plots(cfg.run_root, cfg.run_root / "plots", args.stage))
    elif command in {"export", "caption"}:
        from .inference import Captioner, benchmark, export_model
        from .runtime import device_for
        device = device_for(cfg)
        source = args.source or best_stage(cfg, 2)
        if command == "export":
            path = export_model(source, args.output, merge=args.merge, metrics=args.metrics, probe=args.probe, device=device)
            if args.archive:
                archive_export(path)
            print(path)
        else:
            from PIL import Image
            import torch
            captioner = Captioner.load(source, device)
            if args.batch < 1:
                cli.error("--batch must be positive")
            paths = [file for path in args.images for file in
                     (sorted(file for file in path.iterdir() if file.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
                      if path.is_dir() else [path])]
            if not paths:
                cli.error("No supported images found")
            for path, caption in captioner.files(paths, cfg.generation, args.batch):
                print(f"{path}: {caption}")
                if args.grounding or args.benchmark:
                    with Image.open(path) as raw:
                        image = raw.convert("RGB")
                    if args.grounding:
                        prefix = captioner.encode([image])
                        print("Zeroed visual prefix:", captioner.model.decode(torch.zeros_like(prefix), cfg.generation)[0][0])
                    if args.benchmark:
                        json_print(benchmark(captioner, image, cfg.generation))
    elif command == "pipeline":
        run_pipeline(cfg, args)


if __name__ == "__main__":
    main()
