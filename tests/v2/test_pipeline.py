import ast
from argparse import Namespace
import os
from pathlib import Path
import shutil

import pytest
import torch
from PIL import Image

from vlm_v2.checkpoint import Checkpoints, read_checkpoint
from vlm_v2.cli import cache_data, parser, run_pipeline
from vlm_v2.config import Config, DecodeConfig
from vlm_v2.inference import Captioner, export_model
from vlm_v2.model import CaptionModel, VisionEncoder, language_model, load_tokenizer, make_qformer
from vlm_v2.train import run_stage


def test_cpu_end_to_end_with_mid_epoch_resume(prepared, monkeypatch, tmp_path):
    cfg = prepared
    cache_data(cfg, ["train", "validation", "test"])
    cache_data(cfg, ["test"], verify_only=True)
    original = Checkpoints.save

    def disconnect(manager, state, **kwargs):
        path = original(manager, state, **kwargs)
        if manager.stage == 1 and state["offset"] == 1:
            raise InterruptedError("simulated runtime disconnect")
        return path

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoints, "save", disconnect)
        with pytest.raises(InterruptedError):
            run_stage(cfg, 1)
    with pytest.warns(UserWarning, match="optimizer boundary"):
        stage1 = run_stage(cfg, 1)
    assert stage1 and stage1.is_file()
    resumed = read_checkpoint(stage1, 1)
    baseline_cfg = cfg.model_copy(update={"run_root": tmp_path / "uninterrupted"})
    baseline = read_checkpoint(run_stage(baseline_cfg, 1), 1)
    assert baseline["step"] == resumed["step"] == 2
    for key, tensor in baseline["weights"]["qformer"].items():
        torch.testing.assert_close(tensor, resumed["weights"]["qformer"][key], atol=0, rtol=0)
    def disconnect_after_unfreeze(manager, state, **kwargs):
        path = original(manager, state, **kwargs)
        if manager.stage == 2 and state["phase"] == "B-cross" and state["offset"] == 2:
            raise InterruptedError("simulated disconnect during Phase B")
        return path

    with monkeypatch.context() as patch:
        patch.setattr(Checkpoints, "save", disconnect_after_unfreeze)
        with pytest.raises(InterruptedError):
            run_stage(cfg, 2)
    with pytest.warns(UserWarning, match="optimizer boundary"):
        stage2 = run_stage(cfg, 2)
    latest = read_checkpoint(Checkpoints(cfg.run_root, 2).resolve(), 2)
    assert latest["step"] == 6 and latest["mini_steps"] == 10
    assert latest["history"][0]["phase"] == "A"
    assert latest["history"][1]["phase"] == "B-cross"
    assert latest["history"][1]["qformer_grad_norm_example"] > 0
    assert run_stage(cfg, 2) == stage2
    options = Namespace(skip=["prepare", "cache"], resume="latest", export_dir=tmp_path / "export", archive=True)
    run_pipeline(cfg, options)
    from vlm_v2.io import read_json
    metrics_path = cfg.results_root / "v2" / "metrics.json"
    summary = read_json(metrics_path)
    with monkeypatch.context() as patch:
        def should_skip(*args, **kwargs):
            pytest.fail("Completed pipeline work was scheduled again")
        patch.setattr("vlm_v2.evaluate.evaluate", should_skip)
        patch.setattr("vlm_v2.inference.export_model", should_skip)
        run_pipeline(cfg, options)
    assert summary["images"] == 3 and summary["references_per_image"] == [5]
    assert summary["latency"]["first_token_seconds"] > 0
    assert summary["conditions"]["correct"]["target_tokens"] == summary["conditions"]["shuffled"]["target_tokens"]
    assert (cfg.results_root / "v2" / "predictions.csv").exists()
    from vlm_v2.report import training_plots, evaluation_plots
    assert len(training_plots(cfg.run_root, tmp_path / "plots")) == 4
    assert len(evaluation_plots(cfg.results_root)) == 3
    probe = cfg.data_root / "images" / next((cfg.data_root / "images").iterdir()).name
    exported = tmp_path / "export"
    assert exported.with_suffix(".zip").is_file()
    merged = export_model(stage2, tmp_path / "merged", merge=True, probe=probe)
    shutil.move(cfg.run_root, tmp_path / "relocated-run")
    model = Captioner.load(exported)
    merged_model = Captioner.load(merged)
    with Image.open(probe) as image:
        assert model.captions([image, image], cfg.generation) == merged_model.captions([image, image], cfg.generation)
    assert (exported / "evaluation.json").is_file()
    assert not list(exported.glob("*.pt"))


def test_frozen_encoder_and_query_caching(prepared):
    values = prepared.model_dump(mode="json")
    values["stage1"]["freeze_text_weights"] = True
    values["stage2"].update(unfreeze="none", epochs=1)
    values["cache"]["cache_queries"] = True
    cfg = Config.model_validate(values)
    cache_data(cfg, ["train", "validation"])
    run_stage(cfg, 1)
    run_stage(cfg, 2)
    assert list(cfg.cache.root.glob("*/text/*/index.json"))
    assert list(cfg.cache.root.glob("*/queries/*/index.json"))


def test_notebook_cells_and_commands():
    import nbformat

    paths = sorted(Path("notebooks").glob("*.ipynb"))
    assert len(paths) == 6
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            assert cell.outputs == []
            code = ast.parse(cell.source, filename=str(path))
            for node in ast.walk(code):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    if node.func.id in {"vlm", "smoke"} and node.args:
                        first = node.args[0]
                        if isinstance(first, ast.Constant) and isinstance(first.value, str):
                            values = {"split": "test", "RESUME": "latest"}
                            args = [arg.value if isinstance(arg, ast.Constant) else
                                    values.get(arg.id, "path") if isinstance(arg, ast.Name) else "path"
                                    for arg in node.args if not isinstance(arg, ast.Starred)]
                            parser().parse_args(args)
    parser().parse_args(["pipeline", "--resume", "latest", "--archive", "--skip", "prepare", "--skip", "cache"])
    assert Path("scripts/setup_colab.py").is_file()


@pytest.mark.pretrained
@pytest.mark.skipif(os.environ.get("VLM_TEST_PRETRAINED") != "1", reason="Opt in to pinned pretrained models")
def test_pinned_pretrained_and_cached_decode():
    config = Config().model
    vision = VisionEncoder.load(config.vision)
    visual = vision.encode([Image.new("RGB", (100, 100), "blue")], "cpu")
    assert visual.shape == (1, 197, 768)
    model = make_qformer(config, vision.width)
    assert len(model.backbone.transformer.layer) == 6 and len(model.cross) == 3
    del vision
    llm, targets = language_model(config)
    assert len(targets) == 210
    assert llm.dtype == torch.float32
    captioner = CaptionModel(model, llm, load_tokenizer(config.language), config).eval()
    with torch.inference_mode():
        prefix = captioner.visual_prefix(visual)
    assert prefix.shape[:2] == (1, 32)
    settings = DecodeConfig(max_new_tokens=3)
    torch.testing.assert_close(captioner.decode(prefix, settings)[1],
                               captioner.decode(prefix, settings.model_copy(update={"use_cache": False}))[1])
    references = [["a blue square", "blue"]]
    with torch.inference_mode():
        cached_loss, count = captioner.reference_loss(prefix, references)
        full_loss, full_count = captioner.loss(prefix.expand(2, -1, -1), references[0])
    assert count == full_count
    torch.testing.assert_close(cached_loss / count, full_loss)
