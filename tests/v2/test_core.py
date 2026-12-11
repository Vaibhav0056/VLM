import math

import pytest
import torch
from PIL import Image
from transformers import DistilBertModel

from vlm_v2.alignment import recall, similarities, symmetric_loss
from vlm_v2.cache import FeatureCache, vision_cache
from vlm_v2.checkpoint import Checkpoints, read_checkpoint
from vlm_v2.config import DecodeConfig, load_config
from vlm_v2.data import epoch_pairs, fingerprint, prepare_split, read_manifest, verify
from vlm_v2.evaluate import caption_metrics, shuffle_indices
from vlm_v2.model import CaptionModel, VisionEncoder, language_model, load_tokenizer, make_qformer
from vlm_v2.train import set_phase


def test_qformer_load_shapes_and_gradients(config):
    vision = VisionEncoder.load(config.model.vision).train()
    visual = vision.encode([Image.new("RGB", (18, 18), "red")], "cpu")
    assert visual.shape == (1, 17, 16)
    assert not visual.requires_grad and not vision.model.training
    qformer = make_qformer(config.model, 16).eval()
    saved = DistilBertModel.from_pretrained(config.model.text.id)
    assert all(torch.equal(value, saved.state_dict()[key]) for key, value in qformer.backbone.state_dict().items())
    assert list(qformer.cross) == ["1"]
    ids = torch.tensor([[2, 5, 3, 0]])
    text_mask = torch.tensor([[1, 1, 1, 0]])
    visual_mask = torch.ones(1, 17, dtype=torch.bool)
    visual_mask[:, -1] = False
    queries, text = qformer(visual, ids, text_mask, visual_mask)
    assert queries.shape == (1, 3, 16)
    assert text.shape == (1, 16)
    changed = visual.clone()
    changed[:, -1] = 100
    torch.testing.assert_close(qformer.encode_image(changed, visual_mask), queries)
    torch.testing.assert_close(qformer.encode_text(torch.tensor([[2, 5, 3, 9]]), text_mask), text)
    (queries[0, 0, 0] + text[0, 0]).backward()
    assert qformer.queries.grad.abs().sum() > 0
    assert qformer.cross["1"].attention.in_proj_weight.grad.abs().sum() > 0
    assert qformer.backbone.transformer.layer[0].attention.q_lin.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="at least one"):
        qformer.encode_image(visual, torch.zeros_like(visual_mask))


def test_contrastive_and_retrieval():
    queries = torch.randn(3, 4, 7)
    text = torch.randn(5, 7)
    expected = torch.tensor([[max(torch.nn.functional.cosine_similarity(q, caption, dim=0) for q in image)
                              for caption in text] for image in queries])
    torch.testing.assert_close(similarities(queries, text, "query_max", chunk=2), expected)
    image_ids = torch.tensor([10, 20])
    text_ids = torch.tensor([10, 20, 20])
    logits = torch.tensor([[8., -8., -8.], [-8., 8., 8.]], requires_grad=True)
    measure = recall(logits, image_ids, text_ids)
    assert all(value == 1 for value in measure.values())
    loss = symmetric_loss(logits, image_ids, text_ids)
    assert 0 <= loss < 1e-5
    loss.backward()
    assert logits.grad is not None
    torch.testing.assert_close(symmetric_loss(torch.zeros(2, 2), image_ids, image_ids), torch.tensor(math.log(2)))
    with pytest.raises(ValueError, match="needs a positive"):
        symmetric_loss(logits, image_ids, torch.tensor([30, 20, 20]))


def test_cache_order_resume_and_invalidation(prepared):
    records = read_manifest(prepared.data_root, "train")
    expected = {row["id"]: index for index, row in enumerate(records)}

    def encode(rows):
        return torch.tensor([[expected[row["id"]]] for row in rows], dtype=torch.float32)

    cache = FeatureCache(prepared.cache.root, "train", "test", records, {"revision": "one"}, 2, "float16")
    cache.build(records, 1, encode)
    reversed_cache = FeatureCache(prepared.cache.root, "train", "test", records[::-1], {"revision": "one"}, 2, "float16")
    assert reversed_cache.path == cache.path
    reversed_cache.verify()
    assert all(reversed_cache.get(row["id"]).item() == expected[row["id"]] for row in records)
    cache.shard_path(1).unlink()
    seen = []

    def record_encode(rows):
        seen.extend(row["id"] for row in rows)
        return encode(rows)

    reversed_cache.build(records, 1, record_encode)
    assert seen == cache.shards[1]
    changed = FeatureCache(prepared.cache.root, "train", "test", records, {"revision": "two"}, 2, "float16")
    assert changed.path != cache.path
    assert fingerprint(records[::-1]) == fingerprint(records)


def test_integrity_and_caption_rotation(prepared):
    stats = verify(prepared.data_root, pixels=True)
    assert all(value["count"] == 3 for value in stats.values())
    records = read_manifest(prepared.data_root, "train")
    assert len(epoch_pairs(records, "all", 0, 0)) == 15
    assert len({epoch_pairs(records, "rotate", epoch, 0)[0][1] for epoch in range(5)}) == 5
    import json
    overlap = records[0] | {"split": "test"}
    with (prepared.data_root / "test.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(overlap) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        verify(prepared.data_root)
    (prepared.data_root / records[0]["path"]).write_bytes(b"invalid")
    with pytest.raises(OSError):
        verify(prepared.data_root, pixels=True)


def test_interrupted_preparation(config):
    def rows(dataset, split, seed):
        def stream():
            yield {"image": Image.new("RGB", (3, 3), "red"), "captions": ["red"]}
            if len(calls) == 1:
                raise OSError("transient failure")
            yield {"image": Image.new("RGB", (3, 3), "red"), "captions": ["duplicate"]}
            yield {"image": {"bytes": b"corrupt"}, "captions": ["corrupt"]}
            yield {"image": Image.new("RGB", (3, 3), "blue"), "captions": ["blue"]}
        calls.append(True)
        return stream(), "revision"

    calls = []
    assert prepare_split(config, "train", rows)["count"] == 2
    assert len(calls) == 2


def test_caption_tokens_and_lora(config):
    qformer = make_qformer(config.model, 16)
    llm, names = language_model(config.model)
    assert len(names) == 14
    assert all("lm_head" not in name for name in names)
    model = CaptionModel(qformer, llm, load_tokenizer(config.model.language), config.model)
    ids, mask, labels = model.tokens.batch(["small red circle", "blue"], "cpu")
    prompt_len = len(model.tokens.prompt)
    assert (labels[:, :prompt_len] == -100).all()
    assert labels[1, prompt_len + 1] == model.tokens.eos
    assert (labels[mask == 0] == -100).all()
    assert ids.max() < llm.config.vocab_size
    visual = torch.randn(2, 17, 16)
    assert set_phase(model, 2, config.stage2, 0) == "A"
    prefix = model.visual_prefix(visual)
    assert prefix.shape == (2, 3, 24)
    loss, count = model.loss(prefix, ["small red circle", "blue"])
    assert count == 6
    loss.backward()
    assert all(parameter.grad is None for parameter in qformer.parameters())
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
               for name, parameter in llm.named_parameters() if "lora_B" in name)
    assert all(parameter.grad is None for parameter in llm.parameters() if not parameter.requires_grad)
    assert model.projector.projector[0].weight.grad.abs().sum() > 0
    model.zero_grad()
    assert set_phase(model, 2, config.stage2, 1) == "B-cross"
    model.loss(model.visual_prefix(visual), ["small red circle", "blue"])[0].backward()
    assert qformer.queries.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in qformer.backbone.parameters())
    model.eval()
    prefix = model.visual_prefix(visual)
    refs = [["small red circle", "green"], ["blue square"]]
    fast, fast_count = model.reference_loss(prefix, refs)
    regular, regular_count = model.loss(prefix[[0, 0, 1]], refs[0] + refs[1])
    assert fast_count == regular_count
    torch.testing.assert_close(fast / fast_count, regular)
    cached = model.decode(prefix, config.generation)[1]
    uncached = model.decode(prefix, config.generation.model_copy(update={"use_cache": False}))[1]
    torch.testing.assert_close(cached, uncached)
    assert model.decode(prefix, config.generation.model_copy(update={"num_beams": 2}))[1].shape[0] == 2
    assert model.decode(prefix, config.generation.model_copy(update={"do_sample": True}))[1].shape[0] == 2


def test_eos_visible_when_also_used_as_padding(config):
    from vlm_v2.model import CaptionTokens

    tokenizer = load_tokenizer(config.model.language)
    tokenizer.pad_token = tokenizer.eos_token
    tokens = CaptionTokens(tokenizer, config.model)
    ids, mask, labels = tokens.batch(["small red circle", "blue"], "cpu")
    assert ids[1, -2:].eq(tokens.eos).all()
    assert mask[1, -2:].eq(0).all()
    assert labels[1, -2:].eq(-100).all()
    eos = len(tokens.prompt) + 1
    assert mask[1, eos] == 1 and labels[1, eos] == tokens.eos


def test_checkpoint_rejects_v1_and_falls_back(tmp_path):
    manager = Checkpoints(tmp_path, 1)
    state = {"step": 1, "metadata": {"format": 1, "architecture": "reference_v2", "stage": 1}}
    initial = manager.save(state, best=True)
    broken = manager.save(state | {"step": 2})
    broken.write_bytes(b"broken checkpoint")
    with pytest.warns(UserWarning, match="damaged"):
        assert manager.resolve() == initial
    assert manager.resolve("best") == initial
    with pytest.raises(ValueError, match="Stage 2"):
        read_checkpoint(initial, 2)
    legacy = tmp_path / "legacy.pt"
    torch.save({"qformer": {}}, legacy)
    with pytest.raises(ValueError, match="legacy/unversioned"):
        read_checkpoint(legacy)


def test_caption_metrics():
    targets = [["the small red circle", "a circle"], ["the large green square", "a square"]]
    scores, _ = caption_metrics([refs[0] for refs in targets], targets, cider=False)
    assert scores["BLEU-4"] == pytest.approx(1.0)
    assert scores["ROUGE-L"] == pytest.approx(1.0)
    assert scores["METEOR"] > 0.95
    assert (shuffle_indices(12, 42) != torch.arange(12)).all()


def test_comparison_checks_shared_protocol(tmp_path):
    from vlm_v2.evaluate import compare
    from vlm_v2.io import write_json

    common = {
        "manifest_fingerprint": "shared", "decoding": {"do_sample": False}, "seed": 42,
        "prompt": "Describe", "max_caption_sequence_length": 64, "caption_protocol": "test",
        "packages": {"torch": "cpu"}, "device": "cpu", "benchmark_images": 1,
        "conditions": {"correct": {"BLEU-4": 0.1}},
    }
    write_json(tmp_path / "v1/metrics.json", common)
    other = common | {"packages": {"torch": "cuda"}, "device": "cuda"}
    write_json(tmp_path / "v2/metrics.json", other)
    assert compare(tmp_path)[0] == {"condition": "correct", "metric": "BLEU-4", "v1": 0.1, "v2": 0.1}
    write_json(tmp_path / "v2/metrics.json", other | {"prompt": "Another prompt"})
    with pytest.raises(ValueError, match="differ in prompt"):
        compare(tmp_path)


def test_config_profiles():
    config = load_config("configs/reference_aligned.yaml")
    assert config.model.rank == 64 and config.stage2.freeze_epochs == 0
    with pytest.raises(ValueError, match="permanently frozen"):
        load_config("configs/colab_t4.yaml", ["cache.cache_queries=true"])
