import pytest
import torch

from vlm_v2.config import Config, HubModel, ModelConfig


@pytest.fixture(scope="session", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="session")
def tiny_models(tmp_path_factory):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.processors import TemplateProcessing
    from transformers import (
        DistilBertConfig, DistilBertModel, LlamaConfig, LlamaForCausalLM,
        PreTrainedTokenizerFast, ViTConfig, ViTImageProcessor, ViTModel,
    )

    root = tmp_path_factory.mktemp("tiny_models")
    vocab = {word: i for i, word in enumerate(
        "[PAD] [UNK] [CLS] [SEP] [EOS] Describe this image . small large red blue green circle square the".split()
    )}
    native = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    native.pre_tokenizer = Whitespace()
    native.post_processor = TemplateProcessing(single="[CLS] $A [SEP]",
                                               special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=native, unk_token="[UNK]",
                                       pad_token="[PAD]", cls_token="[CLS]", sep_token="[SEP]", eos_token="[EOS]")
    bert = DistilBertModel(DistilBertConfig(vocab_size=len(vocab), dim=16, hidden_dim=32,
                                         n_heads=2, n_layers=2, max_position_embeddings=32))
    bert.save_pretrained(root / "text")
    tokenizer.save_pretrained(root / "text")
    vision = ViTModel(ViTConfig(image_size=16, patch_size=4, hidden_size=16, num_hidden_layers=2,
                                num_attention_heads=2, intermediate_size=32), add_pooling_layer=False)
    vision.save_pretrained(root / "vision")
    ViTImageProcessor(size={"height": 16, "width": 16}).save_pretrained(root / "vision")
    llama = LlamaForCausalLM(LlamaConfig(vocab_size=len(vocab), hidden_size=24, intermediate_size=48,
                                       num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=2,
                                       max_position_embeddings=128, pad_token_id=0, eos_token_id=4))
    llama.save_pretrained(root / "language")
    tokenizer.save_pretrained(root / "language")
    return ModelConfig(
        vision=HubModel(id=str(root / "vision")), text=HubModel(id=str(root / "text")),
        language=HubModel(id=str(root / "language")), queries=3, projector_hidden=32, rank=2, alpha=4,
        max_length=16,
    )


@pytest.fixture
def config(tmp_path, tiny_models):
    return Config.model_validate({
        "data_root": tmp_path / "data", "run_root": tmp_path / "run", "results_root": tmp_path / "results",
        "device": "cpu", "model": tiny_models.model_dump(), "dataset": {"source": "fixture"},
        "cache": {"root": tmp_path / "cache", "shard_size": 2},
        "checkpoint": {"every": 1}, "stage1": {"epochs": 1, "batch": 2, "max_text_length": 16,
                                             "similarity": "query_max"},
        "stage2": {"epochs": 2, "batch": 3, "accumulation": 2},
        "generation": {"max_new_tokens": 3}, "evaluation": {"batch": 2, "benchmark_images": 1},
    })


@pytest.fixture
def prepared(config):
    from PIL import Image
    from vlm_v2.data import prepare_split, SPLITS

    def rows(dataset, split, seed):
        offset = SPLITS.index(split) * 20
        return iter([
            {"image": Image.new("RGB", (16, 16), (offset + index, 15, 30)),
             "captions": ["small red circle", "large blue square", "small green square",
                          "the red square", "the small circle"]}
            for index in range(3)
        ]), "fixture-revision"

    for split in SPLITS:
        prepare_split(config, split, rows)
    return config
