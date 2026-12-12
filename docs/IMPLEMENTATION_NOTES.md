# Implementation notes

The V2 code lives under `vlm_v2/` to preserve the repository’s educational attention, Transformer, ViT and LoRA implementations and the existing V1 scripts. The configuration/factory maps `custom_v1` to its original two-block Q-Former and `reference_v2` to a DistilBERT-backed Q-Former. A raw V1 checkpoint raises a compatibility error in the V2 loader. V1 inference can use the original scripts, the new captioning CLI, or an inference export.

| Component | File | How to extend it |
|---|---|---|
| Paths and profiles | [config.py](../vlm_v2/config.py) | Add a validated field, then override it in YAML or with `--set` |
| Vision and language | [model.py](../vlm_v2/model.py) | Set pinned public model IDs, or adjust query count, cross-attention interval and adapter targets |
| Manifests | [data.py](../vlm_v2/data.py) | Adapt row decoding for a new source while preserving stable IDs and disjoint splits |
| Cache | [cache.py](../vlm_v2/cache.py) | Add a model identity and a frozen batch encoder with an explicit output storage dtype |
| Alignment | [alignment.py](../vlm_v2/alignment.py) | Choose mean or query-max scoring and a positive mask by image ID |
| Training | [train.py](../vlm_v2/train.py) | Set the optimizer rates, phase schedule, caption selection, or checkpoint interval |
| Evaluation | [evaluate.py](../vlm_v2/evaluate.py) | Extend metrics or conditions while versioning the evaluation protocol |
| Inference and export | [inference.py](../vlm_v2/inference.py) | Use `Captioner` to preprocess batches and reuse models |

For normalized caption vectors `t[j]` and normalized image query vectors `q[i,k]`, query max uses `s[i,j] = max_k dot(q[i,k], t[j])`. The positive mask is equality of stable image identity. The loss averages log-softmax marginal negative log-likelihood in both directions. The scale `exp(log_scale)` is clamped to `[1, 100]`. Contrastive score chunks bound the intermediate `images × queries × captions` workspace. Validation gathers a single rectangular similarity matrix for whole-split ranking.

Stage 2 feeds visual-prefix embeddings into the language model. Caption labels begin after the prompt and include EOS, even when EOS is also used as padding by the tokenizer. The label and attention masks derive from actual row lengths. Stage 2 learns the projector and LoRA at every optimizer update, then learns the selected image-path Q-Former parameters after unfreezing. PEFT’s `all-linear` selection is checked and recorded. Training disables KV caching and can use configurable non-reentrant gradient checkpointing. Inference prefills the full prefix once and uses Hugging Face generation with a KV cache. A deterministic greedy loop that recomputes the prefix serves as a correctness check.

The original V1 scripts used row-aligned caches and diagonal positives. V2 associates caches and retrieval matches with stable IDs. V1 generation recomputed the language prefix per token. The new inference entry point uses cached generation for both architectures. Versioned snapshots and inference packages have separate formats. Inference exports store safetensors plus tokenizer and processor configuration, with a pinned base model and either the adapter or optional merged language weights.

## Environment and Git

The local validation environment is Windows, Python 3.14.0, PyTorch 2.15.0+cpu, Transformers 5.27.0, PEFT 0.22.0, Accelerate 1.16.0 and datasets 5.2.0. The Colab setup relies on the runtime’s installed CUDA PyTorch. Use a current CUDA runtime with PyTorch 2.9 or later. BF16 selection checks the CUDA device. PyTorch autocast and GradScaler handle T4 FP16. The standard path requires neither TorchAO nor quantization packages.

The CPU suite exercises deterministic interrupted training, Stage 2 phase transitions, shared five-reference scoring, adapter and merged exports, and notebook parsing. The real-model test checks FP32 loading and equivalence of cached and uncached scoring and greedy decoding. The original 16 demonstration scripts also ran successfully. Full V2 training and CUDA/Colab execution require a GPU run.

Training logs are written to JSONL and CSV by default. To use TensorBoard or Weights & Biases, install `tensorboard` or `wandb` and enable the corresponding top-level configuration field. Each stage stores its run identifier, environment, seed, config, and artifact index.

Large checkpoints, model weights, image directories, caches, environment files and local logs are ignored by Git. Files that were already tracked by V1 remain in the index. Enable the provided pre-commit check with `git config core.hooksPath .githooks`, or run `python scripts/check_staged.py` after staging. The hook checks staged blobs at 50 MiB and screens for common API token and private key signatures. Source, YAML, notebooks and curated result summaries can be committed normally.

## File inventory and suggested commits

- `vlm_v2/` contains the configuration, model, manifest, caching, checkpointing, training, inference, and evaluation modules. `configs/` contains smoke, quick, balanced, small, T4, full Flickr8k, reference-aligned, and Conceptual Captions profiles.
- `notebooks/` contains all six Colab entry points. `scripts/setup_colab.py` and `scripts/run_pipeline.py` supply the cloud CLI. `app.py` supplies the Gradio UI.
- `tests/v2/` contains the CPU fixture, pretrained, export, recovery, and notebook tests. `requirements*.txt` and `pyproject.toml` define setup. `scripts/check_staged.py`, `.gitignore`, and `.githooks/` cover repository hygiene.
- `README.md`, `docs/`, and `results/v1_baseline.json` document architecture, commands, protocol, and V1 measurements. Include the existing `data/test/captions.csv` when you want the historical V1 subset selector to work from GitHub.

Suggested commit subjects are `Add reference V2 model and two-stage trainer`, `Add evaluation, exports and Colab workflows`, and `Add CPU verification and record the V1 baseline`.
