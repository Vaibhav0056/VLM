# Vision-language captioning with a pretrained Q-Former

This repository studies how a frozen vision encoder can condition a small language model for image captioning. V1 is the original educational implementation. V2 adds a trainable DistilBERT bridge, reproducible Flickr8k manifests, sharded feature caches, resume checkpoints, multi-reference evaluation, and Colab training.

| Configuration | Historical V1 | V2 Colab T4 |
|---|---|---|
| Vision encoder | Frozen ViT-Base/16 | Frozen ViT-Base/16, 197 tokens including CLS |
| Q-Former | 2 custom pre-norm blocks, 18,929,664 parameters | 6 pretrained DistilBERT blocks, 3 new visual cross-attention blocks |
| Queries | 32 | 32 |
| Stage 1 text | Separate frozen DistilBERT, masked mean | Shared trainable DistilBERT, CLS |
| Stage 1 objective | Mean-pooled bidirectional CLIP loss | Bidirectional query-max contrastive loss, learnable temperature |
| Caption model | SmolLM-135M-Instruct | SmolLM-135M-Instruct |
| LoRA | Rank 8, alpha 16, attention projections | Rank 32, alpha 64, supported linear layers |
| Stage 2 Q-Former | Frozen | Frozen first epoch, then cross-attention and queries unfrozen |
| Physical batches | 32 / 8 | 16 / 4, with Stage 2 accumulation of 4 |
| Flickr8k train / validation / test | 1,000 / 200 / 100 | Full official splits, with smoke and small profiles |
| Caption references | 1 per image in the historical evaluation | 5 per image |

```mermaid
flowchart LR
    I["RGB image · 224 × 224"] --> V["Frozen ViT · 197 × 768"]
    V --> Q["DistilBERT Q-Former · 32 × 768"]
    T["Flickr8k caption"] --> B["Shared DistilBERT · CLS 768"]
    Q --> A["Stage 1 contrastive alignment"]
    B --> A
    Q --> P["GELU projector · 768 → 1024 → 576"]
    P --> L["Stage 2 SmolLM + LoRA"]
    R["Caption prompt"] --> L
    L --> C["Generated caption"]
```

V2 independently implements the architecture in Abhishek Biswas’s reference repository at commit `1330aac8661a4963b4f4194f2054c300fe164a08`. See [Architecture](docs/ARCHITECTURE.md) for initialization, differences from BLIP-2, and the reference-aligned profile. [Pinned upstream source](https://github.com/avbiswas/vlm/tree/1330aac8661a4963b4f4194f2054c300fe164a08)

## Local Windows setup

Python 3.12 or later is required. Install the CPU build of PyTorch before installing the project requirements.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet
.\.venv\Scripts\python.exe -m pytest -q
$env:VLM_TEST_PRETRAINED = "1"
.\.venv\Scripts\python.exe -m pytest -q -m pretrained
```

The default test suite uses tiny locally constructed ViT, DistilBERT and Llama models. The opt-in test loads the pinned ViT, DistilBERT and SmolLM checkpoints and checks real-model CPU inference. The original examples can still be run from the repository root with `python -m tests.test_qformer` or `python -m tests.test_vit`.

## Google Colab

Open [05 End-to-end pipeline](notebooks/05_end_to_end_pipeline.ipynb) in Colab, select a GPU runtime, and run the cells in order. The notebook defaults to `CONFIG_NAME = "balanced"` for 1,000 training images, up to 4 Stage 1 epochs, and up to 5 Stage 2 epochs with rotating captions. Choose `"quick"` for 500 training images, `"smoke"` for a short pipeline check, or `"colab_t4"` for full Flickr8k. Keep the same profile and Drive path when resuming. See the [Colab guide](docs/COLAB_GUIDE.md) for all six notebooks and the equivalent CUDA commands.

## Training from the command line

Run from the repository root. Install a CUDA-capable PyTorch build on cloud instances.

```bash
python scripts/setup_colab.py
python -m vlm_v2.cli --config configs/colab_t4.yaml prepare
python -m vlm_v2.cli --config configs/colab_t4.yaml verify-data
python -m vlm_v2.cli --config configs/colab_t4.yaml cache
python -m vlm_v2.cli --config configs/colab_t4.yaml stage1 --resume latest
python -m vlm_v2.cli --config configs/colab_t4.yaml stage2 --resume latest
python -m vlm_v2.cli --config configs/colab_t4.yaml evaluate
python -m vlm_v2.cli --config configs/colab_t4.yaml export --output artifacts/export --metrics results/v2/metrics.json --archive
```

Run the entire workflow with `python -m scripts.run_pipeline --config configs/colab_t4.yaml --archive`. Override YAML fields with repeated `--set KEY=VALUE` arguments before the command. Use `--set run_root=/path/to/persistent/storage` for checkpoint persistence and `--set cache.root=/path/to/local/ssd` for feature caching. Read [Training and resume](docs/TRAINING.md) for checkpoint layout and profile settings.

## Captioning

```bash
python -m vlm_v2.cli --set device=cpu caption sample.png --source artifacts/export --benchmark
python -m vlm_v2.cli --set generation.num_beams=3 caption path/to/images --source artifacts/export --batch 4
python -m vlm_v2.cli --set generation.do_sample=true --set generation.top_p=0.9 caption sample.png --source artifacts/export
python -m pip install -r requirements-app.txt
python app.py --v2 artifacts/export --v1 checkpoints
```

`inference.py` remains the V1 entry point. The new CLI also loads the historical V1 checkpoint directory directly. The image captioning demo exposes both versions when paths are provided. See [Colab and deployment](docs/COLAB_GUIDE.md) for Hugging Face Spaces.

## Results

[Historical V1 baseline](results/v1_baseline.json) records the previously measured training and single-reference evaluation, including BLEU-1 **0.3451**, BLEU-4 **0.0630**, METEOR **0.2501**, and ROUGE-L **0.3025** on 100 test images. The historical scores use one reference. Use the [shared five-reference protocol](docs/EVALUATION.md) for model comparisons. V2 scores and comparison plots require a trained V2 checkpoint and an actual evaluation run.

The model was designed for caption generation. Captions may miss objects or actions and can include unsupported details. Flickr8k is small, and test results reflect its image and caption distribution. Follow-up experiments can compare pooled and query-level alignment, progressive unfreezing, and the effect of larger, independently curated caption datasets.

The [V1 five-reference run](results/v1/metrics.json) evaluated the same 100 historical image identities on CPU. It measured BLEU-4 **0.1248**, METEOR **0.3410**, ROUGE-L **0.3848**, and CIDEr **0.2952** with the correct image prefixes. Teacher-forced loss was **3.0285** with correct prefixes, **3.4488** with shuffled prefixes, and **3.9262** with zeroed prefixes.

## Repository guide

- [Architecture](docs/ARCHITECTURE.md)
- [Training and checkpointing](docs/TRAINING.md)
- [Colab and deployment](docs/COLAB_GUIDE.md)
- [Evaluation and grounding](docs/EVALUATION.md)
- [Implementation notes and tested environment](docs/IMPLEMENTATION_NOTES.md)
