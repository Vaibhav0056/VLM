# VLM · Two-stage vision–language training

A PyTorch project for training a small vision-language model to describe images. The default `balanced` profile is designed for Colab T4 training, and the exported model runs on CPU.

[Project motivation](#project-motivation) · [Train on Colab](#train-on-colab) · [Architecture](#architecture) · [Training objectives](#training-objectives) · [Repository structure](#repository-structure) · [Results](#results) · [Evaluation and inference](#evaluation-and-inference)

## Project motivation

This project explores how much visual information a small language model needs to write a caption that describes the image it was given. A pretrained vision encoder produces features for image patches, while SmolLM expects token embeddings. The model learns a bridge between those representations. A DistilBERT Q-Former selects and combines information from the image features, and a small projection network turns its output into a visual prefix SmolLM can read.

Training has two stages. First, the Q-Former learns to score matching images and captions above mismatched pairs. Then the projector and lightweight LoRA adapters help SmolLM use the visual prefix to generate a caption. Keeping the vision encoder and base language-model weights frozen makes this a smaller fine-tuning problem that can be run on a Colab T4.

A fluent caption can still describe the wrong scene. The evaluation therefore scores captions with the correct images, with images swapped across examples, and with the visual prefix zeroed. Those comparisons show how much the model relies on the image on the held-out test set.

## Results

The **balanced V2** run trained on 1,000 Flickr8k images and validated on 200. The selected Stage 2 checkpoint came from epoch 5 at 314 optimizer steps on a Tesla T4. The held-out evaluation used 100 test images, five captions per image, and greedy decoding capped at 40 new tokens. A local CPU smoke check loaded the same export and generated a caption. [V2 evaluation report](results/v2_balanced.json)

| Caption condition | BLEU-4 ↑ | METEOR ↑ | ROUGE-L ↑ | CIDEr ↑ | Teacher-forced loss ↓ |
|---|---:|---:|---:|---:|---:|
| Correct image | **0.1459** | **0.3924** | **0.4028** | **0.3854** | **2.6915** |
| Shuffled image | 0.0655 | 0.2519 | 0.2945 | 0.0872 | 3.2358 |
| Zeroed visual prefix | 0.0568 | 0.2656 | 0.3002 | 0.0886 | 3.2767 |

Shuffling image prefixes reduced CIDEr by **0.2982** and increased the loss on the same reference tokens. This measures how much the visual prefix helped on this subset. Stage 2 validation perplexity was **14.23**. At the selected checkpoint, **32.44M of 319.11M parameters** were trainable, including 21.29M Q-Former, 1.38M projector and 9.77M LoRA parameters.

| Retrieval direction | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Image → text | 48.0% | 82.0% | 87.0% |
| Text → image | 46.0% | 83.0% | 92.2% |

V1’s historical 100-image, single-reference evaluation measured BLEU-4 **0.0630** and METEOR **0.2501**. Its five-reference re-evaluation measured BLEU-4 **0.1248**, METEOR **0.3410**, ROUGE-L **0.3848** and CIDEr **0.2952**. The V1 and V2 five-reference reports have different manifest fingerprints. Evaluate both models on a shared manifest before drawing a model-to-model conclusion. [Historical V1 baseline](results/v1_baseline.json) · [V1 five-reference report](results/v1/metrics.json)

## Architecture

```mermaid
flowchart LR
    I["RGB image · 224 × 224"] --> V["Frozen ViT-Base/16 · 197 × 768"]
    V --> Q["Visual Q-Former · 32 × 768"]
    T["Reference caption"] --> B["Shared DistilBERT · CLS 768"]
    Q --> A["Stage 1 · contrastive alignment"]
    B --> A
    Q --> P["GELU projector · 768 → 1024 → 576"]
    P --> L["Stage 2 · SmolLM-135M + LoRA"]
    R["Caption prompt"] --> L
    L --> C["Generated caption"]
```

ViT returns 196 patch tokens and one CLS token. The visual branch expands 32 learned queries over the batch and passes them through six pretrained DistilBERT Transformer layers. A newly initialized visual cross-attention block follows layers 2, 4, and 6. Queries attend to each other through the shared Transformer layers and read ViT features through the added cross-attention blocks. Captions pass through the same DistilBERT weights with their text padding mask. The first text token supplies the caption representation. [Model implementation](vlm_v2/model.py)

For query states $H$ and frozen vision tokens $V$, a visual block computes

$$
U = \mathrm{LN}\!\left(H + \mathrm{MHA}(H,V,V)\right),\qquad
H' = \mathrm{LN}\!\left(U + \mathrm{FFN}(U)\right).
$$

The FFN expands to four times the hidden width, applies GELU, and projects back to 768. The caption projector is a separate 768 → 1024 → 576 MLP. The default language model consumes the resulting 32 visual embeddings as a prefix before its prompt.

| Design | V1 | V2 |
|---|---|---|
| Q-Former | Two custom pre-norm blocks | Six DistilBERT blocks with three visual cross-attention blocks |
| Stage 1 text | Separate frozen DistilBERT with mean pooling | Shared DistilBERT with CLS pooling |
| Stage 1 scoring | Mean-pooled image embeddings | Query-max cosine scoring by default, with mean pooling available |
| Stage 2 LoRA | Rank 8, alpha 16 on attention projections | Rank 32, alpha 64 on supported linear layers |
| Stage 2 visual adaptation | Frozen Q-Former | Freeze initially, then train cross-attention and queries in the balanced profile |

The V2 bridge is an independent implementation guided by the upstream DistilBERT-based Q-Former. It uses unimodal image and text passes with shared Transformer weights. The original BLIP-2 paper also trains image–text matching and image-grounded text generation during its first stage. This project uses contrastive alignment in Stage 1 and supervised caption generation in Stage 2. [Upstream implementation](https://github.com/avbiswas/vlm/tree/1330aac8661a4963b4f4194f2054c300fe164a08) · [BLIP-2 paper](https://proceedings.mlr.press/v202/li23q.html)

## Training objectives

### Stage 1 · contrastive alignment

Let $q_{ik}$ be query $k$ for image $i$ and $t_j$ the CLS embedding of caption $j$. Hats denote $L_2$ normalization. The balanced profile uses query-max similarity and a learned logit scale $a$.

$$
s_{ij} = \max_k \widehat q_{ik}^{\top}\widehat t_j,\qquad
z_{ij} = \exp\!\left(\mathrm{clip}(a,0,\log 100)\right)s_{ij}.
$$

Let $P(i)$ be the captions that belong to image $i$. The image-to-text term is the negative log of the probability assigned to all positive captions. The full loss averages this term with its text-to-image counterpart.

$$
\mathcal L_{i\to t} =
-\frac{1}{N_I}\sum_i\log
\frac{\sum_{j\in P(i)} e^{z_{ij}}}{\sum_j e^{z_{ij}}},
\qquad
\mathcal L_{\mathrm{align}} = \tfrac12\left(\mathcal L_{i\to t}+\mathcal L_{t\to i}\right).
$$

Stable image IDs define positives. During validation, retrieval ranks the complete image-by-caption score matrix. The best Stage 1 checkpoint maximizes mean recall across both directions and $K\in\{1,5,10\}$. [Alignment implementation](vlm_v2/alignment.py)

### Stage 2 · supervised caption generation

The decoder consumes the projected query prefix, the prompt, and the caption. Its causal loss supervises the caption tokens and EOS. Prefix, prompt, and padding positions use the ignore label `-100`. The best Stage 2 checkpoint minimizes token-weighted validation loss.

$$
\mathcal L_{\mathrm{caption}} =
-\frac{1}{M}\sum_{t\in\mathrm{caption+EOS}}
\log p_\theta(y_t\mid V_{\mathrm{prefix}},\mathrm{prompt},y_{<t}),
\qquad
W_{\mathrm{eff}} = W + \frac{\alpha}{r}BA.
$$

LoRA learns the low-rank factors $A$ and $B$ while keeping the base decoder weights $W$ frozen. The projector and adapters train throughout Stage 2. The balanced profile unfreezes the three visual cross-attention blocks and learned queries after epoch 1. AdamW uses separate learning rates, warmup and cosine decay. Stage 2 normalizes accumulated gradients by the actual target-token count. [Training loop](vlm_v2/train.py) · [LoRA paper](https://arxiv.org/abs/2106.09685)

## Implementation

- **Data and cache.** The pinned Flickr8k source provides five captions per image. Preparation streams separate splits, records pixel hashes and references in JSONL, and journals progress in SQLite. ViT features are cached in indexed FP16 shards by default. Cache identities include the dataset fingerprint, model revision and preprocessing. A frozen text backbone or fully frozen Q-Former can also be cached. [Dataset](https://huggingface.co/datasets/jxie/flickr8k) · [Preparation](vlm_v2/data.py) · [Cache](vlm_v2/cache.py)
- **Training and recovery.** Stage logs record loss, retrieval or perplexity, and optimizer updates. Per-stage checkpoint indexes record checksums, the best snapshot and recent progress. `--resume latest` selects the latest valid checkpoint. Reuse the same profile and path for recovery, or start a separate run for changes to the training configuration. [Checkpoint manager](vlm_v2/checkpoint.py)
- **Inference.** The language model prefills the prompt and visual prefix once and uses its key-value cache for generation. An inference export contains the Q-Former, projector, adapters, tokenizer and preprocessing configuration. It loads independently of the training checkpoint and uses the pinned base models. [Inference and export](vlm_v2/inference.py)

## Repository structure

```text
VLM/
├── app.py                       Gradio interface for loading exports and captioning images
├── configs/                     Training profiles and overrides
├── notebooks/                   Colab entry points for training and inference
├── vlm_v2/                      Active training, evaluation, and inference package
│   ├── cli.py                   Commands and end-to-end pipeline
│   ├── config.py                Profile loading and configuration validation
│   ├── data.py, cache.py        Dataset manifests and cached model features
│   ├── model.py, alignment.py   Model components, contrastive loss, and retrieval
│   ├── train.py, runtime.py     Training loops, optimizer schedule, and epoch logging
│   ├── checkpoint.py, io.py     Checkpoint indexing, resume state, and atomic writes
│   ├── evaluate.py, report.py   Caption metrics, grounding tests, plots, and summaries
│   └── inference.py             Caption generation and standalone inference exports
├── scripts/                     Shared Colab setup and staged-file checks
├── models/, training/, data/    V1 components, scripts, and dataset helpers
├── inference.py, evaluation.py V1 inference and evaluation entry points
├── tests/                       V1 demonstrations and automated V2 tests
├── results/                     Recorded V1 and V2 evaluation reports
├── requirements.txt             Python dependencies
└── pytest.ini                   Test discovery and pretrained-test marker
```

For the **training code path**, start at `run_pipeline` in [cli.py](vlm_v2/cli.py). It loads a profile, prepares the dataset and feature cache, then calls `run_stage` in [train.py](vlm_v2/train.py) for alignment and caption training. Both stages build on the components in [model.py](vlm_v2/model.py).

For the **inference code path**, [app.py](app.py), the inference notebook and the caption command use `Captioner` from [vlm_v2/inference.py](vlm_v2/inference.py). To test a change, start with the unit tests in [test_core.py](tests/v2/test_core.py) or the integrated training, resume and export tests in [test_pipeline.py](tests/v2/test_pipeline.py).

Local runs generate datasets, feature caches and training output under `artifacts/` by default. The local trained V2 export lives in `exports/v2-balanced/`, and historical V1 checkpoint weights can live under `checkpoints/`. These generated directories are ignored by Git.

## Train on Colab

Open [Train and evaluate](notebooks/train_and_evaluate.ipynb), select a GPU runtime, and run the cells from top to bottom. Set `BRANCH` if the source is on a different branch. The setup cell pulls the repository, checks the selected profile and installs dependencies while preserving the runtime’s PyTorch build. Add an optional `HF_TOKEN` through Colab Secrets if Hub authentication is needed.

| Profile | Train / validation / test images | Max epochs S1 / S2 | Stage 2 captions |
|---|---|---:|---|
| `smoke` | 32 / 16 / 16 | 1 / 2 | One rotating caption per image |
| `quick` | 500 / 100 / 50 | 3 / 2 | One rotating caption per image |
| `balanced` (default) | 1,000 / 200 / 100 | 4 / 5 | One rotating caption per image |
| `small` | 1,000 / 200 / 100 | 15 / 10 | All five captions each epoch |
| `colab_t4` or `full_flickr8k` | Full Flickr8k | 15 / 10 | All five captions each epoch |

The balanced run sees every training caption once if all five Stage 2 epochs complete. The T4 profiles use FP16 on CUDA and FP32 on CPU. The YAML files also include a [reference-aligned profile](configs/reference_aligned.yaml) and a [Conceptual Captions experiment](configs/conceptual_captions.yaml).

With `USE_DRIVE = True`, keep the same profile, sample counts and Drive path and use `RESUME = "latest"` to recover after a disconnect. To train entirely on Colab disk, set `USE_DRIVE = False`. Outputs go to `/content/vlm-artifacts` and features are cached under `/content/vlm-cache`. Download the ZIP with `DOWNLOAD_ARCHIVE = True` before Colab deletes the runtime. The final `run_summary.json` contains step statuses, epoch metrics, recorded errors and artifact paths. [Colab runtime documentation](https://research.google.com/colaboratory/faq.html#using-colab)

Use the [inference demo](notebooks/inference_demo.ipynb) to load an existing export, caption uploaded images and test visual grounding. Run individual training or evaluation steps with the CLI below.

## Local and cloud CLI

Requires Python 3.12 or later and PyTorch 2.9 or later. [requirements.txt](requirements.txt) lists the dependencies for training, evaluation, inference, the Gradio demo and tests. Run commands from the repository root.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m nltk.downloader wordnet
.\.venv\Scripts\python.exe -m pytest -q
$env:VLM_TEST_PRETRAINED = "1"
.\.venv\Scripts\python.exe -m pytest -q -m pretrained
```

On an existing CUDA runtime, use the same CLI as the notebooks. The pipeline prepares data, creates caches, trains both stages, evaluates the best caption checkpoint and packages the export.

```bash
python scripts/setup_colab.py --config configs/balanced.yaml
python -m vlm_v2.cli --config configs/balanced.yaml pipeline --resume latest --archive
```

Use `--set run_root=/persistent/path` for checkpoints and `--set cache.root=/scratch/path` for the feature cache. Individual commands include `prepare`, `verify-data --pixels`, `cache --verify`, `stage1 --resume latest`, `stage2 --resume latest` and `inspect 2 --selection best`. [CLI implementation](vlm_v2/cli.py)

## Evaluation and inference

The default evaluation uses all five references per image. BLEU and METEOR use lowercase WordPunct tokens, ROUGE-L takes the best stemmed reference F1 per image, and CIDEr uses the COCO evaluation implementation with the specified tokenization. Grounding conditions share prompts, reference captions and decoding settings. Shuffling assigns every image a different image’s visual prefix. The evaluator records the manifest fingerprint and software versions so comparisons can verify the protocol. [Evaluation implementation](vlm_v2/evaluate.py)

To compare caption quality on the same test images, prepare one test manifest and use it for both models. The following example evaluates caption metrics without Stage 1 retrieval, so the V2 export alone is sufficient.

```bash
python -m vlm_v2.cli --config configs/balanced.yaml prepare --split test
python -m vlm_v2.cli --config configs/balanced.yaml evaluate --source checkpoints --no-retrieval
python -m vlm_v2.cli --config configs/balanced.yaml evaluate --source /path/to/v2-export --no-retrieval
python -m vlm_v2.cli --config configs/balanced.yaml compare
```

Add `--legacy-test data/test` to **both** evaluation commands if you want the historical V1 subset, and prepare a full test manifest so that subset is present. For standalone captioning, export a checkpoint, then point the CLI or Gradio at the export directory.

If you have the trained balanced V2 export in `exports/v2-balanced`, use that directory as the source directly.

```bash
python -m vlm_v2.cli --config configs/balanced.yaml export --output artifacts/export --metrics artifacts/balanced-results/v2/metrics.json --archive
python -m vlm_v2.cli --set device=cpu caption path/to/image.jpg --source artifacts/export --benchmark
python app.py --v2 artifacts/export
```

Flickr8k is a small caption dataset, and generated captions can omit objects or describe unsupported details. The measured results describe the saved checkpoint and the named test subset.

Checkpoints, model exports and generated caches stay outside Git. Run `python scripts/check_staged.py` to check staged file sizes and common secret signatures before committing.

## References

- Query-based vision–language bridge inspired by Li et al., *BLIP-2*, ICML 2023. [Paper](https://proceedings.mlr.press/v202/li23q.html)
- Symmetric image–text alignment follows the contrastive setup described by Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, 2021. [Paper](https://arxiv.org/abs/2103.00020)
- Low-rank adaptation follows Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021. [Paper](https://arxiv.org/abs/2106.09685)
- V2’s DistilBERT-based query bridge draws on Abhishek Biswas’s `avbiswas/vlm` at commit `1330aac8661a4963b4f4194f2054c300fe164a08`. [Source](https://github.com/avbiswas/vlm/tree/1330aac8661a4963b4f4194f2054c300fe164a08)
