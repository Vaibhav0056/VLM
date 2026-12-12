# Dataset, training and checkpointing

## Profiles

| Profile | Split limits | Precision on GPU | Stage 2 |
|---|---|---|---|
| `smoke` | 32 / 16 / 16 | FP16 | 2 epochs, rotated captions |
| `quick` | 500 / 100 / 50 | FP16 | 2 epochs, rotated captions and cross-attention unfreezing |
| `balanced` | 1,000 / 200 / 100 | FP16 | Up to 5 epochs, rotated captions and cross-attention unfreezing after epoch 1 |
| `small` | 1,000 / 200 / 100 | FP16 | All caption pairs |
| `colab_t4` | Full | FP16 | All pairs, cross-attention and query unfreezing |
| `full_flickr8k` | Full | BF16 if available, FP16 otherwise | All pairs, full image-path Q-Former unfreezing |
| `reference_aligned` | Full | BF16 if available, FP16 otherwise | All pairs, image-path Q-Former trainable from epoch 1 |

All profiles run in FP32 on CPU. The end-to-end notebook defaults to `balanced`, which runs up to 4 Stage 1 epochs. Its Stage 2 schedule visits each training caption once if all five epochs complete. The full profiles default to 15 Stage 1 epochs and 10 Stage 2 epochs, each with patience 3. Optimizer and precision settings live in [the configuration schema](../vlm_v2/config.py). Syntax such as `--set stage2.accumulation=8` applies a validated override.

## Data and caching

The pinned Flickr8k schema contains an `image` column and `caption_0` through `caption_4`. A source image is decoded once, converted to RGB and stored as a lossless PNG. Its identifier hashes RGB pixels and dimensions. Preparation streams a named split and commits each valid image to an SQLite journal, so a retry can replay the deterministic stream and skip committed rows. The JSONL manifests include IDs, relative paths, captions, source revisions and split names. Cross-split duplicates are skipped and recorded in preparation output. Use `verify-data --pixels` to recompute RGB hashes.

The ViT cache stores FP16 by default. Shards are indexed by image ID, and cache identities contain the dataset fingerprint, feature model and revision, preprocessing parameters, split and dtype. The index records feature dimensions. `cache` repairs missing or invalid shards and `cache --verify` checks them. A different model or dataset creates a separate cache identity. Use immutable revisions when customizing pretrained inputs.

`stage1.freeze_text_weights=true` freezes the shared DistilBERT backbone and enables a per-caption CLS cache. `cache.cache_queries=true` with `stage2.unfreeze=none` enables an image-query cache tied to the Stage 1 checkpoint hash. The default progressive schedule streams frozen ViT features and runs Q-Former during training.

Conceptual Captions is a separate experiment. Run `python -m vlm_v2.cli --config configs/conceptual_captions.yaml prepare` to prepare the public unlabeled train and validation splits. Use separate experiment paths and skip test evaluation in the pipeline with `--skip evaluate`. Configure `dataset.url_column`, `dataset.caption_column` and `dataset.splits.<name>` in YAML for a different source schema. The downloader validates HTTP(S) destinations and redirects, enforces retry and size limits, filters decoding errors, and reports the actual successful count. [Conceptual Captions dataset schema](https://huggingface.co/datasets/google-research-datasets/conceptual_captions)

## Objectives and optimization

Stage 1 compares L2-normalized image and caption representations in FP32. Query-max scores use the highest cosine similarity among an image’s queries for each caption. Mean similarity first pools queries, then computes cosine similarity. The symmetric loss averages the image-to-text and text-to-image cross entropy. With multiple positives the loss uses the log-sum-exp of all matching entries. Caption rotation visits each reference across epochs. Gradient accumulation adds gradients from separate contrastive batches, each with its own negative pool.

Retrieval evaluates all captions in a split against all images in that split. The best Stage 1 snapshot maximizes the average of six validation Recall@K values. The best Stage 2 snapshot minimizes token-weighted validation loss. In Stage 2, accumulation weights each microbatch by its number of target tokens and normalizes by the actual group size, including the final incomplete group.

AdamW uses named groups and warmup plus cosine decay. In Stage 2 the scheduler knows the three groups from the beginning. A frozen Q-Former has no gradients or optimizer state updates. Unfreezing changes its gradient flags while preserving the projector and LoRA optimizer state. Full unfreezing applies to the image path including the shared Transformer layers. The embedding table is used by the Stage 1 text path.

## Run layout and recovery

```text
run_root/
  stage1/
    index.json
    step-XXXXXXXX-YYYYYYYY.pt
    run.json
    epochs.jsonl
    epochs.csv
  stage2/
    index.json
    step-XXXXXXXX-YYYYYYYY.pt
    run.json
    epochs.jsonl
    epochs.csv
  plots/
  exports/
  pipeline.json
```

Snapshots are written at optimizer-step intervals and epoch boundaries. Each stage index tracks checksums for the retained snapshots and its best checkpoint. `--resume latest` selects the newest valid snapshot, falling back to a retained predecessor if the latest file is damaged. `--resume PATH` reads an explicit snapshot. Use a new `run_root` for changes to the dataset, architecture, training schedule, or precision. To branch an existing run into a separate run directory, copy the entire stage directory so both latest and best indices remain available. Run one training process per stage directory.

Checkpoints include epoch and batch offset, optimizer and mini-batch steps, phase, validation and early-stopping state, accumulated training metrics, RNG state, model weights, optimizer, scaler, and scheduler. A mid-epoch resume reproduces the data order and starts at the next accumulation group. Bitwise reproducibility depends on matching kernels, software, and hardware. Repeated driver runs skip stages whose latest snapshot records completion. Stage 2 starts from the best Stage 1 checkpoint unless an explicit `--stage1 PATH` is supplied. The `inspect` command prints the file path, epoch, phase, dimensions, and selected metric.
