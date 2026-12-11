# Evaluation protocol

The caption evaluator generates one hypothesis per test image. It evaluates it against all five reference captions. The result stores the exact evaluated record fingerprint, decoding settings, random seed, package versions, reference counts, and latency. The V1 CSV can be matched by original dataset row and first caption, or by a unique first-caption match. Use the same subset flag for both models to reconstruct the historical 100-image test subset. The normal shared-manifest comparison uses the complete test split.

| Metric | Implementation |
|---|---|
| BLEU-1 through BLEU-4 | NLTK corpus BLEU with equal n-gram weights up to the named order and method 1 smoothing. Lowercase WordPunct tokens, scores in `[0, 1]`. |
| METEOR | NLTK METEOR on lowercase WordPunct tokens, averaged over images. WordNet is required for synonym matching. |
| ROUGE-L | `rouge-score` stemmed F1, maximum over an image’s references and mean over images. |
| CIDEr | `pycocoevalcap` CIDEr scorer with lowercase WordPunct tokens joined by spaces, corpus reference document frequencies, native score scale. |
| SPICE | Optional `pycocoevalcap` Java scorer using raw captions. Enable with `--set evaluation.spice=true`. Missing dependencies give an unavailable value. |
| Retrieval | Full selected split, stable image IDs and all captions. Image-to-text is correct if any matching reference is retrieved. Text-to-image matches each caption to its image. |
| Teacher-forced loss | Token-weighted loss over all reference captions, using the same prompt and masks as Stage 2. V2 also reports the best checkpoint’s validation perplexity. |

A 10-image smoke run uses `--set evaluation.limit=10`. Use 100 for development and the configured full split for a report. Inference latency includes loading, image encoding, time to first token from image input, decoding time and throughput. CUDA peak memory and process RSS are recorded where available. First-token streaming is available with cached non-beam modes.

## Visual grounding

The correct, zeroed, and shuffled conditions operate on projected visual prefixes. Shuffling uses a seeded derangement, so every image receives a different image’s prefix. An optional mean-prefix condition uses `--set evaluation.mean_visual=true`. Each condition uses identical target captions, prompt, decoding settings and sampling seed. The evaluator reports per-condition caption metrics and teacher-forced loss, plus token sequence similarity to the correct-condition prediction. Zeroed prefixes fall outside the training distribution. Check aggregate correct-versus-shuffled outcomes, alongside individual predictions, when interpreting image conditioning.

## Run both models

```bash
python -m vlm_v2.cli --config configs/full_flickr8k.yaml cache --split test
python -m vlm_v2.cli --config configs/full_flickr8k.yaml evaluate --source checkpoints --legacy-test data/test
python -m vlm_v2.cli --config configs/full_flickr8k.yaml evaluate --legacy-test data/test
python -m vlm_v2.cli --config configs/full_flickr8k.yaml compare
python -m vlm_v2.cli --config configs/full_flickr8k.yaml plots --evaluation
```

Each evaluation writes `results/<v1|v2>/metrics.json` and `predictions.csv`. Comparison writes `results/comparison.csv` and `results/comparison.md` after validating that the recorded protocols match. Run both evaluations on the same hardware for a latency comparison. Training and evaluation figures use saved measurements. The historical one-reference scores are recorded in [the V1 baseline](../results/v1_baseline.json).

## Measured V1 five-reference run

The CPU run evaluated the 100 historical test image identities with 500 references and greedy decoding up to 40 new tokens. Image-to-text Recall@1 was 0.390 and text-to-image Recall@1 was 0.318. The full metric and ablation results are in [the V1 run summary](../results/v1/metrics.json). The historical V1 captions were matched to the original Flickr8k records. The evaluator preprocessed the RGB images from the pinned source manifest.

```bash
python -m vlm_v2.cli --config configs/full_flickr8k.yaml --set data_root=artifacts/v1-protocol --set dataset.test=100 prepare --split test
python -m vlm_v2.cli --config configs/full_flickr8k.yaml --set data_root=artifacts/v1-protocol --set cache.root=artifacts/v1-protocol-cache --set cache.dtype=float32 --set device=cpu cache --split test
python -m vlm_v2.cli --config configs/full_flickr8k.yaml --set data_root=artifacts/v1-protocol --set cache.root=artifacts/v1-protocol-cache --set cache.dtype=float32 --set device=cpu --set evaluation.batch=10 --set evaluation.benchmark_images=3 evaluate --source checkpoints --legacy-test data/test
```
