# Colab and cloud execution

| Notebook | Purpose |
|---|---|
| [00 Colab setup](../notebooks/00_colab_setup.ipynb) | Mount Drive, verify GPU and software, prepare the dataset, and run CPU fixture tests |
| [01 Stage 1 training](../notebooks/01_stage1_training.ipynb) | Cache ViT features, run smoke and production alignment, evaluate retrieval, and export Q-Former |
| [02 Stage 2 training](../notebooks/02_stage2_training.ipynb) | Verify alignment, train both phases, inspect validation curves, and export a ZIP |
| [03 Evaluation](../notebooks/03_evaluation.ipynb) | Score V1 and V2 on one manifest, test visual grounding, plot measured metrics, and export results |
| [04 Inference demo](../notebooks/04_inference_demo.ipynb) | Caption uploaded and test images, try decoding settings, and optionally open Gradio |
| [05 End-to-end pipeline](../notebooks/05_end_to_end_pipeline.ipynb) | Prepare, cache, train both stages, evaluate, and export in one notebook |

1. Make the source files available on your GitHub branch. Open notebook 05 in Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Set `BRANCH` if the changes are on a branch other than the repository default. Change `CONFIG_NAME` to `"smoke"` for an end-to-end trial. The default `"colab_t4"` profile uses full Flickr8k.
3. Run the notebook cells in order and authorize Drive mounting. The setup uses the existing CUDA PyTorch installation and installs the VLM and evaluation dependencies. If needed, add a read token named `HF_TOKEN` in Colab Secrets.
4. To resume after a disconnect, reopen the same notebook, use the same paths and settings, and run the cells again. With `PERSIST_CACHE = True`, completed ViT shards are copied back to the local SSD before training. Unfinished shards from a disconnected local runtime are regenerated. Scratch cache storage is under `/content/vlm-cache`. Drive persists manifests, checkpoint snapshots, run logs, evaluation and exports.
5. Set `DOWNLOAD_ARCHIVE = True` to download the inference archive through the notebook. It is also available in the Drive run’s `exports` directory.

### Colab cannot find `scripts/setup_colab.py`

Uploading a notebook to Colab uploads only that notebook. The setup cell clones the Python source from GitHub. If the V2 files are still local, stage and publish the source from the repository root in PowerShell.

```powershell
git add -- .githooks .gitignore README.md app.py configs docs notebooks pyproject.toml 'requirements*.txt' scripts tests/v2 vlm_v2 data/test/captions.csv results/v1_baseline.json results/v1/metrics.json
.\.venv\Scripts\python.exe scripts/check_staged.py
git diff --cached --stat
git commit -m "Add VLM V2 training and Colab pipeline"
git push origin HEAD
```

Set `BRANCH` to the branch you pushed and `UPDATE_REPO = True`, then rerun the setup cell. The notebook checks whether the selected checkout has the V2 setup script and configuration before it installs dependencies.

A complete FP16 ViT feature cache for 8,000 images occupies about 2.42 GB for tensor values, plus shard metadata. Retained optimizer checkpoints can add several gigabytes. For a modest Drive quota, disable `PERSIST_CACHE` and keep the active cache on the runtime disk. Choose sample limits and paths before starting a run.

## Other CUDA hosts

Install and verify CUDA PyTorch on the host, then run the same pipeline commands from the repository root.

```bash
python scripts/setup_colab.py
python -m scripts.run_pipeline --config configs/colab_t4.yaml \
  --set run_root=/mnt/persistent/vlm/run \
  --set data_root=/mnt/persistent/vlm/data \
  --set cache.root=/scratch/vlm/cache \
  --set results_root=/mnt/persistent/vlm/results --archive
```

## Optional Hugging Face Spaces deployment

Create a Gradio Space, add the VLM source and requirements, and install the app dependencies from [requirements-app.txt](../requirements-app.txt). Host the export on a model repository or attached persistent storage, then load its local path in a Space entry point with `build_app({"V2": path}).queue().launch()`. Use a Space secret to download from a private model repository. Provide inference assets through the model repository or storage so the Space source repository remains small.
