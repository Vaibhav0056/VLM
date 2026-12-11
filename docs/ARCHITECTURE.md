# Architecture

## Three Q-Former designs

| Component | Official BLIP-2 | Upstream `avbiswas/vlm` | Historical V1 |
|---|---|---|---|
| Initialization | BERT-base components with newly initialized cross-attention | DistilBERT-base-uncased embeddings and all six Transformer blocks, unit-normal learned queries | Randomly initialized custom weights, queries scaled by 0.02 |
| Vision conditioning | Cross-attention every other block | Additional visual block after zero-based DistilBERT layers 1, 3 and 5 | Cross-attention inside each of two pre-norm blocks |
| Stage 1 | Image-text contrastive, matching and image-grounded generation | Unimodal attention with shared DistilBERT weights, mean query embeddings and CLS text embeddings, symmetric contrastive loss at temperature 0.07 | Frozen separate DistilBERT and mean pooling on both paths |

BLIP-2 architecture and objectives follow the original paper. [Li et al., ICML 2023](https://proceedings.mlr.press/v202/li23q.html)

The inspected upstream tree has no license file. V2 is an independent implementation based on inspection of upstream model, training, dataset, retrieval, inference and dependency code. The upstream Stage 2 uses a ReLU projector, inserts the image embeddings between a chat prefix and the assistant tokens, and fine-tunes the Q-Former immediately. V2 uses a GELU projector, image-prefix placement, and an explicit caption prompt shared by training and decoding. [Pinned upstream tree and source](https://github.com/avbiswas/vlm/tree/1330aac8661a4963b4f4194f2054c300fe164a08)

## V2 tensor flow

1. ViT preprocessing converts images to normalized RGB tensors of shape `B × 3 × 224 × 224`. The frozen patch-16 backbone returns `B × 197 × 768` from its last hidden state, including CLS.
2. The image branch expands the learned `1 × 32 × 768` queries. Each copied DistilBERT layer applies its original self-attention, residuals, layer norms and FFN. After every second layer a new visual block applies cross-attention, a residual and layer norm, a four-times-width GELU FFN, and a second residual and normalization. The visual key padding mask excludes unavailable tokens.
3. The text branch runs the same DistilBERT weights with the regular tokenizer and padding attention mask. Its first token is the caption representation. Independent image and text passes implement upstream unimodal block-diagonal attention without constructing joint masks. The Stage 1 task uses that unimodal path throughout.
4. The projector transforms each query through `768 → 1024 → 576` with GELU for the default SmolLM. ViT, DistilBERT and language widths come from loaded configurations and embeddings.
5. The language model sees `[visual prefix, prompt, caption, EOS]`. Causal masking and the one-token label shift are handled by Hugging Face. Visual positions, prompt positions and padding receive label `-100`.

The Q-Former initializes only its cross-attention blocks and query embeddings randomly. The loader checks missing and mismatched DistilBERT tensors. Discarded pretrained language-modeling or vision classification heads may appear as unused checkpoint keys. Stage 1 and Stage 2 checkpoints record trainable parameter counts, dimensions, and exact model revisions.

The reference-aligned profile uses upstream mean query pooling, fixed temperature, Stage 1 learning rates of `1e-5 / 1e-4`, Stage 2 rates of `1e-4 / 5e-4`, and LoRA rank 64, alpha 128 and dropout 0.1. Flickr8k and the V2 caption format make it an architecture and hyperparameter comparison. [Upstream Stage 1](https://github.com/avbiswas/vlm/blob/1330aac8661a4963b4f4194f2054c300fe164a08/vlm_train/q_former_train.py) · [Upstream Stage 2](https://github.com/avbiswas/vlm/blob/1330aac8661a4963b4f4194f2054c300fe164a08/vlm_train/lm_train.py)
