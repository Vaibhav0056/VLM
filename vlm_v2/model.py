from contextlib import nullcontext

import torch
from torch import nn
from torch.nn import functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DistilBertModel, ViTImageProcessor, ViTModel

from models.projector import MLPProjector
from models.q_former import QFormer


class CrossBlock(nn.Module):
    def __init__(self, width, vision_width, heads, dropout):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True,
                                               kdim=vision_width, vdim=vision_width)
        self.attention_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))
        self.output_norm = nn.LayerNorm(width)

    def forward(self, queries, visual, mask=None):
        key_padding = None if mask is None else ~mask.bool()
        if key_padding is not None and key_padding.all(dim=-1).any():
            raise ValueError("Each image must expose at least one visual token")
        attended = self.attention(queries, visual, visual, key_padding_mask=key_padding,
                                  need_weights=False)[0]
        hidden = self.attention_norm(queries + attended)
        return self.output_norm(hidden + self.ffn(hidden))


class ReferenceQFormer(nn.Module):
    def __init__(self, backbone, vision_width, config):
        super().__init__()
        self.backbone = backbone
        self.width = backbone.config.dim
        self.queries = nn.Parameter(torch.randn(1, config.queries, self.width))
        self.cross = nn.ModuleDict({
            str(index): CrossBlock(self.width, vision_width, backbone.config.n_heads, config.cross_dropout)
            for index in range(len(backbone.transformer.layer))
            if (index + 1) % config.cross_every == 0
        })
        if not self.cross:
            raise ValueError("cross_every exceeds the DistilBERT depth")

    def encode_image(self, visual, mask=None):
        hidden = self.queries.expand(visual.shape[0], -1, -1)
        for index, layer in enumerate(self.backbone.transformer.layer):
            output = layer(hidden)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
            if str(index) in self.cross:
                hidden = self.cross[str(index)](hidden, visual, mask)
        return hidden

    def encode_text(self, ids, mask):
        return self.backbone(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]

    def forward(self, visual, ids, text_mask, visual_mask=None):
        # Independent passes are equivalent to block-diagonal unimodal attention.
        return self.encode_image(visual, visual_mask), self.encode_text(ids, text_mask)

    def parameter_groups(self):
        return {"pretrained": list(self.backbone.parameters()), "cross": list(self.cross.parameters()),
                "queries": [self.queries]}


def make_qformer(config, vision_width, *, pretrained=True):
    if config.architecture == "custom_v1":
        if vision_width != 768 or config.queries != 32:
            raise ValueError("Historical custom_v1 checkpoints require width 768 and 32 queries")
        return QFormer()
    text = config.text
    bert_config = AutoConfig.from_pretrained(text.id, **text.kwargs())
    if bert_config.model_type != "distilbert":
        raise ValueError("reference_v2 requires a DistilBERT backbone")
    bert_config.dropout = config.dropout
    bert_config.attention_dropout = config.dropout
    if pretrained:
        bert, info = DistilBertModel.from_pretrained(
            text.id, config=bert_config, dtype=torch.float32, output_loading_info=True, **text.kwargs()
        )
        problems = {key: info.get(key) for key in ("missing_keys", "mismatched_keys", "error_msgs")
                    if info.get(key)}
        if problems:
            raise ValueError(f"DistilBERT weights did not load completely: {problems}")
    else:
        bert = DistilBertModel(bert_config)
    return ReferenceQFormer(bert, vision_width, config)


class VisionEncoder(nn.Module):
    def __init__(self, model, processor):
        super().__init__()
        self.model = model.requires_grad_(False).eval()
        self.processor = processor
        self.width = model.config.hidden_size

    @classmethod
    def load(cls, config, processor_path=None):
        model = ViTModel.from_pretrained(config.id, add_pooling_layer=False, dtype=torch.float32, **config.kwargs())
        processor = ViTImageProcessor.from_pretrained(
            processor_path or config.id, **({} if processor_path else config.kwargs())
        )
        return cls(model, processor)

    @torch.no_grad()
    def forward(self, pixels):
        return self.model.eval()(pixel_values=pixels).last_hidden_state

    def encode(self, images, device):
        pixels = self.processor(images=images, return_tensors="pt")["pixel_values"]
        return self(pixels.to(device))


def language_model(config, *, adapters=True, merged=None):
    if merged is None:
        llm = AutoModelForCausalLM.from_pretrained(config.language.id, dtype=torch.float32,
                                                 **config.language.kwargs())
    else:
        llm = AutoModelForCausalLM.from_pretrained(merged, dtype=torch.float32)
    llm.requires_grad_(False)
    llm.config.use_cache = False
    if not adapters:
        return llm, []
    policy = LoraConfig(r=config.rank, lora_alpha=config.alpha, lora_dropout=config.lora_dropout,
                        target_modules=config.lora_targets, task_type=TaskType.CAUSAL_LM, bias="none",
                        revision=config.language.revision)
    llm = get_peft_model(llm, policy)
    targets = [name for name, module in llm.named_modules() if hasattr(module, "lora_A") and module.lora_A]
    if not targets or any("lm_head" in target.split(".") for target in targets):
        raise ValueError(f"Unexpected LoRA target modules: {targets}")
    if config.gradient_checkpointing:
        llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return llm, targets


class CaptionTokens:
    def __init__(self, tokenizer, config):
        self.tokenizer = tokenizer
        self.prompt = tokenizer.encode(config.prompt, add_special_tokens=False)
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else self.eos
        self.capacity = config.max_length - len(self.prompt) - 1
        if not self.prompt or self.eos is None or self.capacity < 1:
            raise ValueError("Prompt and EOS must leave space for at least one caption token")

    def batch(self, captions, device):
        rows = [self.prompt + self.tokenizer.encode(caption, add_special_tokens=False)[:self.capacity]
                + [self.eos] for caption in captions]
        width = max(map(len, rows))
        ids = torch.full((len(rows), width), self.pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        labels = torch.full_like(ids, -100)
        for index, row in enumerate(rows):
            ids[index, :len(row)] = torch.tensor(row, device=device)
            mask[index, :len(row)] = 1
            labels[index, len(self.prompt):len(row)] = ids[index, len(self.prompt):len(row)]
        return ids, mask, labels


class CaptionModel(nn.Module):
    def __init__(self, qformer, llm, tokenizer, config, *, projector=None):
        super().__init__()
        self.qformer = qformer
        self.llm = llm
        self.tokens = CaptionTokens(tokenizer, config)
        self.projector = projector if projector is not None else MLPProjector(
            qformer.width, config.projector_hidden, llm.get_input_embeddings().embedding_dim
        )

    def visual_prefix(self, visual, cached_queries=False):
        frozen = not any(parameter.requires_grad for parameter in self.qformer.parameters())
        if cached_queries and not frozen:
            raise ValueError("Cached queries require a frozen Q-Former")
        with torch.no_grad() if frozen else nullcontext():
            if cached_queries:
                queries = visual
            elif isinstance(self.qformer, ReferenceQFormer):
                queries = self.qformer.encode_image(visual)
            else:
                queries = self.qformer(visual)
        return self.projector(queries)

    def inputs(self, prefix, ids, mask):
        text = self.llm.get_input_embeddings()(ids)
        embeddings = torch.cat((prefix.to(text.dtype), text), dim=1)
        visible = torch.cat((mask.new_ones(prefix.shape[:2]), mask), dim=1)
        return embeddings, visible

    def loss(self, prefix, captions):
        ids, mask, labels = self.tokens.batch(captions, prefix.device)
        embeddings, visible = self.inputs(prefix, ids, mask)
        labels = torch.cat((labels.new_full(prefix.shape[:2], -100), labels), dim=1)
        output = self.llm(inputs_embeds=embeddings, attention_mask=visible, labels=labels, use_cache=False)
        return output.loss, int((labels[:, 1:] != -100).sum())

    @torch.inference_mode()
    def reference_loss(self, prefix, references):
        """Score caption alternatives while prefilling each image and prompt once."""
        device = prefix.device
        captions = [caption for group in references for caption in group]
        counts = torch.tensor([len(group) for group in references], device=device)
        owners = torch.arange(len(references), device=device).repeat_interleave(counts, output_size=len(captions))
        ids, mask, labels = self.tokens.batch(captions, device)
        prompt_width = len(self.tokens.prompt)
        prompt_ids = torch.tensor(self.tokens.prompt, device=device).expand(len(references), -1)
        embeddings, prefix_mask = self.inputs(prefix, prompt_ids, torch.ones_like(prompt_ids))
        prefill = self.llm(inputs_embeds=embeddings, attention_mask=prefix_mask, use_cache=True,
                           logits_to_keep=1)
        cache = prefill.cache
        if not hasattr(cache, "batch_select_indices"):
            mean, count = self.loss(prefix[owners], captions)
            return mean * count, count
        cache.batch_select_indices(owners)
        continuation = ids[:, prompt_width:-1].contiguous()
        logits = prefill.logits[owners, -1:]
        if continuation.shape[1]:
            visible = torch.cat((prefix_mask[owners], mask[:, prompt_width:-1]), dim=1)
            next_tokens = self.llm(input_ids=continuation, attention_mask=visible,
                                   cache=cache, use_cache=True).logits
            logits = torch.cat((logits, next_tokens), dim=1)
        targets = labels[:, prompt_width:]
        valid = targets != -100
        return F.cross_entropy(logits[valid].float(), targets[valid], reduction="sum"), int(valid.sum())

    @torch.inference_mode()
    def decode(self, prefix, settings, *, streamer=None):
        ids = torch.tensor(self.tokens.prompt, device=prefix.device).expand(prefix.shape[0], -1)
        embeddings, visible = self.inputs(prefix, ids, torch.ones_like(ids))
        options = settings.model_dump()
        if not settings.do_sample:
            for key in ("temperature", "top_k", "top_p"):
                options[key] = None
        if not settings.use_cache:
            if settings.do_sample or settings.num_beams != 1 or streamer is not None:
                raise ValueError("Uncached decoding supports greedy decoding only")
            generated = self.uncached_greedy(embeddings, visible, settings)
        else:
            generated = self.llm.generate(
                inputs_embeds=embeddings, attention_mask=visible,
                eos_token_id=self.tokens.eos, pad_token_id=self.tokens.pad,
                streamer=streamer, **options
            )
        captions = self.tokens.tokenizer.batch_decode(generated, skip_special_tokens=True)
        return [caption.strip() for caption in captions], generated

    def uncached_greedy(self, embeddings, mask, settings):
        finished = torch.zeros(embeddings.shape[0], dtype=torch.bool, device=embeddings.device)
        generated = []
        for _ in range(settings.max_new_tokens):
            logits = self.llm(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).logits[:, -1].clone()
            if generated and settings.repetition_penalty != 1:
                previous = torch.stack(generated, dim=1)
                scores = logits.gather(1, previous)
                penalty = settings.repetition_penalty
                logits.scatter_(1, previous, torch.where(scores < 0, scores * penalty, scores / penalty))
            token = logits.argmax(dim=-1).masked_fill(finished, self.tokens.pad)
            generated.append(token)
            finished |= token == self.tokens.eos
            if finished.all():
                break
            embeddings = torch.cat((embeddings, self.llm.get_input_embeddings()(token[:, None])), dim=1)
            mask = torch.cat((mask, mask.new_ones((mask.shape[0], 1))), dim=1)
        return torch.stack(generated, dim=1)


def load_tokenizer(config, path=None):
    return AutoTokenizer.from_pretrained(path or config.id, **({} if path else config.kwargs()))
