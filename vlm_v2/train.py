import math
import time
import warnings
from itertools import islice
from uuid import uuid4

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from tqdm.auto import tqdm

from .alignment import AlignmentModel, recall, similarities, symmetric_loss
from .cache import query_cache, text_cache, vision_cache
from .checkpoint import Checkpoints, read_checkpoint, restore_rng, rng_state
from .data import epoch_pairs, fingerprint, read_manifest, verify
from .io import digest, file_digest
from .model import CaptionModel, VisionEncoder, language_model, load_tokenizer, make_qformer
from .runtime import Tracking, cosine_schedule, counts, device_for, git_head, hardware, log_epochs, precision_for, seed_all

QFORMER_CONFIG_FIELDS = ("architecture", "vision", "text", "queries", "cross_every", "dropout", "cross_dropout")


def batches(pairs, batch):
    iterator = iter(pairs)
    while part := list(islice(iterator, batch)):
        yield part


def visual_batch(cache, records, indices, device):
    return torch.stack([cache.get(records[index]["id"]) for index in indices]).to(device, torch.float32)


def alignment_batch(model, records, pairs, visual, tokenizer, device, cached_text=None):
    images = list(dict.fromkeys(index for index, _ in pairs))
    queries = model.qformer.encode_image(visual_batch(visual, records, images, device))
    if cached_text is None:
        captions = [records[index]["captions"][caption] for index, caption in pairs]
        tokens = tokenizer(captions, padding=True, truncation=True,
                           max_length=model.settings.max_text_length, return_tensors="pt").to(device)
        text = model.qformer.encode_text(tokens.input_ids, tokens.attention_mask)
    else:
        text = torch.stack([cached_text.get(f"{records[index]['id']}:{caption}")
                            for index, caption in pairs]).to(device, torch.float32)
    ids = torch.tensor(images, device=device)
    text_ids = torch.tensor([index for index, _ in pairs], device=device)
    return queries, text, ids, text_ids


@torch.no_grad()
def retrieval(model, records, visual, tokenizer, device, batch_size, cached_text=None):
    model.eval()
    query_features, text_features, image_ids, text_ids = [], [], [], []
    for indices in batches(range(len(records)), batch_size):
        pairs = [(index, caption) for index in indices for caption in range(len(records[index]["captions"]))]
        queries, text, images, captions = alignment_batch(
            model, records, pairs, visual, tokenizer, device, cached_text
        )
        query_features.append(queries.float().cpu())
        text_features.append(text.float().cpu())
        image_ids.append(images.cpu())
        text_ids.append(captions.cpu())
    texts = torch.cat(text_features).to(device)
    scores = torch.cat([similarities(queries.to(device), texts, model.settings.similarity,
                                    model.settings.chunk).cpu() for queries in query_features])
    images, captions = torch.cat(image_ids), torch.cat(text_ids)
    loss = symmetric_loss(scores * model.scale.cpu(), images, captions).item()
    result = recall(scores, images, captions)
    result["validation_loss"] = loss
    return result


def stage1_groups(model, settings):
    grouped = model.qformer.parameter_groups()
    grouped["temperature"] = [model.log_scale]
    lrs = [settings.pretrained_lr, settings.new_lr, settings.new_lr, settings.temperature_lr]
    return [{"name": name, "params": parameters, "lr": lr}
            for (name, parameters), lr in zip(grouped.items(), lrs)]


def set_phase(model, stage, settings, epoch):
    model.train()
    if stage == 1:
        if settings.freeze_text_weights:
            model.qformer.backbone.eval()
        return "alignment"
    mode = "none" if epoch < settings.freeze_epochs else settings.unfreeze
    model.qformer.requires_grad_(False).eval()
    if mode == "cross":
        model.qformer.cross.requires_grad_(True).train()
        model.qformer.queries.requires_grad_(True)
    elif mode == "all":
        model.qformer.requires_grad_(True).train()
        # DistilBERT token embeddings only participate in the Stage 1 text path.
        model.qformer.backbone.embeddings.requires_grad_(False)
    return {"none": "A", "cross": "B-cross", "all": "B-all"}[mode]


def stage2_groups(model, settings):
    return [
        {"name": "qformer", "params": list(model.qformer.parameters()), "lr": settings.qformer_lr},
        {"name": "projector", "params": list(model.projector.parameters()), "lr": settings.projector_lr},
        {"name": "lora", "params": [p for p in model.llm.parameters() if p.requires_grad], "lr": settings.lora_lr},
    ]


def weights(model, stage):
    result = {"qformer": model.qformer.state_dict()}
    if stage == 1:
        result["log_scale"] = model.log_scale.detach()
    else:
        result.update(projector=model.projector.state_dict(), lora=get_peft_model_state_dict(model.llm))
    return result


def restore_weights(model, state, stage):
    model.qformer.load_state_dict(state["qformer"])
    if stage == 1:
        with torch.no_grad():
            model.log_scale.copy_(state["log_scale"])
    else:
        model.projector.load_state_dict(state["projector"])
        if state["lora"].keys() != get_peft_model_state_dict(model.llm).keys():
            raise ValueError("LoRA tensors do not match the configured target modules")
        result = set_peft_model_state_dict(model.llm, state["lora"])
        if result.unexpected_keys:
            raise ValueError(f"Unexpected LoRA tensors: {result.unexpected_keys}")


def load_stage1(cfg, selection="best"):
    path = Checkpoints(cfg.run_root, 1).resolve(selection)
    if path is None:
        raise FileNotFoundError("Stage 2 requires a best or explicit Stage 1 checkpoint")
    state = read_checkpoint(path, stage=1)
    # Language model and LoRA settings can change without invalidating Stage 1.
    saved = state["metadata"]["config"]["model"]
    for key in QFORMER_CONFIG_FIELDS:
        if saved[key] != cfg.model.model_dump()[key]:
            raise ValueError(f"Incompatible Stage 1 Q-Former configuration field: {key}")
    return path, state


def generation_batch(model, records, pairs, visual, device, cached_queries):
    projected = visual_batch(visual, records, [index for index, _ in pairs], device)
    prefix = model.visual_prefix(projected, cached_queries)
    captions = [records[index]["captions"][caption] for index, caption in pairs]
    return model.loss(prefix, captions)


@torch.no_grad()
def validate_captions(model, records, visual, device, batch_size, settings, cached_queries):
    model.eval()
    total_loss = total_count = 0
    for pairs in batches(epoch_pairs(records, "all", 0, 0), batch_size):
        loss, count = generation_batch(model, records, pairs, visual, device, cached_queries)
        total_loss += loss.item() * count
        total_count += count
    loss = total_loss / total_count
    sample = model.visual_prefix(visual_batch(visual, records, [0], device), cached_queries)
    example, _ = model.decode(sample, settings.model_copy(update={"do_sample": False, "num_beams": 1}))
    return {"validation_loss": loss, "perplexity": math.exp(min(700, loss)), "example_caption": example[0]}


def run_stage(cfg, stage, resume="latest", stage1="best"):
    if cfg.model.architecture != "reference_v2":
        raise ValueError("Use the preserved legacy scripts for custom_v1 training")
    seed_all(cfg.seed)
    device = device_for(cfg)
    precision = precision_for(cfg, device)
    settings = cfg.stage1 if stage == 1 else cfg.stage2
    verify(cfg.data_root, ["train", "validation"])
    training = read_manifest(cfg.data_root, "train")
    validation = read_manifest(cfg.data_root, "validation")
    fingerprints = {"train": fingerprint(training), "validation": fingerprint(validation)}
    manager = Checkpoints(cfg.run_root, stage, cfg.checkpoint.keep)
    resume_path = manager.resolve(resume) if resume != "none" else None
    if resume == "none" and manager.index.exists():
        raise ValueError("A run exists at run_root; use --resume latest or a new run_root")
    previous = read_checkpoint(resume_path, stage=stage) if resume_path else None
    parent = None
    parent_hash = None
    if stage == 2:
        if previous:
            parent_hash = previous["metadata"]["stage1_sha256"]
        else:
            path, parent = load_stage1(cfg, stage1)
            parent_hash = file_digest(path)
    vision = VisionEncoder.load(cfg.model.vision)
    visual = {split: vision_cache(cfg, split, vision) for split in ("train", "validation")}
    width = vision.width
    vision_count = sum(parameter.numel() for parameter in vision.parameters())
    del vision
    model_settings = cfg.model.model_dump(include=set(QFORMER_CONFIG_FIELDS) if stage == 1 else None)
    signature = digest({"model": model_settings, "stage_settings": settings.model_dump(),
                        "seed": cfg.seed, "datasets": fingerprints, "precision": str(precision),
                        "training_order": [row["id"] for row in training],
                        "cache": {split: value.path.name for split, value in visual.items()},
                        "cache_queries": stage == 2 and cfg.cache.cache_queries, "stage1_sha256": parent_hash})
    if previous and previous["metadata"]["signature"] != signature:
        raise ValueError("Training configuration, data, precision or cache changed; use a new run_root")
    if previous and previous["done"]:
        log_epochs(manager.root, previous["history"])
        print(f"Stage {stage} already complete at {resume_path}")
        return manager.resolve("best")
    qformer = make_qformer(cfg.model, width, pretrained=stage == 1 and not previous).to(device)
    kwargs = {}
    if stage == 1:
        tokenizer = load_tokenizer(cfg.model.text)
        qformer.backbone.requires_grad_(not settings.freeze_text_weights)
        model = AlignmentModel(qformer, settings).to(device)
        groups = stage1_groups(model, settings)
    else:
        if parent:
            qformer.load_state_dict(parent["weights"]["qformer"])
            del parent
        llm, targets = language_model(cfg.model)
        model = CaptionModel(qformer, llm, load_tokenizer(cfg.model.language), cfg.model).to(device)
        groups = stage2_groups(model, settings)
        kwargs["lora_targets"] = targets
        print("PEFT targets:", ", ".join(targets))
    if previous:
        restore_weights(model, previous["weights"], stage)
    epoch = previous["epoch"] if previous else 0
    phase = set_phase(model, stage, settings, epoch)
    if previous and previous["offset"] and phase != previous["phase"]:
        raise ValueError("Checkpoint phase does not match the saved epoch and schedule")
    grouped = {group["name"]: group["params"] for group in groups}

    def parameter_counts():
        result = counts(model, grouped)
        result["total"] += vision_count
        result["trainable_percent"] = 100 * result["trainable"] / result["total"]
        result["groups"]["vision"] = {"total": vision_count, "trainable": 0}
        return result | kwargs

    param_counts = parameter_counts()
    print(param_counts)
    parameter_shape = {"vision_width": width, "qformer_width": qformer.width,
                       "queries": qformer.queries.shape[1], "layers": len(qformer.backbone.transformer.layer)}
    if stage == 2:
        parameter_shape["language_width"] = model.llm.get_input_embeddings().embedding_dim
    metadata = {
        "format": 1, "stage": stage, "architecture": cfg.model.architecture,
        "signature": signature, "stage1_sha256": parent_hash, "dimensions": parameter_shape,
        "run_id": previous["metadata"]["run_id"] if previous else uuid4().hex,
        "git": git_head(), "datasets": fingerprints, "hardware": hardware(device),
        "config": cfg.model_dump(mode="json"), "parameters": param_counts,
        "caches": {split: {**cache.metadata, "shape": cache.shape} for split, cache in visual.items()},
    }
    if stage == 1 and settings.freeze_text_weights:
        text = {split: text_cache(cfg, split, qformer, tokenizer, device)
                for split in ("train", "validation")}
        metadata["text_caches"] = {split: item.path.name for split, item in text.items()}
    else:
        text = {}
    if stage == 2 and cfg.cache.cache_queries:
        visual = {split: query_cache(cfg, split, qformer, cache, parent_hash, device)
                  for split, cache in visual.items()}
        metadata["query_caches"] = {split: item.path.name for split, item in visual.items()}
    track = Tracking(cfg, manager.root, metadata)
    scaler = torch.amp.GradScaler("cuda") if precision == torch.float16 else None
    optimizer = torch.optim.AdamW(groups, weight_decay=settings.decay)
    pair_count = len(epoch_pairs(training, settings.mode, 0, cfg.seed))
    total_steps = math.ceil(math.ceil(pair_count / settings.batch) / settings.accumulation) * settings.epochs
    scheduler = cosine_schedule(optimizer, total_steps, settings.warmup)
    history = []
    best = None
    stale = step = mini_steps = offset = train_count = 0
    train_sum = 0.0
    previous_grad = previous_q_grad = 0.0
    if previous:
        if previous["offset"]:
            warnings.warn("Resuming at an optimizer boundary. Bitwise replay requires deterministic kernels and the same software and hardware.", stacklevel=2)
        optimizer.load_state_dict(previous["optimizer"])
        scheduler.load_state_dict(previous["scheduler"])
        if scaler and previous["scaler"]:
            scaler.load_state_dict(previous["scaler"])
        history, best, stale = previous["history"], previous["best"], previous["stale"]
        step, mini_steps, offset = previous["step"], previous["mini_steps"], previous["offset"]
        train_sum, train_count = previous["train_sum"], previous["train_count"]
        previous_grad = previous.get("gradient_norm", 0.0)
        previous_q_grad = previous.get("qformer_gradient_norm", 0.0)
        restore_rng(previous["rng"])
        del previous
    log_epochs(manager.root, history)

    def save(next_epoch, batch_offset, phase, *, better=False, done=False, grad_norm=0.0, q_grad=0.0):
        state = {"metadata": metadata, "weights": weights(model, stage),
                 "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                 "scaler": scaler.state_dict() if scaler else None, "rng": rng_state(),
                 "epoch": next_epoch, "offset": batch_offset, "phase": phase, "step": step,
                 "mini_steps": mini_steps, "history": history, "best": best, "stale": stale,
                 "train_sum": train_sum if batch_offset else 0.0,
                 "train_count": train_count if batch_offset else 0, "done": done,
                 "gradient_norm": grad_norm, "qformer_gradient_norm": q_grad}
        return manager.save(state, best=better)

    try:
        for epoch in range(epoch, settings.epochs):
            started = time.perf_counter()
            phase = set_phase(model, stage, settings, epoch)
            if history and history[-1]["phase"] != phase:
                stale = 0
                print(f"Stage {stage} phase changed to {phase}: {parameter_counts()}")
            metadata["parameters"] = parameter_counts()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            pairs = epoch_pairs(training, settings.mode, epoch, cfg.seed)
            order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(cfg.seed + epoch)).tolist()
            iterator = islice(batches((pairs[index] for index in order), settings.batch), offset, None)
            grad_norm = previous_grad if offset else 0.0
            q_grad = previous_q_grad if offset else 0.0
            nominal_count = settings.batch * settings.accumulation
            if stage == 2:
                nominal_count *= cfg.model.max_length
            progress = tqdm(total=math.ceil(pair_count / settings.batch), initial=offset,
                            desc=f"Stage {stage} epoch {epoch + 1}/{settings.epochs}")
            try:
                for group in batches(iterator, settings.accumulation):
                    optimizer.zero_grad(set_to_none=True)
                    group_count = 0
                    for part in group:
                        with torch.autocast(device.type, enabled=precision != torch.float32, dtype=precision):
                            if stage == 1:
                                inputs = alignment_batch(model, training, part, visual["train"], tokenizer,
                                                         device, text.get("train"))
                                loss, count = model.loss(*inputs), len(part)
                            else:
                                loss, count = generation_batch(model, training, part, visual["train"],
                                                               device, cfg.cache.cache_queries)
                        weighted = loss * (count / nominal_count)
                        if scaler:
                            scaler.scale(weighted).backward()
                        else:
                            weighted.backward()
                        group_count += count
                        train_sum += loss.detach().item() * count
                        train_count += count
                        mini_steps += 1
                    if scaler:
                        scaler.unscale_(optimizer)
                    trainable = [param for param in model.parameters() if param.grad is not None]
                    for parameter in trainable:
                        parameter.grad.mul_(nominal_count / group_count)
                    if stage == 2 and phase != "A" and not (math.isfinite(q_grad) and q_grad > 0):
                        q_grad = max((p.grad.detach().float().norm().item() for p in qformer.parameters()
                                      if p.grad is not None), default=0.0)
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        trainable, settings.clip, error_if_nonfinite=scaler is None).item()
                    if scaler:
                        before = scaler.get_scale()
                        scaler.step(optimizer)
                        scaler.update()
                        updated = scaler.get_scale() >= before
                    else:
                        optimizer.step()
                        updated = True
                    offset += len(group)
                    progress.update(len(group))
                    if updated:
                        step += 1
                        scheduler.step()
                        if cfg.checkpoint.every and step % cfg.checkpoint.every == 0:
                            save(epoch, offset, phase, grad_norm=grad_norm, q_grad=q_grad)
            finally:
                progress.close()
            if stage == 2 and phase != "A" and not (math.isfinite(q_grad) and q_grad > 0):
                raise RuntimeError("Unfrozen Q-Former did not receive finite nonzero gradients")
            if stage == 1:
                row = retrieval(model, validation, visual["validation"], tokenizer, device, settings.batch,
                                text.get("validation"))
                row["temperature"] = model.scale.reciprocal().item()
                score = row["mean_recall"]
            else:
                row = validate_captions(model, validation, visual["validation"], device, settings.batch,
                                        cfg.generation, cfg.cache.cache_queries)
                row["qformer_grad_norm_example"] = q_grad if math.isfinite(q_grad) else None
                score = -row["validation_loss"]
            row.update(epoch=epoch + 1, phase=phase, step=step, mini_steps=mini_steps,
                       train_loss=train_sum / train_count, gradient_norm=grad_norm if math.isfinite(grad_norm) else None,
                       seconds=time.perf_counter() - started,
                       peak_gpu_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
            row["trainable_parameters"] = metadata["parameters"]["trainable"]
            row.update({f"lr_{group['name']}": group["lr"] for group in optimizer.param_groups})
            better = best is None or score > best
            best = score if better else best
            stale = 0 if better else stale + 1
            history.append(row)
            # Give Phase B at least one epoch even when Phase A plateaus.
            eligible = stage == 1 or settings.unfreeze == "none" or epoch >= settings.freeze_epochs
            done = epoch + 1 >= settings.epochs or (eligible and stale >= settings.patience)
            save(epoch + 1, 0, phase, better=better, done=done)
            log_epochs(manager.root, history)
            track.log(row)
            print(row)
            if done:
                break
            offset = train_count = 0
            train_sum = 0.0
    finally:
        track.close()
    return manager.resolve("best")
