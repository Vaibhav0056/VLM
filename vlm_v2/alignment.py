import math

import torch
from torch import nn
from torch.nn import functional as F


def similarities(queries, text, mode="mean", chunk=32):
    text = F.normalize(text.float(), dim=-1)
    with torch.autocast(device_type=queries.device.type, enabled=False):
        if mode == "mean":
            return F.normalize(queries.float().mean(dim=1), dim=-1) @ text.T
        queries = F.normalize(queries.float(), dim=-1)
        return torch.cat([(part @ text.T).amax(dim=1) for part in queries.split(chunk)])


def symmetric_loss(logits, image_ids, text_ids):
    positive = image_ids[:, None] == text_ids[None, :]
    if not positive.any(1).all() or not positive.any(0).all():
        raise ValueError("Every image and caption needs a positive in the batch")
    if positive.sum() == logits.shape[0] == logits.shape[1]:
        return (F.cross_entropy(logits, positive.long().argmax(1))
                + F.cross_entropy(logits.T, positive.long().argmax(0))) / 2
    positive_logits = logits.masked_fill(~positive, -torch.inf)
    return sum((logits.logsumexp(dim) - positive_logits.logsumexp(dim)).mean() for dim in (0, 1)) / 2


def recall(scores, image_ids, text_ids):
    result = {}
    for label, matrix, source, target in (
        ("i2t", scores, image_ids, text_ids), ("t2i", scores.T, text_ids, image_ids)
    ):
        order = matrix.argsort(dim=1, descending=True, stable=True)[:, :10]
        matches = source[:, None] == target[order]
        for k in (1, 5, 10):
            result[f"{label}_r{k}"] = matches[:, :k].any(dim=1).float().mean().item()
    result["mean_recall"] = sum(result.values()) / len(result)
    return result


class AlignmentModel(nn.Module):
    def __init__(self, qformer, settings):
        super().__init__()
        self.qformer = qformer
        self.settings = settings
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)),
                                      requires_grad=settings.learn_temperature)

    @property
    def scale(self):
        return self.log_scale.clamp(math.log(1), math.log(100)).exp()

    def loss(self, queries, text, image_ids, text_ids):
        scores = similarities(queries, text, self.settings.similarity, self.settings.chunk)
        return symmetric_loss(scores * self.scale, image_ids, text_ids)
