"""Train / inference loops shared by train.py and evaluate.py."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def train_one_epoch(model, loader: DataLoader, optimizer, scheduler, device, occlusion_weight: float) -> dict:
    """Joint loss = cross-entropy (sign) + occlusion_weight * BCE (occluded?)."""
    model.train()
    totals = {"loss": 0.0, "class_loss": 0.0, "occlusion_loss": 0.0}
    seen = 0
    for images, y_cls, y_occ in loader:
        images, y_cls, y_occ = images.to(device), y_cls.to(device), y_occ.float().to(device)
        out = model(images)
        class_loss = F.cross_entropy(out.class_logits, y_cls)
        occ_loss = F.binary_cross_entropy_with_logits(out.occlusion_logit, y_occ)
        loss = class_loss + occlusion_weight * occ_loss

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        n = images.size(0)
        seen += n
        for key, value in (("loss", loss), ("class_loss", class_loss), ("occlusion_loss", occ_loss)):
            totals[key] += value.item() * n
    return {k: v / seen for k, v in totals.items()}


@torch.no_grad()
def predict(model, loader: DataLoader, device) -> dict[str, np.ndarray]:
    """Run inference; returns predicted classes, P(occluded) and the ground truth."""
    model.eval()
    preds, probs, y_cls, y_occ = [], [], [], []
    for images, c, o in loader:
        out = model(images.to(device))
        preds.append(out.class_logits.argmax(1).cpu())
        probs.append(torch.sigmoid(out.occlusion_logit).cpu())
        y_cls.append(c)
        y_occ.append(o)
    cat = lambda xs: torch.cat(xs).numpy()  # noqa: E731
    return {
        "class_pred": cat(preds), "occ_prob": cat(probs),
        "class_true": cat(y_cls), "occ_true": cat(y_occ).astype(int),
    }
