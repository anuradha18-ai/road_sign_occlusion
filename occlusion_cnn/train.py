"""Train the dual-head CNN, calibrate the safety threshold, then evaluate on test."""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import DataConfig, OcclusionDataset, load_split, num_classes
from .engine import predict, train_one_epoch
from .evaluate import evaluate_checkpoint, print_summary
from .metrics import occlusion_metrics, threshold_for_recall
from .model import OcclusionAwareCNN
from .occlusion import OcclusionGenerator
from .plots import save_occlusion_examples, save_training_curves
from .utils import get_device, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["gtsrb", "synthetic"], default="gtsrb")
    p.add_argument("--data-root", default="data")
    p.add_argument("--img-size", type=int, default=32)
    p.add_argument("--synthetic-per-class", type=int, default=400)
    p.add_argument("--max-train-samples", type=int, default=None)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--width-mult", type=float, default=1.0, help="scales channel widths (0.5 = 4x cheaper)")
    p.add_argument("--occlusion-weight", type=float, default=1.0, help="weight of the occlusion BCE term")
    p.add_argument("--occlusion-prob", type=float, default=0.5, help="fraction of images that get an occluder")
    p.add_argument("--min-coverage", type=float, default=0.05, help="min frame fraction for the 'occluded' label")
    p.add_argument("--target-recall", type=float, default=0.95, help="occlusion recall the safety threshold must reach on val")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--out-dir", default="outputs")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = DataConfig(
        name=args.dataset, root=args.data_root, img_size=args.img_size, seed=args.seed,
        synthetic_per_class=args.synthetic_per_class, max_train_samples=args.max_train_samples,
    )
    occ_cfg = {"min_coverage": args.min_coverage}
    generator = OcclusionGenerator(**occ_cfg)

    train_x, train_y = load_split(data_cfg, "train")
    val_x, val_y = load_split(data_cfg, "val")
    save_occlusion_examples(train_x, out_dir / "occlusion_examples.png")
    train_ds = OcclusionDataset(train_x, train_y, generator, args.occlusion_prob, train=True)
    val_ds = OcclusionDataset(val_x, val_y, generator, args.occlusion_prob, train=False, seed=args.seed + 1)
    train_loader = DataLoader(train_ds, args.batch_size, shuffle=True, num_workers=args.workers,
                              drop_last=True, persistent_workers=args.workers > 0)
    val_loader = DataLoader(val_ds, 256)
    print(f"device={device} train={len(train_ds)} val={len(val_ds)} classes={num_classes(data_cfg)}")

    model_cfg = {"num_classes": num_classes(data_cfg), "width_mult": args.width_mult}
    model = OcclusionAwareCNN(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(train_loader))

    history, best_score, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_stats = train_one_epoch(model, train_loader, optimizer, scheduler, device, args.occlusion_weight)
        val = predict(model, val_loader, device)
        occ = occlusion_metrics(val["occ_true"], val["occ_prob"], 0.5)
        class_acc = float((val["class_pred"] == val["class_true"]).mean())
        score = class_acc + occ["f1"]  # checkpoint selection: both tasks must be good
        history.append({
            "epoch": epoch, "train_loss": train_stats["loss"], "train_class_loss": train_stats["class_loss"],
            "train_occ_loss": train_stats["occlusion_loss"], "val_class_accuracy": class_acc,
            "val_occ_precision": occ["precision"], "val_occ_recall": occ["recall"], "val_occ_f1": occ["f1"],
        })
        print(f"epoch {epoch:02d}/{args.epochs} loss {train_stats['loss']:.3f} | val acc {class_acc:.3f} "
              f"occ P {occ['precision']:.3f} R {occ['recall']:.3f} F1 {occ['f1']:.3f} ({time.time() - start:.0f}s)")
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    val = predict(model, val_loader, device)
    safety_threshold = threshold_for_recall(val["occ_true"], val["occ_prob"], args.target_recall)
    print(f"safety threshold (val recall >= {args.target_recall}): {safety_threshold:.4f}")

    ckpt_path = out_dir / "best.pt"
    torch.save({
        "state_dict": best_state, "model_config": model_cfg, "data_config": asdict(data_cfg),
        "occlusion_config": occ_cfg, "occlusion_prob": args.occlusion_prob,
        "safety_threshold": safety_threshold, "target_recall": args.target_recall,
    }, ckpt_path)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    save_training_curves(history, out_dir / "training_curves.png")

    print("\n=== Test set ===")
    print_summary(evaluate_checkpoint(ckpt_path, out_dir, args.device, "test"))


if __name__ == "__main__":
    main()
