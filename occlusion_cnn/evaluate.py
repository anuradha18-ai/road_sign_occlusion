"""Evaluate a trained checkpoint on the fixed, occluded test set."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import DataConfig, OcclusionDataset, load_split
from .engine import predict
from .metrics import classification_metrics, occlusion_metrics, recall_breakdown
from .model import OcclusionAwareCNN
from .occlusion import OcclusionGenerator
from .plots import save_occlusion_report
from .utils import get_device


def load_checkpoint(path: str | Path, device) -> tuple[OcclusionAwareCNN, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    # The safety threshold may only make detection MORE sensitive than 0.5.
    ckpt["safety_threshold"] = min(0.5, ckpt["safety_threshold"])
    model = OcclusionAwareCNN(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def make_eval_dataset(ckpt: dict, split: str) -> OcclusionDataset:
    cfg = DataConfig(**ckpt["data_config"])
    images, labels = load_split(cfg, split)
    seed_offset = {"val": 1, "test": 2}[split]
    return OcclusionDataset(
        images, labels, OcclusionGenerator(**ckpt["occlusion_config"]),
        occlusion_prob=ckpt["occlusion_prob"], train=False, seed=cfg.seed + seed_offset,
    )


def evaluate_split(model, ds: OcclusionDataset, safety_threshold: float, device, batch_size: int = 256) -> dict:
    out = predict(model, DataLoader(ds, batch_size=batch_size), device)
    at_default = occlusion_metrics(out["occ_true"], out["occ_prob"], 0.5)
    at_safety = occlusion_metrics(out["occ_true"], out["occ_prob"], safety_threshold)
    return {
        "n_samples": len(ds),
        "occluded_fraction": float(ds.occluded.mean()),
        "classification": classification_metrics(out["class_true"], out["class_pred"], out["occ_true"]),
        "occlusion_default_threshold": at_default,
        "occlusion_safety_threshold": at_safety,
        "safety_recall_breakdown": recall_breakdown(out["occ_prob"], safety_threshold, ds.occluded, ds.kind, ds.coverage),
        "_raw": out,
    }


def evaluate_checkpoint(checkpoint: str | Path, out_dir: str | Path, device_pref: str = "auto", split: str = "test") -> dict:
    device = get_device(device_pref)
    model, ckpt = load_checkpoint(checkpoint, device)
    results = evaluate_split(model, make_eval_dataset(ckpt, split), ckpt["safety_threshold"], device)
    raw = results.pop("_raw")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{split}_metrics.json").write_text(json.dumps(results, indent=2))
    save_occlusion_report(
        raw["occ_true"], raw["occ_prob"], results["occlusion_safety_threshold"]["confusion_matrix"],
        {"default": results["occlusion_default_threshold"], "safety": results["occlusion_safety_threshold"]},
        out_dir / f"{split}_occlusion_report.png",
    )
    return results


def print_summary(results: dict) -> None:
    c = results["classification"]
    print(f"Sign accuracy {c['accuracy']:.4f} | clean {c['accuracy_clean']:.4f} | occluded {c['accuracy_occluded']:.4f} | macro-F1 {c['macro_f1']:.4f}")
    for name in ("default", "safety"):
        m = results[f"occlusion_{name}_threshold"]
        print(f"Occlusion @ {name:7s} thr={m['threshold']:.3f}: precision {m['precision']:.4f}  recall {m['recall']:.4f}  "
              f"F1 {m['f1']:.4f}  FNR {m['false_negative_rate']:.4f}  AUC {m['roc_auc']:.4f}  AP {m['average_precision']:.4f}")
    print("Recall @ safety threshold by occluder:", {k: v["recall"] for k, v in results["safety_recall_breakdown"]["by_occluder"].items()})
    print("Recall @ safety threshold by coverage:", {k: v["recall"] for k, v in results["safety_recall_breakdown"]["by_coverage"].items()})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", default="outputs/best.pt")
    p.add_argument("--out-dir", default="outputs")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    print_summary(evaluate_checkpoint(args.checkpoint, args.out_dir, args.device, args.split))


if __name__ == "__main__":
    main()