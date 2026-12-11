"""Run the trained model on one or more image files."""
from __future__ import annotations

import argparse

import numpy as np
import torch
from PIL import Image

from .data import to_tensor
from .evaluate import load_checkpoint
from .utils import get_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+")
    p.add_argument("--checkpoint", default="outputs/best.pt")
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = get_device(args.device)
    model, ckpt = load_checkpoint(args.checkpoint, device)
    size, threshold = ckpt["data_config"]["img_size"], ckpt["safety_threshold"]

    for path in args.images:
        image = np.array(Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR))
        with torch.no_grad():
            out = model(to_tensor(image).unsqueeze(0).to(device))
        probs = out.class_logits.softmax(1)[0]
        p_occ = torch.sigmoid(out.occlusion_logit)[0].item()
        flag = "OCCLUDED -> reduce speed / alert driver" if p_occ >= threshold else "clear view"
        print(f"{path}: class={int(probs.argmax())} (conf {probs.max():.2f}) | P(occluded)={p_occ:.3f} "
              f"[safety thr {threshold:.3f}] -> {flag}")


if __name__ == "__main__":
    main()
