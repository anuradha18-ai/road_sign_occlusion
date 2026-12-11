# Occlusion-Aware Road Sign CNN

A multi-task CNN (PyTorch) that, for every road-sign image, predicts
1. **which sign it is** (GTSRB, 43 classes), and
2. **whether the sign is occluded** (binary) by leaves, mud, graffiti or stickers/tape.

The occlusion head lets a driving stack treat a sign reading as *uncertain* and
slow down or alert the driver instead of trusting a partly hidden sign.

## Quick start
```bash
pip install -r requirements.txt

# Real run on GTSRB (downloads ~300 MB on first use into ./data)
python -m occlusion_cnn.train --dataset gtsrb --epochs 15

# Offline smoke run on built-in procedural signs (no download, ~2 min on CPU)
python -m occlusion_cnn.train --dataset synthetic --epochs 12 --width-mult 0.5 --out-dir outputs_synth

python -m occlusion_cnn.evaluate --checkpoint outputs/best.pt          # re-evaluate on test set
python -m occlusion_cnn.predict sign.png --checkpoint outputs/best.pt  # single image
python -m pytest -q                                                    # tests
```
Useful flags: `--img-size`, `--width-mult` (0.5 = ~4x cheaper), `--occlusion-weight`,
`--occlusion-prob`, `--min-coverage`, `--target-recall`, `--workers`, `--device`.

## How it works
| File | Responsibility |
|---|---|
| `occlusion.py` | Procedural occluders (leaf, mud, graffiti, sticker) rendered as colour + alpha and composited. An image is labelled *occluded* only if coverage >= `min_coverage` (5% default), so labels match visible pixels. |
| `data.py` | GTSRB loading (cached, resized), track-aware train/val split (GTSRB has ~30 near-duplicate frames per physical sign, so a random split would leak), and `OcclusionDataset`. |
| `model.py` | Shared 4-block conv trunk -> **class head** (CE loss) + **occlusion head** (1 logit, BCE loss). |
| `engine.py` | Joint loss `CE + w * BCE`, one-cycle LR, inference helper. |
| `metrics.py` | Occlusion precision / recall / F1 / FNR / ROC-AUC / AP, safety-threshold search, recall by occluder type and coverage. |
| `evaluate.py`, `train.py`, `predict.py` | CLIs. |

Design choices worth knowing:
* **Training**: occlusions are generated fresh on every access (plus affine and colour-jitter augmentation, no flips because many signs are not mirror-symmetric). 50% of images are occluded.
* **Validation/test**: occlusions are generated once from a fixed seed, so metrics are reproducible and the test set is never seen during training.
* **Safety threshold**: accuracy at 0.5 is not the goal. After training, the occlusion threshold is chosen on the *validation* set as the highest value that still reaches `--target-recall` (default 95%). Missing an occluded sign is the costly error, so the report shows both the 0.5 and the safety operating points.
* **Analysis**: recall is broken down by occluder type and coverage bucket, and sign accuracy is reported separately for clean vs occluded images.

## Outputs (`outputs/`)
`best.pt` (weights + config + safety threshold), `history.json`, `training_curves.png`,
`occlusion_examples.png`, `test_metrics.json`, `test_occlusion_report.png` (PR curve + confusion matrix).

## Included example results (synthetic signs, NOT GTSRB)
`example_outputs/` holds a real run on the built-in synthetic generator (8 classes, 32px,
12 epochs, CPU, `--width-mult 0.5`). I produced it in a sandbox without access to the
GTSRB server, so it demonstrates that the pipeline works, **not** how it performs on real GTSRB:

| Test metric | Value |
|---|---|
| Sign accuracy (clean / occluded) | 1.000 / 0.952 |
| Occlusion precision / recall @ 0.5 | 1.000 / 0.875 |
| Occlusion precision / recall @ safety threshold | 0.989 / 0.976 |
| Occlusion ROC-AUC / AP | 0.997 / 0.997 |

The GTSRB loader is covered by a unit test against a fake GTSRB-shaped directory, but
the full GTSRB training run is yours to execute; expect real-image numbers to be lower
than these synthetic ones.

## Limitations / next steps
* Synthetic occluders are a proxy for real-world occlusion (no snow, shadows, motion blur, other vehicles). Adding more occluder types or real occlusion images would improve realism.
* GTSRB crops are small (15-250 px); the default 32x32 input trades detail for speed. Try `--img-size 48` for better accuracy.
* The model outputs probabilities that are not formally calibrated; temperature scaling on the val set would be a natural addition.
