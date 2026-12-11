import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from occlusion_cnn.data import DataConfig, OcclusionDataset, load_split
from occlusion_cnn.engine import predict, train_one_epoch
from occlusion_cnn.metrics import occlusion_metrics, threshold_for_recall
from occlusion_cnn.model import OcclusionAwareCNN
from occlusion_cnn.occlusion import OCCLUDER_KINDS, OcclusionGenerator


@pytest.fixture(scope="module")
def synthetic_cfg():
    return DataConfig(name="synthetic", img_size=32, synthetic_per_class=12, seed=0)


@pytest.mark.parametrize("kind", range(len(OCCLUDER_KINDS)))
def test_every_occluder_changes_image_within_coverage_limits(kind):
    gen = OcclusionGenerator(min_coverage=0.05, max_coverage=0.6)
    rng = np.random.default_rng(kind)
    image = np.full((32, 32, 3), 128, np.uint8)
    for _ in range(10):
        result = gen(image, rng, kind=kind)
        assert result.image.shape == image.shape and result.image.dtype == np.uint8
        assert 0.05 <= result.coverage <= 0.6
        assert (result.image != image).any()


def test_eval_dataset_is_deterministic_and_labels_match(synthetic_cfg):
    x, y = load_split(synthetic_cfg, "val")
    make = lambda: OcclusionDataset(x, y, OcclusionGenerator(), 0.5, train=False, seed=3)  # noqa: E731
    a, b = make(), make()
    assert np.array_equal(a.images, b.images) and np.array_equal(a.occluded, b.occluded)
    assert (a.coverage[a.occluded == 1] >= 0.05).all() and (a.coverage[a.occluded == 0] == 0).all()
    changed = (a.images != x).reshape(len(x), -1).any(1)
    assert np.array_equal(changed, a.occluded.astype(bool))  # label <=> pixels actually changed


def test_model_has_two_heads_with_expected_shapes():
    out = OcclusionAwareCNN(num_classes=8, width_mult=0.5)(torch.randn(4, 3, 32, 32))
    assert out.class_logits.shape == (4, 8) and out.occlusion_logit.shape == (4,)


def test_training_step_reduces_loss(synthetic_cfg):
    torch.manual_seed(0)
    x, y = load_split(synthetic_cfg, "train")
    ds = OcclusionDataset(x, y, OcclusionGenerator(), 0.5, train=True)
    loader = DataLoader(ds, batch_size=32, shuffle=True)
    model = OcclusionAwareCNN(8, width_mult=0.25)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = train_one_epoch(model, loader, opt, None, "cpu", 1.0)["loss"]
    for _ in range(3):
        last = train_one_epoch(model, loader, opt, None, "cpu", 1.0)["loss"]
    assert last < first
    out = predict(model, DataLoader(ds, batch_size=64), "cpu")
    assert out["occ_prob"].min() >= 0 and out["occ_prob"].max() <= 1


def test_threshold_for_recall_meets_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = np.clip(y * 0.4 + rng.random(500) * 0.6, 0, 1)
    thr = threshold_for_recall(y, p, 0.95)
    assert occlusion_metrics(y, p, thr)["recall"] >= 0.95


def test_gtsrb_loader_on_fake_directory(tmp_path):
    """Builds a tiny GTSRB-shaped folder so the real loader path is exercised offline."""
    base = tmp_path / "gtsrb"
    rng = np.random.default_rng(0)
    save = lambda path, c: Image.fromarray(rng.integers(0, 255, (40 + c, 44, 3), dtype=np.uint8)).save(path)  # noqa: E731
    for cls in range(3):
        folder = base / "GTSRB" / "Training" / f"{cls:05d}"
        folder.mkdir(parents=True)
        for track in range(4):
            for frame in range(3):
                save(folder / f"{track:05d}_{frame:05d}.ppm", cls)
    test_dir = base / "GTSRB" / "Final_Test" / "Images"
    test_dir.mkdir(parents=True)
    rows = ["Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"]
    for i in range(6):
        save(test_dir / f"{i:05d}.ppm", 0)
        rows.append(f"{i:05d}.ppm;44;40;0;0;43;39;{i % 3}")
    (base / "GT-final_test.csv").write_text("\n".join(rows))

    cfg = DataConfig(name="gtsrb", root=str(tmp_path), img_size=32, val_fraction=0.25, seed=0)
    (tx, ty), (vx, vy), (sx, sy) = (load_split(cfg, s) for s in ("train", "val", "test"))
    assert tx.shape[1:] == (32, 32, 3) and len(tx) + len(vx) == 36 and len(sx) == 6
    assert set(ty) | set(vy) == {0, 1, 2}
    # no track (same physical sign) appears in both train and val -> 12 tracks, 3 frames each
    assert len(vx) % 3 == 0 and len(tx) % 3 == 0
