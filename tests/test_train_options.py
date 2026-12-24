"""SK: Celý train_3dgs.py na CPU: skutočné stratégie gsplat, len CUDA rasterizer nahrádza malý diferencovateľný.

Bez torch, gsplat a pycolmap sa testy preskočia. Kvalitu výsledku nekontrolujú, iba že každá voľba prejde celým skriptom.

EN: The whole train_3dgs.py on a CPU: real gsplat strategies, only the CUDA rasterizer is replaced by a small
differentiable one.

Without torch, gsplat and pycolmap the tests are skipped. They do not check quality, only that every option runs
through the whole script.
"""
import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
torch = pytest.importorskip("torch")
pytest.importorskip("gsplat")
pytest.importorskip("pycolmap")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpu"))
import train_3dgs  # noqa: E402

SIZE, FOCAL, FRAMES = 24, 24.0, 24


def rasterization(means, quats, scales, opacities, colors, viewmats, Ks, width, height, sh_degree, packed,
                  absgrad, render_mode):
    """SK: Kruhové gaussiány zoradené podľa hĺbky; vracia rovnaké položky info, aké čítajú stratégie.

    EN: Round gaussians sorted by depth; returns the same info items that the strategies read."""
    camera = means @ viewmats[0, :3, :3].T + viewmats[0, :3, 3]
    z = camera[:, 2].clamp_min(0.1)
    xy = camera[:, :2] / z[:, None] * Ks[0, 0, 0] + Ks[0, :2, 2]
    if xy.requires_grad:
        xy.retain_grad()
    sigma = (scales.mean(1) * Ks[0, 0, 0] / z).clamp(0.5, 6)
    v, u = torch.meshgrid(torch.arange(height) + 0.5, torch.arange(width) + 0.5, indexing="ij")
    d2 = (u.reshape(-1, 1) - xy[:, 0]) ** 2 + (v.reshape(-1, 1) - xy[:, 1]) ** 2
    order = z.argsort()
    a = (opacities * torch.exp(-d2 / (2 * sigma ** 2)) * (camera[:, 2] > 0.1))[:, order].clamp(0, 0.99)
    w = a * torch.cumprod(torch.cat([torch.ones(len(a), 1), 1 - a[:, :-1]], 1), 1)
    alpha = w.sum(1)
    if render_mode == "ED":
        image = (w @ z[order] / alpha.clamp_min(1e-10))[:, None]
    else:
        image = w @ (colors[:, 0] * train_3dgs.C0 + 0.5)[order]
    if absgrad and xy.requires_grad:
        xy.register_hook(lambda g: setattr(xy, "absgrad", g.abs()))
    info = {"width": width, "height": height, "n_cameras": 1, "means2d": Batched(xy), "gaussian_ids": None,
            "radii": (3 * sigma)[None, :, None].expand(1, -1, 2)}
    return image.reshape(1, height, width, -1), alpha.reshape(1, height, width, 1), info


class Batched:
    """SK: means2d má v gsplat tvar [kamery, N, 2]; gradient sa berie z pôvodného tenzora.

    EN: In gsplat means2d has the shape [cameras, N, 2]; the gradient is taken from the original tensor."""

    def __init__(self, xy):
        self.xy = xy

    def retain_grad(self):
        self.xy.retain_grad()

    @property
    def grad(self):
        return self.xy.grad[None]

    @property
    def absgrad(self):
        return self.xy.absgrad[None]


def scene(*_):
    """SK: Stena bodov vo vzdialenosti 4 a kamera, ktorá sa pred ňou posúva.

    EN: A wall of points at distance 4 and a camera moving in front of it."""
    rng = np.random.default_rng(0)
    xyz = np.concatenate([rng.uniform(-2, 2, (150, 2)), np.full((150, 1), 4.0)], 1).astype(np.float32)
    rgb = rng.uniform(0, 1, (150, 3)).astype(np.float32)
    K = np.array([[FOCAL, 0, SIZE / 2], [0, FOCAL, SIZE / 2], [0, 0, 1]])
    items = []
    for i in range(FRAMES):
        viewmat = np.eye(4)
        viewmat[0, 3] = 0.6 - i * 0.05
        picture = np.zeros((SIZE, SIZE, 3), np.uint8)
        picture[:, :, 0] = np.linspace(40, 220, SIZE)
        picture[SIZE // 2:, :, 1] = 200
        items.append({"image_id": i, "name": f"f{i:03d}.jpg", "viewmat": viewmat, "K": K,
                      "image": torch.from_numpy(picture), "model": "PINHOLE"})
    return items, xyz, rgb, [list(range(FRAMES))] * len(xyz)


def relocation(opacities, scales, ratios, binoms, n_max):
    return opacities / ratios, scales


@pytest.fixture
def train(tmp_path, monkeypatch):
    import gsplat.relocation
    import gsplat.strategy.ops
    from gsplat.cuda._torch_impl import _quat_scale_to_covar_preci

    monkeypatch.setattr(train_3dgs, "rasterization", rasterization)
    monkeypatch.setattr(train_3dgs, "load_scene", scene)
    monkeypatch.setattr(train_3dgs, "DEVICE", "cpu")
    monkeypatch.setattr(gsplat.relocation, "_make_lazy_cuda_func", lambda name: relocation)
    monkeypatch.setattr(gsplat.strategy.ops, "quat_scale_to_covar_preci", _quat_scale_to_covar_preci)
    for name, value in {"synchronize": None, "reset_peak_memory_stats": None, "empty_cache": None,
                        "max_memory_allocated": 0, "get_device_name": "cpu"}.items():
        monkeypatch.setattr(torch.cuda, name, lambda *a, value=value: value)
    for name in ("SPLITS_FILE", "SPLIT_KEY", "STRATEGY", "DENSIFY", "EVAL_SET", "OPACITY_REG", "SCALE_REG", "OPACITY_RESET"):
        monkeypatch.delenv(name, raising=False)

    def run(steps=60, count=0, **env):
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        train_3dgs.main("sparse", "images", tmp_path / "out", steps, 1, 0, count)
        assert (tmp_path / "out" / "point_cloud.ply").stat().st_size > 1000
        return json.loads((tmp_path / "out" / "metrics.json").read_text())
    return run


FAST = {"refine_start_iter": 5, "refine_every": 10}


def test_defaults_are_those_of_series_e(train):
    m = train(STRATEGY=json.dumps({**FAST, "reset_every": 20, "refine_stop_iter": 50}))
    assert (m["densify"], m["opacity_reg"], m["scale_reg"], m["eval_set"]) == ("default", 0, 0, "test")
    assert m["opacity_reset_steps"] == [20, 40]
    assert m["num_train"] == 21 and m["num_test"] == 3
    assert m["psnr_test"] > 5 and 0 <= m["fog_share"] <= 1


def test_mcmc_grows_up_to_the_cap_without_opacity_reset(train):
    m = train(DENSIFY="mcmc", STRATEGY=json.dumps({**FAST, "cap_max": 170}))
    assert m["final_gaussians"] == 170
    assert m["opacity_reset_steps"] == [] and m["opacity_reg"] == m["scale_reg"] == 0.01


def test_absgrad_reaches_the_rasterizer(train):
    m = train(STRATEGY=json.dumps({**FAST, "absgrad": True, "grow_grad2d": 1e-9}))
    assert m["final_gaussians"] != 150


def test_validation_views_are_not_trained_on_and_test_is_not_evaluated(train):
    m = train(steps=5, EVAL_SET="val")
    assert m["eval_images"] == ["f004.jpg", "f012.jpg", "f020.jpg"]
    assert not set(m["eval_images"] + m["test_images"]) & set(m["train_images"])
    assert m["num_train"] == 18
    assert "psnr_val" in m and "psnr_test" not in m
    assert [v["image"] for v in m["per_view"]] == m["eval_images"]


def test_validation_views_are_removed_from_a_split(train, tmp_path):
    names = [f"f{i:03d}.jpg" for i in range(FRAMES)]
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"test": names[::8], "train": {"5": [names[i] for i in (1, 4, 9, 12, 18)]}}))
    m = train(steps=5, EVAL_SET="val", SPLITS_FILE=str(splits), SPLIT_KEY="5")
    assert m["train_images"] == ["f001.jpg", "f009.jpg", "f018.jpg"]


def test_unknown_option_stops_before_training(train):
    with pytest.raises(AssertionError):
        train(steps=5, DENSIFY="mcmcc")
