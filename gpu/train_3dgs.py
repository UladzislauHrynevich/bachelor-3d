"""SK: Minimálny tréning 3D Gaussian Splatting (gsplat) nad rekonštrukciou COLMAP.

Použitie:
    python train_3dgs.py <sparse_model_dir> <images_dir> <out_dir> [steps] [downscale] [undistort 0/1] [train_count]

- train_count: koľko trénovacích snímok použiť (0 = všetky). Výber je rovnomerný z trénovacej množiny,
  testovacie snímky (každý 8.) sú vždy rovnaké a pózy sú z plnej rekonštrukcie (variant A)

- undistort=1: snímky a kamery sa najprv narovnajú cez COLMAP (pycolmap.undistort_images) na model PINHOLE;
  ak to zlyhá, tréning pokračuje bez narovnania a metrics.json to uvádza (undistorted=false)

- SPLITS_FILE + SPLIT_KEY (premenné prostredia): trénovacia podmnožina sa vezme zo súboru splits
  (napr. gpu/splits/south-building.json, kľúč "0.5") namiesto train_count; podmnožiny sú vnorené (séria B)
- SEED, STRATEGY (premenné prostredia): seed a JSON s parametrami DefaultStrategy, napr. {"grow_grad2d": 0.0004}
- OPACITY_RESET=1 (predvolené): reset nepriehľadnosti každých reset_every krokov ako v pôvodnom 3DGS.
  gsplat 1.5.3 ho kvôli chybe v podmienke (`== 0 & step > 0`) nikdy nevykoná, preto ho robí tento skript.
  OPACITY_RESET=0 zopakuje správanie sérií A–D (december 2026), ktoré bežali bez resetu
- DENSIFY=default|mcmc: zahusťovanie podľa pôvodného 3DGS alebo MCMC (Kheradmand a kol. 2024). STRATEGY platí pre
  zvolenú stratégiu, napr. DENSIFY=mcmc STRATEGY='{"cap_max": 1000000}'. Pri MCMC sa nepriehľadnosť neresetuje,
  gaussiány začínajú menšie a nepriehľadnejšie a strata má členy OPACITY_REG a SCALE_REG (predvolene 0.01).
  Pri "absgrad": true v STRATEGY treba zvýšiť aj grow_grad2d (gsplat odporúča 0.0008)
- EVAL_SET=test|val: pri ladení nastavení sa meria na validačných pohľadoch (4. z každých 8 snímok, v strede medzi
  testovacími), ktoré sa vtedy nepoužijú na tréning. Testovacie pohľady sa pri EVAL_SET=val vôbec nevyhodnotia,
  metrics.json má kľúče psnr_val, ssim_val namiesto psnr_test, ssim_test
- fog_share (metrics.json): podiel bodov COLMAP, pred ktorými je v hodnotenom pohľade model aspoň o 20 % bližšie ku
  kamere, čiže meria „hmlu“ a plávajúce gaussiány aj tam, kde ich PSNR neukáže (gpu/geometry.py)
- train/test: každý 8. snímok (podľa mena) je testovací a nepoužíva sa pri tréningu
- výstup: point_cloud.ply (formát 3DGS), metrics.json, renders/*.png (test GT | render)

EN: Minimal 3D Gaussian Splatting training (gsplat) on top of a COLMAP reconstruction.

- train_count: how many training images to use (0 = all). They are picked evenly from the training set,
  the test images (every 8th) are always the same and the poses come from the full reconstruction (variant A)

- undistort=1: images and cameras are first undistorted with COLMAP (pycolmap.undistort_images) to the PINHOLE model;
  if that fails, training continues without it and metrics.json says so (undistorted=false)

- SPLITS_FILE + SPLIT_KEY (environment variables): the training subset is taken from a splits file
  (e.g. gpu/splits/south-building.json, key "0.5") instead of train_count; the subsets are nested (series B)
- SEED, STRATEGY (environment variables): the seed and a JSON with DefaultStrategy parameters
- OPACITY_RESET=1 (default): opacity reset every reset_every steps as in the original 3DGS.
  gsplat 1.5.3 never runs it because of a bug in the condition (`== 0 & step > 0`), so this script does it.
  OPACITY_RESET=0 repeats the behaviour of series A–D (December 2026), which ran without the reset
- DENSIFY=default|mcmc: densification of the original 3DGS or MCMC (Kheradmand et al. 2024). STRATEGY applies to the
  chosen strategy. With MCMC the opacity is not reset, the gaussians start smaller and more opaque, and the loss
  has the terms OPACITY_REG and SCALE_REG (0.01 by default).
  With "absgrad": true in STRATEGY, grow_grad2d has to be raised too (gsplat recommends 0.0008)
- EVAL_SET=test|val: while tuning settings, quality is measured on validation views (the 4th of every 8 images, halfway
  between the test ones), which are then not used for training. With EVAL_SET=val the test views are not evaluated
  at all and metrics.json has the keys psnr_val, ssim_val instead of psnr_test, ssim_test
- fog_share (metrics.json): share of COLMAP points in front of which the model is at least 20 % closer to the camera
  in an evaluated view, so it measures "fog" and floating gaussians even where PSNR does not show them (gpu/geometry.py)
- train/test: every 8th image (by name) is a test image and is not used for training
- output: point_cloud.ply (3DGS format), metrics.json, renders/*.png (test GT | render)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import gsplat
import numpy as np
import pycolmap
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from gsplat.strategy.ops import reset_opa

from geometry import depth_errors, summarize_depth

SEED = int(os.environ.get("SEED", "0"))
C0 = 0.28209479177387814
DEVICE = "cuda"


def rigid_matrix(img):
    cfw = img.cam_from_world
    if callable(cfw):
        cfw = cfw()
    m = np.eye(4)
    m[:3, :4] = cfw.matrix()
    return m


def load_scene(sparse_dir, images_dir, downscale):
    rec = pycolmap.Reconstruction(str(sparse_dir))
    items = []
    for img in rec.images.values():
        cam = rec.cameras[img.camera_id]
        K = np.array(cam.calibration_matrix(), dtype=np.float64)
        K[:2, :] /= downscale
        pil = Image.open(Path(images_dir) / img.name).convert("RGB")
        w, h = round(cam.width / downscale), round(cam.height / downscale)
        pil = pil.resize((w, h), Image.LANCZOS)
        items.append({
            "image_id": int(img.image_id),
            "name": img.name,
            "viewmat": rigid_matrix(img),
            "K": K,
            "image": torch.from_numpy(np.asarray(pil).copy()),  # uint8 HxWx3
            "model": str(cam.model),
        })
    items.sort(key=lambda d: d["name"])
    pts = list(rec.points3D.values())
    xyz = np.array([p.xyz for p in pts], dtype=np.float32)
    rgb = np.array([p.color for p in pts], dtype=np.float32) / 255.0
    tracks = [[int(e.image_id) for e in p.track.elements] for p in pts]
    return items, xyz, rgb, tracks


def gaussian_window(size=11, sigma=1.5, device="cuda"):
    g = torch.arange(size, device=device, dtype=torch.float32) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    return w.expand(3, 1, size, size).contiguous()


def ssim(a, b, window):
    # a, b: 1x3xHxW v [0,1]
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = window.shape[-1] // 2
    mu_a = F.conv2d(a, window, padding=pad, groups=3)
    mu_b = F.conv2d(b, window, padding=pad, groups=3)
    s_aa = F.conv2d(a * a, window, padding=pad, groups=3) - mu_a ** 2
    s_bb = F.conv2d(b * b, window, padding=pad, groups=3) - mu_b ** 2
    s_ab = F.conv2d(a * b, window, padding=pad, groups=3) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * s_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2)
    return (num / den).mean()


def knn_mean_dist(x, k=3, chunk=2048):
    out = torch.empty(x.shape[0], device=x.device)
    for i in range(0, x.shape[0], chunk):
        d = torch.cdist(x[i:i + chunk], x)
        d, _ = d.topk(k + 1, largest=False)
        out[i:i + chunk] = d[:, 1:].mean(dim=1)
    return out


def save_ply(path, params):
    means = params["means"].detach().cpu().numpy()
    n = means.shape[0]
    sh0 = params["sh0"].detach().cpu().numpy().reshape(n, 3)
    shn = params["shN"].detach().transpose(1, 2).cpu().numpy().reshape(n, -1)
    opac = params["opacities"].detach().cpu().numpy().reshape(n, 1)
    scales = params["scales"].detach().cpu().numpy()
    quats = F.normalize(params["quats"].detach(), dim=-1).cpu().numpy()
    normals = np.zeros_like(means)
    data = np.concatenate([means, normals, sh0, shn, opac, scales, quats], axis=1).astype(np.float32)
    names = (["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
             + [f"f_rest_{i}" for i in range(shn.shape[1])] + ["opacity"]
             + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)])
    header = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n
    header += "".join(f"property float {p}\n" for p in names) + "end_header\n"
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())


def undistort(sparse_dir, images_dir, work_dir):
    work_dir = Path(work_dir)
    done = work_dir / "DONE"
    # pri viacerých behoch v jednej relácii narovnať len raz / with several runs in one session undistort only once
    if not done.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        pycolmap.undistort_images(str(work_dir), str(sparse_dir), str(images_dir))
        done.write_text("ok")
    sparse = work_dir / "sparse"
    if (sparse / "0").is_dir():
        sparse = sparse / "0"
    return sparse, work_dir / "images"


def main(sparse_dir, images_dir, out_dir, steps=7000, downscale=4, do_undistort=0, train_count=0):
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    dev = DEVICE
    out_dir = Path(out_dir)
    (out_dir / "renders").mkdir(parents=True, exist_ok=True)

    undistorted, undistort_error, t_undist = False, None, 0.0
    if do_undistort:
        t0 = time.perf_counter()
        try:
            # SK: mimo Kaggle neexistuje /kaggle/temp → narovnanie by zlyhalo a tréning by išiel bez neho
            # EN: outside Kaggle there is no /kaggle/temp → the undistortion would fail and the training would run
            # without it
            work = os.environ.get("UNDISTORT_DIR") or ("/kaggle/temp/undistorted" if os.path.isdir("/kaggle") else "/tmp/undistorted")
            sparse_dir, images_dir = undistort(sparse_dir, images_dir, work)
            undistorted = True
        # pokračuj bez narovnania, ale zaznamenaj to / continue without undistortion, but record it
        except Exception as e:
            undistort_error = repr(e)
            print("UNDISTORT FAILED, continuing without it:", undistort_error, flush=True)
        t_undist = time.perf_counter() - t0
        print(f"undistort: {undistorted} ({t_undist:.1f}s)", flush=True)

    t0 = time.perf_counter()
    items, xyz, rgb, tracks = load_scene(sparse_dir, images_dir, downscale)
    test_idx = set(range(0, len(items), 8))
    # SK: TEST_FROM_SPLITS=1: testovacie pohľady určí SPLITS_FILE (napr. z druhého videa), nie pravidlo „každý 8.“
    # EN: TEST_FROM_SPLITS=1: SPLITS_FILE names the test views (e.g. from a second video) instead of "every 8th"
    if os.environ.get("TEST_FROM_SPLITS") == "1":
        assert (os.environ.get("EVAL_SET") or "test") == "test", "TEST_FROM_SPLITS nemá validačné pohľady"
        wanted = set(json.loads(Path(os.environ["SPLITS_FILE"]).read_text())["test"])
        test_idx = {i for i, d in enumerate(items) if d["name"] in wanted}
        assert len(test_idx) == len(wanted), "testovacie pohľady chýbajú v rekonštrukcii"
    train = [d for i, d in enumerate(items) if i not in test_idx]
    test = [d for i, d in enumerate(items) if i in test_idx]
    eval_set = os.environ.get("EVAL_SET") or "test"
    assert eval_set in ("test", "val"), eval_set
    evaluated = test
    if eval_set == "val":
        evaluated = [d for i, d in enumerate(items) if i % 8 == 4]
        train = [d for i, d in enumerate(items) if i % 8 not in (0, 4)]
    train_all = len(train)
    split_file, split_key = os.environ.get("SPLITS_FILE"), os.environ.get("SPLIT_KEY")
    if split_file and split_key:
        spl = json.loads(Path(split_file).read_text())
        assert sorted(spl["test"]) == sorted(d["name"] for d in test), "testovacie pohľady nesedia so splits"
        keep_names = set(spl["train"][split_key])
        if eval_set == "val":
            keep_names -= {d["name"] for d in evaluated}
        train = [d for d in train if d["name"] in keep_names]
        assert len(train) == len(keep_names), "niektoré snímky zo splits chýbajú v rekonštrukcii"
    elif train_count and train_count < len(train):
        keep = np.unique(np.round(np.linspace(0, len(train) - 1, train_count)).astype(int))
        train = [train[i] for i in keep]
    # SK: inicializácia len z bodov viditeľných aspoň na 2 trénovacích snímkach (bez úniku z testovacích pohľadov)
    # EN: initialization only from points visible in at least 2 training images (no leak from the test views)
    train_ids = {d["image_id"] for d in train}
    mask = np.array([sum(i in train_ids for i in set(t)) >= 2 for t in tracks])
    points_all = len(xyz)
    # SK: body na kontrolu hĺbky: aspoň 3 snímky, teda spoľahlivejšie než inicializačné minimum
    # EN: points for the depth check: at least 3 images, so more reliable than the minimum for initialization
    points_of = {d["image_id"]: [] for d in evaluated}
    for point, track in zip(xyz, tracks):
        if len(set(track)) >= 3:
            for i in set(track) & points_of.keys():
                points_of[i].append(point)
    xyz, rgb = xyz[mask], rgb[mask]
    print(f"init points: {mask.sum()} of {points_all} (seen by >= 2 train images)", flush=True)
    t_load = time.perf_counter() - t0
    print(f"images: {len(items)} (train {len(train)}, test {len(test)}), points: {len(xyz)}, "
          f"res: {items[0]['image'].shape[1]}x{items[0]['image'].shape[0]}, camera: {items[0]['model']}", flush=True)

    for d in items:
        d["viewmat_t"] = torch.tensor(d["viewmat"], dtype=torch.float32, device=dev)
        d["K_t"] = torch.tensor(d["K"], dtype=torch.float32, device=dev)
        d["image"] = d["image"].to(dev)

    centers = np.stack([-d["viewmat"][:3, :3].T @ d["viewmat"][:3, 3] for d in items])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1)

    pts = torch.tensor(xyz, device=dev)
    dist = knn_mean_dist(pts).clamp_min(1e-7)
    n = pts.shape[0]
    sh_degree = 3
    densify = os.environ.get("DENSIFY") or "default"
    assert densify in ("default", "mcmc"), densify
    mcmc = densify == "mcmc"
    init_scale, init_opacity = (0.1, 0.5) if mcmc else (1.0, 0.1)
    opacity_reg = float(os.environ.get("OPACITY_REG") or (0.01 if mcmc else 0))
    scale_reg = float(os.environ.get("SCALE_REG") or (0.01 if mcmc else 0))
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(pts),
        "scales": torch.nn.Parameter(torch.log(dist * init_scale)[:, None].repeat(1, 3)),
        "quats": torch.nn.Parameter(torch.rand(n, 4, device=dev)),
        "opacities": torch.nn.Parameter(torch.logit(torch.full((n,), init_opacity, device=dev))),
        "sh0": torch.nn.Parameter(((torch.tensor(rgb, device=dev) - 0.5) / C0)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros(n, (sh_degree + 1) ** 2 - 1, 3, device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3,
           "opacities": 5e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    means_sched = torch.optim.lr_scheduler.ExponentialLR(optimizers["means"], gamma=0.01 ** (1.0 / steps))

    options = json.loads(os.environ.get("STRATEGY") or "{}")
    strategy = (MCMCStrategy if mcmc else DefaultStrategy)(verbose=False, **options)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state() if mcmc else strategy.initialize_state(scene_scale=scene_scale)
    absgrad = getattr(strategy, "absgrad", False)
    window = gaussian_window(device=dev)

    def render(d, sh_deg, mode="RGB"):
        H, W = d["image"].shape[:2]
        colors, alphas, info = rasterization(
            means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=torch.cat([params["sh0"], params["shN"]], 1),
            viewmats=d["viewmat_t"][None], Ks=d["K_t"][None], width=W, height=H,
            sh_degree=sh_deg, packed=False, absgrad=absgrad, render_mode=mode)
        if mode == "ED":
            return colors[0, ..., 0], alphas[0, ..., 0]
        return colors[0].clamp(0, 1), info

    # SK: zahrievací render: prípadná JIT kompilácia gsplat sa nezapočíta do času tréningu
    # EN: warm-up render: a possible JIT compilation of gsplat does not count in the training time
    t0 = time.perf_counter()
    with torch.no_grad():
        render(train[0], 0)
    torch.cuda.synchronize()
    t_warmup = time.perf_counter() - t0
    print(f"warmup/JIT: {t_warmup:.1f}s", flush=True)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_train0 = time.perf_counter()
    rng = np.random.default_rng(SEED)
    opacity_reset = os.environ.get("OPACITY_RESET", "1") == "1" and not mcmc
    reset_steps = []
    for step in range(steps):
        d = train[rng.integers(len(train))]
        sh_deg = min(step // 1000, sh_degree)
        img, info = render(d, sh_deg)
        gt = d["image"].float() / 255.0
        if not mcmc:
            strategy.step_pre_backward(params, optimizers, state, step, info)
        l1 = (img - gt).abs().mean()
        s = ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], window)
        loss = 0.8 * l1 + 0.2 * (1 - s)
        if opacity_reg:
            loss = loss + opacity_reg * torch.sigmoid(params["opacities"]).mean()
        if scale_reg:
            loss = loss + scale_reg * torch.exp(params["scales"]).mean()
        loss.backward()
        if not mcmc:
            strategy.step_post_backward(params, optimizers, state, step, info, packed=False)
        if opacity_reset and 0 < step < strategy.refine_stop_iter and step % strategy.reset_every == 0:
            reset_opa(params, optimizers, state, value=strategy.prune_opa * 2.0)
            reset_steps.append(step)
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        means_sched.step()
        # SK: ako v gsplat: presun, pridanie a šum až po kroku optimalizátora
        # EN: as in gsplat: relocation, adding and noise come after the optimizer step
        if mcmc:
            strategy.step_post_backward(params, optimizers, state, step, info, lr=means_sched.get_last_lr()[0])
        if step % 500 == 0 or step == steps - 1:
            print(f"step {step:5d}  loss {loss.item():.4f}  gaussians {params['means'].shape[0]}  "
                  f"{time.perf_counter() - t_train0:.0f}s", flush=True)
    torch.cuda.synchronize()
    t_train = time.perf_counter() - t_train0

    psnrs, ssims, per_view, depth_stats = [], [], [], []
    with torch.no_grad():
        for i, d in enumerate(evaluated):
            img, _ = render(d, sh_degree)
            gt = d["image"].float() / 255.0
            mse = ((img - gt) ** 2).mean().item()
            psnrs.append(10 * math.log10(1.0 / max(mse, 1e-10)))
            ssims.append(ssim(img.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], window).item())
            depth, alpha = render(d, sh_degree, "ED")
            depth_stats.append(depth_errors(depth.cpu().numpy(), alpha.cpu().numpy(),
                                            np.array(points_of[d["image_id"]]).reshape(-1, 3), d["viewmat"], d["K"]))
            per_view.append({"image": d["name"], "psnr": round(psnrs[-1], 3), "ssim": round(ssims[-1], 4),
                             **summarize_depth([depth_stats[-1]])})
            print(f"{eval_set} {d['name']}: PSNR {psnrs[-1]:.2f}  SSIM {ssims[-1]:.4f}", flush=True)
            pair = torch.cat([gt, img], 1).mul(255).byte().cpu().numpy()
            Image.fromarray(pair).save(out_dir / "renders" / f"{Path(d['name']).stem}.png")

    # SK: PSNR na trénovacích pohľadoch: rozdiel oproti testu ukazuje mieru preučenia
    # EN: PSNR on the training views: the difference from the test shows the degree of overfitting
    train_psnrs = []
    with torch.no_grad():
        for d in train:
            mse = ((render(d, sh_degree)[0] - d["image"].float() / 255.0) ** 2).mean().item()
            train_psnrs.append(10 * math.log10(1.0 / max(mse, 1e-10)))

    save_ply(out_dir / "point_cloud.ply", params)
    metrics = {
        "seed": SEED, "densify": densify, "strategy": os.environ.get("STRATEGY", ""),
        "opacity_reg": opacity_reg, "scale_reg": scale_reg, "eval_set": eval_set, "steps": steps, "downscale": downscale,
        "split_file": split_file, "split_key": split_key,
        "resolution": [int(items[0]["image"].shape[1]), int(items[0]["image"].shape[0])],
        "camera_model": items[0]["model"], "undistorted": undistorted, "undistort_error": undistort_error,
        "time_undistort_s": round(t_undist, 1), "time_warmup_jit_s": round(t_warmup, 1),
        "num_images": len(items), "num_train": len(train), "num_train_available": train_all,
        "num_test": len(test), "train_images": [d["name"] for d in train],
        "test_images": [d["name"] for d in test], "eval_images": [d["name"] for d in evaluated],
        f"psnr_{eval_set}_median": round(float(np.median(psnrs)), 3),
        "per_view": per_view,
        "init_points": int(n), "init_points_total_colmap": int(points_all),
        "init_filter": ">=2 train-image observations", "final_gaussians": int(params["means"].shape[0]),
        "scene_scale": scene_scale,
        "opacity_reset": opacity_reset, "opacity_reset_steps": reset_steps,
        "psnr_train": round(float(np.mean(train_psnrs)), 3),
        f"psnr_{eval_set}": round(float(np.mean(psnrs)), 3), f"ssim_{eval_set}": round(float(np.mean(ssims)), 4),
        **summarize_depth(depth_stats),
        "time_load_s": round(t_load, 1), "time_train_s": round(t_train, 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "pycolmap": pycolmap.__version__, "gsplat": gsplat.__version__,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], a[3], int(a[4]) if len(a) > 4 else 7000, int(a[5]) if len(a) > 5 else 4,
         int(a[6]) if len(a) > 6 else 0, int(a[7]) if len(a) > 7 else 0)
