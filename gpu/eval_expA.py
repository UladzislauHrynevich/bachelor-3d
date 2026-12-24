"""SK: Vyhodnotenie série ExpA: LPIPS, metriky po pohľadoch, grafy a galéria.

Použitie:
    python eval_expA.py <input_root> <colmap_sparse_dir_or_-> <out_dir>

- hľadá <input_root>/**/expA_n*_30k/metrics.json a renders/*.png (ľavá polovica = GT, pravá = render)
- RUNS (premenná prostredia): vzory priečinkov behov oddelené čiarkou, predvolene "expA_n*_30k";
  napr. RUNS="expB_n*_30k,expA_n112_30k" vyhodnotí sériu B s referenciou 112 snímok
- LPIPS (AlexNet) sa počíta, ak je dostupný balík lpips; inak sa vynechá a uvedie v summary.json
- výstupy: summary.csv, per_view.csv, summary.json, fig_metrics_vs_n.png, fig_per_view_heatmap.png,
  fig_trajectory_psnr.png (ak sú pózy), fig_gallery.png

EN: Evaluation of series ExpA: LPIPS, metrics per view, plots and a gallery.

- looks for <input_root>/**/expA_n*_30k/metrics.json and renders/*.png (left half = GT, right = render)
- RUNS (environment variable): patterns of run folders separated by commas, default "expA_n*_30k";
  e.g. RUNS="expB_n*_30k,expA_n112_30k" evaluates series B with the 112-image reference
- LPIPS (AlexNet) is computed if the package lpips is available; otherwise it is left out and noted in summary.json
- outputs: summary.csv, per_view.csv, summary.json, fig_metrics_vs_n.png, fig_per_view_heatmap.png,
  fig_trajectory_psnr.png (if there are poses), fig_gallery.png
"""
import glob
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_pair(path):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    w = a.shape[1] // 2
    return a[:, :w], a[:, w:2 * w]


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def get_lpips():
    try:
        import torch
        import lpips
        net = lpips.LPIPS(net="alex", verbose=False).eval()

        def f(gt, pr):
            t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None] * 2 - 1
            with torch.no_grad():
                return float(net(t(gt), t(pr)).item())
        return f, None
    except Exception as e:  # LPIPS nie je kritický / LPIPS is not critical
        return None, repr(e)


def camera_centers(sparse_dir):
    import pycolmap
    rec = pycolmap.Reconstruction(str(sparse_dir))
    out = {}
    for img in rec.images.values():
        cfw = img.cam_from_world
        if callable(cfw):
            cfw = cfw()
        m = np.asarray(cfw.matrix())
        out[img.name] = -m[:3, :3].T @ m[:3, 3]
    return out


def main(input_root, sparse_dir, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for pat in os.environ.get("RUNS", "expA_n*_30k").split(","):
        for mpath in sorted(glob.glob(f"{input_root}/**/{pat.strip()}/metrics.json", recursive=True)):
            n = int(re.search(r"_n(\d+)_30k", mpath).group(1))
            clash = [str(p.parent) for m, p in runs if m == n]
            assert not clash, f"N={n} je vo viacerých behoch ({clash[0]}, {Path(mpath).parent}); vyhodnoť série zvlášť"
            runs.append((n, Path(mpath)))
    runs.sort(key=lambda r: -r[0])
    assert runs, "nenašli sa žiadne behy " + os.environ.get("RUNS", "expA_n*_30k")
    print("runs:", [n for n, _ in runs], flush=True)

    lp, lp_err = get_lpips()
    print("LPIPS:", "on" if lp else f"off ({lp_err})", flush=True)

    summary, per_view = [], []
    for n, mpath in runs:
        m = json.loads(mpath.read_text())
        rows = []
        for pv in m["per_view"]:
            png = mpath.parent / "renders" / (Path(pv["image"]).stem + ".png")
            gt, pr = load_pair(png)
            row = {"n_train": n, "image": pv["image"], "psnr": pv["psnr"], "ssim": pv["ssim"],
                   "psnr_png": round(psnr(gt, pr), 3)}
            if lp:
                row["lpips"] = round(lp(gt, pr), 4)
            rows.append(row)
        per_view += rows
        s = {"n_train": n, "psnr_mean": m["psnr_test"], "psnr_median": m["psnr_test_median"],
             "ssim_mean": m["ssim_test"], "final_gaussians": m["final_gaussians"],
             "init_points": m["init_points"], "time_train_s": m["time_train_s"],
             "peak_vram_mb": m["peak_vram_mb"]}
        if lp:
            v = [r["lpips"] for r in rows]
            s["lpips_mean"] = round(float(np.mean(v)), 4)
            s["lpips_median"] = round(float(np.median(v)), 4)
        ps = [r["psnr"] for r in rows]
        s["psnr_min"], s["psnr_max"] = min(ps), max(ps)
        s["views_below_15db"] = int(sum(p < 15 for p in ps))
        summary.append(s)
        print(s, flush=True)

    def write_csv(path, rows):
        keys = list(rows[0].keys())
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(path, "w") as f:
            f.write(",".join(keys) + "\n")
            for r in rows:
                f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")

    write_csv(out / "summary.csv", summary)
    write_csv(out / "per_view.csv", per_view)
    (out / "summary.json").write_text(json.dumps(
        {"lpips": bool(lp), "lpips_error": lp_err, "summary": summary, "per_view": per_view}, indent=2))

    ns = [s["n_train"] for s in summary]
    xs = np.arange(len(ns))
    labels = [str(n) for n in ns]

    # 1) metriky vs počet snímok / metrics vs number of images
    k = 3 if lp else 2
    fig, ax = plt.subplots(1, k, figsize=(4.2 * k, 3.6))
    by_n = {n: [r for r in per_view if r["n_train"] == n] for n in ns}
    ax[0].boxplot([[r["psnr"] for r in by_n[n]] for n in ns], positions=xs, widths=0.5)
    ax[0].plot(xs, [s["psnr_mean"] for s in summary], "o-", label="priemer")
    ax[0].set_title("PSNR testovacích pohľadov [dB]")
    ax[0].legend()
    ax[1].boxplot([[r["ssim"] for r in by_n[n]] for n in ns], positions=xs, widths=0.5)
    ax[1].set_title("SSIM")
    if lp:
        ax[2].boxplot([[r["lpips"] for r in by_n[n]] for n in ns], positions=xs, widths=0.5)
        ax[2].set_title("LPIPS (nižšie = lepšie)")
    for a in ax:
        a.set_xticks(xs, labels)
        a.set_xlabel("počet trénovacích snímok")
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "fig_metrics_vs_n.png", dpi=150)
    plt.close(fig)

    # 2) heatmapa PSNR: pohľad x N / PSNR heatmap: view x N
    views = [pv["image"] for pv in by_n[ns[0]]]
    mat = np.array([[next(r["psnr"] for r in by_n[n] if r["image"] == v) for n in ns] for v in views])
    fig, ax = plt.subplots(figsize=(5.5, 7))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=8, vmax=28, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(ns)), labels)
    ax.set_yticks(range(len(views)), [Path(v).stem for v in views], fontsize=8)
    ax.set_xlabel("počet trénovacích snímok")
    ax.set_title("PSNR [dB] po testovacích pohľadoch")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(out / "fig_per_view_heatmap.png", dpi=150)
    plt.close(fig)

    # 3) trajektória kamier s PSNR testovacích pohľadov / camera path with the PSNR of the test views
    if sparse_dir != "-":
        try:
            cc = camera_centers(sparse_dir)
            pts = np.array(list(cc.values()))
            c = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - c)
            p2 = lambda x: (np.asarray(x) - c) @ vt[:2].T
            all2 = p2(pts)
            pick = [ns[0], ns[-1]]
            fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
            for a, n in zip(ax, pick):
                a.plot(all2[:, 0], all2[:, 1], ".", color="0.75", ms=4, label="všetky kamery")
                tv = np.array([p2(cc[r["image"]]) for r in by_n[n]])
                sc = a.scatter(tv[:, 0], tv[:, 1], c=[r["psnr"] for r in by_n[n]], cmap="RdYlGn",
                               vmin=8, vmax=28, s=60, edgecolors="k")
                for r, t in zip(by_n[n], tv):
                    a.annotate(Path(r["image"]).stem[-3:], t, fontsize=7, xytext=(3, 3), textcoords="offset points")
                a.set_title(f"{n} trénovacích snímok")
                a.set_aspect("equal")
                a.legend(loc="lower right", fontsize=7)
            fig.colorbar(sc, ax=ax, shrink=0.8, label="PSNR [dB]")
            fig.savefig(out / "fig_trajectory_psnr.png", dpi=150)
            plt.close(fig)
        except Exception as e:
            print("trajectory plot skipped:", repr(e), flush=True)

    # 4) galéria: najlepší, medián a najhorší pohľad pre každé N / gallery: best, median and worst view for each N
    fig, ax = plt.subplots(len(ns), 3, figsize=(12, 2.2 * len(ns)))
    for i, n in enumerate(ns):
        rs = sorted(by_n[n], key=lambda r: r["psnr"])
        for j, (lab, r) in enumerate([("najlepší", rs[-1]), ("medián", rs[len(rs) // 2]), ("najhorší", rs[0])]):
            png = next(mp for nn, mp in runs if nn == n).parent / "renders" / (Path(r["image"]).stem + ".png")
            ax[i, j].imshow(Image.open(png))
            ax[i, j].set_title(f"N={n} {lab}: {Path(r['image']).stem}, {r['psnr']:.1f} dB", fontsize=8)
            ax[i, j].axis("off")
    fig.suptitle("GT (vľavo) | render (vpravo)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_gallery.png", dpi=110)
    plt.close(fig)
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
