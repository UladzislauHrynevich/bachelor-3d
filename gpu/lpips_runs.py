"""SK: LPIPS (AlexNet) z uložených dvojíc „fotka | render“, na CPU. Rovnaký výpočet pre všetky série.
EN: LPIPS (AlexNet) from the saved "photo | render" pairs, on CPU. The same computation for all series.

    pip install lpips
    python lpips_runs.py <počet behov / number of runs> <vzor / pattern> [vzor / pattern ...]
"""
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import lpips
import numpy as np
import torch
from PIL import Image


def tensor(x):
    return torch.from_numpy(x.astype(np.float32) / 255.0).permute(2, 0, 1)[None] * 2 - 1


def main(expected, patterns):
    net, start = lpips.LPIPS(net="alex", verbose=False).eval(), time.time()
    found = sorted({p for pattern in patterns
                    for p in glob.glob(f"{os.environ.get('IN', '/kaggle/input')}/**/{pattern}/metrics.json", recursive=True)})
    print("FOUND", len(found), "expected", expected, flush=True)
    worst = 0.0
    for path in map(Path, found):
        run, m = path.parent.name, json.loads(path.read_text())
        values, diff = [], 0.0
        for view in m["per_view"]:
            pair = np.asarray(Image.open(path.parent / "renders" / (Path(view["image"]).stem + ".png")).convert("RGB"))
            w = pair.shape[1] // 2
            gt, img = pair[:, :w], pair[:, w:2 * w]
            mse = float((((gt.astype(np.float32) - img.astype(np.float32)) / 255.0) ** 2).mean())
            diff = max(diff, abs(10 * math.log10(1.0 / max(mse, 1e-10)) - view["psnr"]))
            with torch.no_grad():
                values.append(float(net(tensor(gt), tensor(img)).item()))
        worst = max(worst, diff)
        print("ROW|" + "|".join(map(str, [run, m.get("seed", 0), m["num_train"], m.get("psnr_test", m.get("psnr_val")), round(diff, 3),
                                         round(float(np.mean(values)), 4), ",".join(f"{v:.4f}" for v in values)])), flush=True)
    print("DONE", len(found), "runs", round(time.time() - start), "s, worst PSNR difference", round(worst, 3), flush=True)
    return 0 if len(found) == expected else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]), sys.argv[2:]))
