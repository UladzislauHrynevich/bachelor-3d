# Séria ExpA — počet trénovacích snímok

Skripty pochádzajú z Kaggle (notebooky `notebooka3a50c65a6` — tréning, `notebook866ccb0dca` — vyhodnotenie, december 2026).
Odvtedy boli rozšírené. `OPACITY_RESET=0` zachová vtedajšie správanie: gsplat 1.5.3 reset nepriehľadnosti nevykonal,
dnešný skript ho predvolene robí. Celý postup je v [experiments.md](experiments.md).

- `gpu/train_3dgs.py` — tréning 3DGS (gsplat) nad rekonštrukciou COLMAP, výstup `metrics.json`, `point_cloud.ply`, `renders/*.png`.
- `gpu/eval_expA.py` — LPIPS, metriky po pohľadoch, grafy (`fig_metrics_vs_n.png`, `fig_per_view_heatmap.png`, `fig_trajectory_psnr.png`, `fig_gallery.png`).

## Spustenie (Kaggle, GPU T4)

```bash
# pre N in 112 100 75 50:
OPACITY_RESET=0 python gpu/train_3dgs.py <sparse/0> <images> /kaggle/working/expA_n${N}_30k 30000 4 1 ${N}
python gpu/eval_expA.py /kaggle/input <sparse/0> /kaggle/working/expA_eval
```

## Nastavenia

seed 0, 30 000 krokov, downscale 4 (773×578), undistort na PINHOLE, testovací je každý 8. snímok podľa mena (16 pohľadov),
trénovacia podmnožina rovnomerne cez `np.linspace` (podmnožiny **nie sú vnorené**), inicializácia z bodov COLMAP
viditeľných aspoň na 2 trénovacích snímkach. Tesla T4, torch 2.11.0+cu130, pycolmap 4.2.1.

## Výsledky

| N | PSNR priemer | PSNR medián | SSIM | LPIPS | pohľady < 15 dB | tréning [s] | VRAM [MB] |
|---|---|---|---|---|---|---|---|
| 112 | 20.733 | 19.770 | 0.7932 | 0.1661 | 1 | 3418.6 | 2830.3 |
| 100 | 20.495 | 20.125 | 0.7866 | 0.1830 | 1 | 3415.6 | 2794.7 |
| 75 | 16.649 | 18.230 | 0.6543 | 0.3337 | 6 | 3367.2 | 2662.1 |
| 50 | 19.675 | 20.126 | 0.7395 | 0.1823 | 0 | 3335.8 | 2586.8 |
