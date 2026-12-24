# experiments/

Results of the 3DGS experiment runs. Each run has its own folder
`experiments/<run_id>/`. The contents of the run folders do not go to git
(see `.gitignore`); only this README is tracked.

## run_id

`<YYYYMMDD>-<scene>-n<num_images>-<short_tag>`, for example
`20261115-southbuilding-n100-baseline`.

## Files of a run

| File | Contents |
|---|---|
| `config.json` | All parameters of the run: scene, number of input images, list of train/test images (or a path to it), resolution, seed, number of iterations, gsplat hyperparameters, COLMAP parameters. |
| `metrics.json` | Results: PSNR, SSIM, LPIPS (mean over the held-out views + each view), COLMAP time, training time, peak VRAM, number of registered cameras, number of COLMAP points, number of Gaussians, model size. |
| `train_log.txt` | Full training log (stdout/stderr). |
| `env.txt` | Environment: platform (Colab/Kaggle), GPU, driver/CUDA, versions of Python, PyTorch, gsplat, COLMAP and FFmpeg, commit hash of the repository. |

## Example of `metrics.json`

```json
{
  "run_id": "20261115-southbuilding-n100-baseline",
  "test_views": 16,
  "psnr": null,
  "ssim": null,
  "lpips": null,
  "registered_cameras": null,
  "colmap_points": null,
  "num_gaussians": null,
  "colmap_time_s": null,
  "train_time_s": null,
  "peak_vram_mb": null,
  "model_size_mb": null
}
```

## Rules

- The held-out test views are fixed for a scene and the same for all runs with different numbers of images.
- Test = every 8th image by name (Mip-NeRF 360 protocol); test images never enter the training. Their neighbours stay in the training set, which must be stated as a limitation for dense video.
- The seed, software versions and resolution are always recorded.
