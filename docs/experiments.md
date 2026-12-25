# Repeating the experiments

What each series changes and its status: [architecture.md, section 13](architecture.md#13-experimental-design). This file says how to run it.

## Without a GPU

| What | How |
|---|---|
| Training subsets | the three `gpu/splits*.py` commands below give files with the same contents as `gpu/splits/*.json` |
| PSNR of every test view, 50 models of series A–G | `docs/data/psnr_per_view.csv`; the columns `priemer`, `median` and `pod_15dB` follow from the 16 values in the row |
| Speed of the rendering server | `docs/data/render_speed.csv`, see [expL.md](expL.md) |

```bash
python gpu/splits.py <images> splits.json
python gpu/splits_uniform_nested.py splits.json splits_uniform.json 50 75 100
python gpu/splits_expF.py splits.json splits_uniform.json splits_expF.json
```

The trained models, the renders and the room video are not in the repository (size, and the video shows a private room).

## Environment

Kaggle, Tesla T4, PyTorch 2.11.0+cu130, gsplat 1.5.3, pycolmap 4.2.1. The first run compiles the CUDA kernels of gsplat (about 12 minutes on a T4). One training of 30,000 steps on South Building took 55 to 57 minutes in series A. `gpu/kaggle.ipynb` prepares the environment and runs the smoke test and COLMAP. A repeated run does not give identical numbers; the spread over three seeds is in `docs/data/psnr_per_view.csv` (series C to G).

## South Building

1. **Images.** The scene South Building (128 photos) from the COLMAP datasets: [south-building.zip](https://github.com/colmap/colmap/releases/download/3.11.1/south-building.zip), 419 MB. Add the images to the notebook as an input.

2. **Camera poses.** One reconstruction of all 128 images, used by every series:

   ```bash
   python gpu/colmap_reference.py <images> colmap_reference_20261203-1427
   ```

   The scripts of the series look for `/kaggle/input/**/colmap_reference_20261203-1427/sparse/0` and for the image `P1180141.JPG`, so keep this folder name and add the result as an input too.

3. **Scripts.** The scripts of the series read everything from `/kaggle/working`:

   ```bash
   cp gpu/*.py gpu/run_*.sh /kaggle/working/
   cp gpu/splits/south-building.json /kaggle/working/splits.json
   cp gpu/splits/south-building-uniform.json /kaggle/working/splits_uniform.json
   cp gpu/splits/south-building-expF.json /kaggle/working/splits_expF.json
   cd /kaggle/working
   ```

4. **Training.**

   | Series | Command |
   |---|---|
   | A | in [expA.md](expA.md) |
   | B | `bash run_expB.sh` |
   | C, seed 0 | `bash run_expC.sh` |
   | C, seeds 1 and 2 | `bash run_expSeeds.sh` |
   | D | `bash run_expD.sh` |
   | E | `SEEDS=0 bash run_expE.sh`, then `SEEDS=1`, `SEEDS=2` (two GPUs) |
   | F and G | `bash run_expFG.sh` (two GPUs) |

   Series A–D ran without the opacity reset. gsplat 1.5.3 never performs it; `gpu/train_3dgs.py` now does it by default, so these series need `OPACITY_RESET=0`. The scripts set it.

5. **Evaluation.** Every run writes `metrics.json` with PSNR and SSIM of each test view, time and GPU memory. The summary with LPIPS and plots needs `pip install lpips matplotlib`:

   ```bash
   python eval_expA.py /kaggle/working - eval_A                                # series A
   RUNS="expB_n*_30k,expA_n112_30k" python eval_expA.py /kaggle/working - eval_B
   RUNS="expE_s0_n*_30k" python eval_expA.py /kaggle/working - eval_E_s0       # one seed at a time
   python eval_seeds.py /kaggle/working seeds_eval                             # series C, mean and spread over the seeds
   ```

   Instead of `-` the folder `sparse/0` can be given; then the plot of PSNR along the camera path is made too. Runs of series D, F and G share one N, so read their `metrics.json` directly.

## Own room

The input is a private video, so the numbers cannot be repeated by others, but the procedure works with any scene. `gpu/room_masks.py` makes masks of the screens, `gpu/room_poses.py` the camera poses, `gpu/run_room.py` runs series V to Y; each script starts with its usage. The scripts are rewritten from the Kaggle notebooks and have not run on a GPU in this form.

## Added repeats

`gpu/run_repeats.py` on Kaggle T4 x2, inputs as above: `B` trains the subsets of series B with the opacity reset and seeds 0, 1, 2
(12 runs), `room` adds seed 2 to series X and Y (8 runs), `FG` adds
9 runs at 50 images: series G at 30,000 steps with densification only up to step 7,500, and two more seeds for each random subset
of series F. The status is planned; so far only checked with a stand-in for training.

## Checked without a GPU

On 2026-12-25 in a fresh copy: the three subset files match, the scripts of series B to G start 46 trainings with the expected number of images, seed and settings (the training replaced by a program that only writes them down), and both evaluation scripts run on made-up results. **Not verified:** the whole procedure on a GPU from this description.
