#!/bin/bash
# SK: Séria D (16.12.2026, Kaggle T4, 5 h 40 min): dá sa pri 50 snímkach kvalita vyrovnať nastavením zahusťovania (DefaultStrategy)?
#   G = grow_grad2d 0.0004, R = refine_stop_iter 7500, GR = oboje; seed 0, 1, 2; podmnožina "50" ako v sérii C.
# Prepis bunky %%bash z notebooku na Kaggli. Bunka navyše dopĺňala do train_3dgs.py premenné SEED a STRATEGY (sed);
# teraz sú priamo v skripte. OPACITY_RESET=0 zachováva vtedajšie správanie: gsplat 1.5.3 reset nevykonal.
# EN: Series D (16.12.2026, Kaggle T4, 5 h 40 min): can the quality at 50 images be recovered by the densification
# settings (DefaultStrategy)? G = grow_grad2d 0.0004, R = refine_stop_iter 7500, GR = both; seeds 0, 1, 2; subset "50"
# as in series C. Rewritten from a %%bash cell of the Kaggle notebook. The cell also added the variables SEED and
# STRATEGY to train_3dgs.py (sed); now they are in the script. OPACITY_RESET=0 keeps the behaviour of that time: gsplat
# 1.5.3 did not do the reset.
# SK: V /kaggle/working musia byť train_3dgs.py, geometry.py a splits_uniform.json (=
# gpu/splits/south-building-uniform.json).
# EN: /kaggle/working must contain train_3dgs.py, geometry.py and splits_uniform.json (=
# gpu/splits/south-building-uniform.json).
W=${W:-/kaggle/working}
IN=${IN:-/kaggle/input}
mkdir -p $W/logs
SPARSE=$(python -c "import glob;print(sorted(glob.glob('$IN/**/colmap_reference_20261203-1427/sparse/0',recursive=True))[0])")
IMAGES=$(dirname "$(python -c "import glob;print(glob.glob('$IN/**/P1180141.JPG',recursive=True)[0])")")
echo "SPARSE=$SPARSE IMAGES=$IMAGES"
[ -n "${SKIP_PIP:-}" ] || pip install -q gsplat==1.5.3 pycolmap==4.2.1
export OPACITY_RESET=0 MAX_JOBS=4 SPLITS_FILE=$W/splits_uniform.json SPLIT_KEY=50
for S in 0 1 2; do
  for C in G R GR; do
    case $C in
      G)  ST='{"grow_grad2d": 0.0004}' ;;
      R)  ST='{"refine_stop_iter": 7500}' ;;
      GR) ST='{"grow_grad2d": 0.0004, "refine_stop_iter": 7500}' ;;
    esac
    NAME=expD${C}_s${S}_n50_30k
    echo "=== expD$C seed $S $ST $(date +%T) ==="
    SEED=$S STRATEGY=$ST python $W/train_3dgs.py "$SPARSE" "$IMAGES" $W/$NAME 30000 4 1 0 > $W/logs/$NAME.log 2>&1
    grep -E '^test |"psnr_test"|"ssim_test"|"time_train_s"|"final_gaussians"|Error' $W/logs/$NAME.log
  done
done
echo "=== hotovo $(date +%T) ==="
