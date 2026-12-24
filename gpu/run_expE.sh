#!/bin/bash
# SK: Séria E: opakovanie série C (+ 112 snímok) s funkčným resetom nepriehľadnosti (OPACITY_RESET=1).
# Kaggle "GPU T4 x2": dva behy naraz, každý na jednej karte. Jedna relácia = jeden seed:
#   SEEDS=0 bash run_expE.sh     (potom SEEDS=1, SEEDS=2)
# EN: Series E: series C repeated (+ 112 images) with a working opacity reset (OPACITY_RESET=1). Kaggle "GPU T4 x2": two
# runs at once, each on one card. One session = one seed: SEEDS=0 bash run_expE.sh, then SEEDS=1, SEEDS=2.
# SK: V /kaggle/working musia byť train_3dgs.py, geometry.py a splits_uniform.json.
# EN: /kaggle/working must contain train_3dgs.py, geometry.py and splits_uniform.json.
set -u
W=/kaggle/working
mkdir -p $W/logs
SPARSE=$(python -c "import glob;print(sorted(glob.glob('/kaggle/input/**/colmap_reference_20261203-1427/sparse/0',recursive=True))[0])")
IMAGES=$(dirname "$(python -c "import glob;print(glob.glob('/kaggle/input/**/P1180141.JPG',recursive=True)[0])")")
echo "SPARSE=$SPARSE IMAGES=$IMAGES"
pip install -q gsplat==1.5.3 pycolmap==4.2.1
export OPACITY_RESET=1

# SK: Prvý krátky beh skompiluje CUDA jadrá a narovná snímky, aby si to dva procesy nerobili navzájom.
# EN: The first short run compiles the CUDA kernels and undistorts the images, so that two processes do not do it at the
# same time.
CUDA_VISIBLE_DEVICES=0 MAX_JOBS=4 python $W/train_3dgs.py "$SPARSE" "$IMAGES" $W/warmup 100 4 1 50 > $W/logs/warmup.log 2>&1 \
  || { tail -30 $W/logs/warmup.log; exit 1; }

train() {  # gpu seed N
  local out=$W/expE_s$2_n$3_30k
  if [ "$3" = 112 ]; then unset SPLITS_FILE SPLIT_KEY; else export SPLITS_FILE=$W/splits_uniform.json SPLIT_KEY=$3; fi
  CUDA_VISIBLE_DEVICES=$1 SEED=$2 python $W/train_3dgs.py "$SPARSE" "$IMAGES" $out 30000 4 1 0 > $W/logs/$(basename $out).log 2>&1
  echo "$(basename $out) exit $?"
  grep -E '"(psnr_test|psnr_train|ssim_test|final_gaussians|time_train_s|opacity_reset)"' $W/logs/$(basename $out).log
}
for S in ${SEEDS:-0}; do
  (train 0 $S 112; train 0 $S 75) &
  (train 1 $S 100; train 1 $S 50) &
  wait
done
echo "=== hotovo ==="
