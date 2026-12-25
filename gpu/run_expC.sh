#!/bin/bash
# SK: Séria C: vnorené A rovnomerné podmnožiny z gpu/splits/south-building-uniform.json (Kaggle, GPU T4).
# 50 = rovnaká množina ako expA_n50_30k (opakovanie meria šum medzi behmi).
# EN: Series C: nested AND uniform subsets from gpu/splits/south-building-uniform.json (Kaggle, GPU T4). 50 = the same
# set as expA_n50_30k (the repetition measures the noise between runs).
W=/kaggle/working
mkdir -p $W/logs
SPARSE=$(python -c "import glob;print(sorted(glob.glob('/kaggle/input/**/colmap_reference_20261203-1427/sparse/0',recursive=True))[0])")
IMAGES=$(dirname "$(python -c "import glob;print(glob.glob('/kaggle/input/**/P1180141.JPG',recursive=True)[0])")")
echo "SPARSE=$SPARSE IMAGES=$IMAGES"
pip install -q gsplat==1.5.3 pycolmap==4.2.1
# SK: séria bežala bez resetu nepriehľadnosti (chyba v gsplat 1.5.3); train_3dgs.py ho dnes predvolene robí
# EN: the series ran without the opacity reset (a bug in gsplat 1.5.3); today train_3dgs.py does it by default
export OPACITY_RESET=0
for K in ${KEYS:-100 75 50}; do
  N=$(python -c "import json;print(len(json.load(open('$W/splits_uniform.json'))['train']['$K']))")
  echo "=== split $K -> $N snimok ==="
  MAX_JOBS=4 SPLITS_FILE=$W/splits_uniform.json SPLIT_KEY=$K \
    python $W/train_3dgs.py "$SPARSE" "$IMAGES" $W/expC_n${N}_30k 30000 4 1 0 2>&1 | tee $W/logs/expC_n${N}_30k.log
done
echo "=== hotovo ==="
