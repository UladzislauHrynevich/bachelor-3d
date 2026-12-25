#!/bin/bash
# SK: Séria B: vnorené trénovacie podmnožiny z gpu/splits/south-building.json (Kaggle, GPU T4).
# 1.0 (112 snímok) sa neopakuje: je zhodná s expA_n112_30k (rovnaká množina, seed 0).
# EN: Series B: nested training subsets from gpu/splits/south-building.json (Kaggle, GPU T4). 1.0 (112 images) is not
# repeated: it is the same as expA_n112_30k (same set, seed 0).
W=/kaggle/working
mkdir -p $W/logs
SPARSE=$(python -c "import glob;print(sorted(glob.glob('/kaggle/input/**/colmap_reference_20261203-1427/sparse/0',recursive=True))[0])")
IMAGES=$(dirname "$(python -c "import glob;print(glob.glob('/kaggle/input/**/P1180141.JPG',recursive=True)[0])")")
echo "SPARSE=$SPARSE IMAGES=$IMAGES"
pip install -q gsplat==1.5.3 pycolmap==4.2.1
# SK: séria bežala bez resetu nepriehľadnosti (chyba v gsplat 1.5.3); train_3dgs.py ho dnes predvolene robí
# EN: the series ran without the opacity reset (a bug in gsplat 1.5.3); today train_3dgs.py does it by default
export OPACITY_RESET=0
for K in ${KEYS:-0.9 0.7 0.5 0.3}; do
  N=$(python -c "import json;print(len(json.load(open('$W/splits.json'))['train']['$K']))")
  echo "=== split $K -> $N snimok ==="
  MAX_JOBS=4 SPLITS_FILE=$W/splits.json SPLIT_KEY=$K \
    python $W/train_3dgs.py "$SPARSE" "$IMAGES" $W/expB_n${N}_30k 30000 4 1 0 2>&1 | tee $W/logs/expB_n${N}_30k.log
done
echo "=== hotovo ==="
