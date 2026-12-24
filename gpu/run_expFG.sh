#!/bin/bash
# SK: Série F a G (South Building, N = 50, s funkčným resetom nepriehľadnosti), Kaggle "GPU T4 x2", ~4 h.
#   F: výber 50 snímok — skupiny / náhodne (rovnomerne = expE_s*_n50), gpu/splits/south-building-expF.json
#   G: kompenzácia pri rovnomerných 50 — vyšší prah zahusťovania (grow_grad2d 0.0004)
#      a polovičný tréning (15 000 krokov, zahusťovanie do 7 500)
# Seed 0, 1, 2 pre každú konfiguráciu; pri náhodnom výbere má každý seed inú podmnožinu.
# EN: Series F and G (South Building, N = 50, with a working opacity reset), Kaggle "GPU T4 x2", ~4 h. F: how the images
# are chosen. G: compensation at uniform 50, a higher densification threshold (grow_grad2d 0.0004) and half of the
# training (15 000 steps, densification up to 7 500). Seeds 0, 1, 2 for each configuration; with random choice each seed
# has a different subset.
# SK: V /kaggle/working musia byť train_3dgs.py, geometry.py a splits_expF.json (= gpu/splits/south-building-expF.json).
# EN: /kaggle/working must contain train_3dgs.py, geometry.py and splits_expF.json (=
# gpu/splits/south-building-expF.json).
set -u
W=${W:-/kaggle/working}
IN=${IN:-/kaggle/input}
mkdir -p $W/logs
SPARSE=$(python -c "import glob;print(sorted(glob.glob('$IN/**/colmap_reference_20261203-1427/sparse/0',recursive=True))[0])")
IMAGES=$(dirname "$(python -c "import glob;print(glob.glob('$IN/**/P1180141.JPG',recursive=True)[0])")")
echo "SPARSE=$SPARSE IMAGES=$IMAGES"
[ -n "${SKIP_PIP:-}" ] || pip install -q gsplat==1.5.3 pycolmap==4.2.1
export OPACITY_RESET=1 SPLITS_FILE=$W/splits_expF.json

CUDA_VISIBLE_DEVICES=0 MAX_JOBS=4 python $W/train_3dgs.py "$SPARSE" "$IMAGES" $W/warmup 100 4 1 0 > $W/logs/warmup.log 2>&1 \
  || { tail -30 $W/logs/warmup.log; exit 1; }

run() {  # gpu nazov seed kluc kroky strategia
  local out=$W/$2 log=$W/logs/$2.log
  CUDA_VISIBLE_DEVICES=$1 SEED=$3 SPLIT_KEY=$4 STRATEGY=$6 \
    python $W/train_3dgs.py "$SPARSE" "$IMAGES" $out $5 4 1 0 > $log 2>&1
  echo "$2 exit $?"
  python - $out/metrics.json <<'P'
import json, sys
m = json.load(open(sys.argv[1]))
print("ROW", sys.argv[1].split("/")[-2], m["seed"], m["split_key"], m["num_train"], m["steps"], m["strategy"].replace(" ", ""),
      m["psnr_test"], m["ssim_test"], m["psnr_train"], m["final_gaussians"], m["peak_vram_mb"], m["time_train_s"],
      m["opacity_reset_steps"], ",".join(str(v["psnr"]) for v in m["per_view"]), sep="|", flush=True)
P
}
F() { run $1 expF_$2_s$3_n50 $3 $4 30000 ''; }
G() { run $1 expG_grow4_s$2_n50 $2 rovnomerne50 30000 '{"grow_grad2d": 0.0004}'; }
K() { run $1 expG_kroky15k_s$2_n50 $2 rovnomerne50 15000 '{"refine_stop_iter": 7500}'; }

(F 0 skupiny 0 skupiny50; F 0 nahodne 1 nahodne50_s1; G 0 0; K 0 1; F 0 skupiny 2 skupiny50; G 0 2) &
(F 1 nahodne 0 nahodne50_s0; F 1 skupiny 1 skupiny50; K 1 0; G 1 1; F 1 nahodne 2 nahodne50_s2; K 1 2) &
wait
echo "=== hotovo ==="
