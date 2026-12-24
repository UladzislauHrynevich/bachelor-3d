#!/bin/bash
# SK: Vyhodnotenie série B (LPIPS, grafy) s referenciou expA_n112_30k.
# EN: Evaluation of series B (LPIPS, plots) with the reference expA_n112_30k.
W=/kaggle/working
md5sum $W/eval_expA.py
pip install -q lpips pycolmap==4.2.1
SPARSE=$(dirname "$(find /kaggle/input -path '*colmap_reference_20261203-1427/sparse/0/cameras.bin' | head -1)")
echo "SPARSE=$SPARSE"
RUNS="expB_n*_30k,expA_n112_30k" python $W/eval_expA.py /kaggle/input "$SPARSE" $W/expB_eval 2>&1 | tee $W/expB_eval.log
