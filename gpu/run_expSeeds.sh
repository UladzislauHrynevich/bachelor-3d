#!/bin/bash
# SK: Opakovanie série C so seedom 1 a 2 (16.12.2026, Kaggle T4). Rovnaké podmnožiny ako run_expC.sh,
# výstupy expS1_n*_30k a expS2_n*_30k. Na Kaggli sa to spustilo ako bunka %%bash, ktorá
# (1) prepísala riadok SEED = 0 v train_3dgs.py na čítanie premennej SEED (teraz už priamo v repozitári)
# a (2) vyrobila run_s1.sh / run_s2.sh z run_expC.sh nahradením expC_n -> expS${S}_n a export SEED=$S.
# Súhrn cez seedy: python gpu/eval_seeds.py /kaggle/input seeds_eval
# EN: Repetition of series C with seeds 1 and 2 (16.12.2026, Kaggle T4). Same subsets as run_expC.sh, outputs
# expS1_n*_30k and expS2_n*_30k. On Kaggle it ran as a %%bash cell that (1) changed the line SEED = 0 in train_3dgs.py
# to read the variable SEED (now done in the repository) and (2) made run_s1.sh / run_s2.sh from run_expC.sh by
# replacing expC_n -> expS${S}_n and adding export SEED=$S. Summary over the seeds: python gpu/eval_seeds.py
# /kaggle/input seeds_eval
W=/kaggle/working
for S in 1 2; do
  sed -e "s/expC_n/expS${S}_n/g" -e "s/^for K/export SEED=$S; for K/" $W/run_expC.sh > $W/run_s$S.sh
  bash $W/run_s$S.sh
done
