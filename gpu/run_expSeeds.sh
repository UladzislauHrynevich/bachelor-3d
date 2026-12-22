#!/bin/bash
# Opakovanie série C so seedom 1 a 2 (16.12.2026, Kaggle T4). Rovnaké podmnožiny ako run_expC.sh,
# výstupy expS1_n*_30k a expS2_n*_30k. Na Kaggli sa to spustilo ako bunka %%bash, ktorá
# (1) prepísala riadok SEED = 0 v train_3dgs.py na čítanie premennej SEED (teraz už priamo v repozitári)
# a (2) vyrobila run_s1.sh / run_s2.sh z run_expC.sh nahradením expC_n -> expS${S}_n a export SEED=$S.
# Súhrn cez seedy: python gpu/eval_seeds.py /kaggle/input seeds_eval
W=/kaggle/working
for S in 1 2; do
  sed -e "s/expC_n/expS${S}_n/g" -e "s/^for K/export SEED=$S; for K/" $W/run_expC.sh > $W/run_s$S.sh
  bash $W/run_s$S.sh
done
