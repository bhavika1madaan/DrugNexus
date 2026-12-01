#!/usr/bin/env bash
# Final mA_06_experiment_v2 run on Colab.
# 1) wait for the d256_lr1e-3_g6 tuning config, stop the rest of the grid
#    (gamma=12 and lr=3e-3 were already worse at dim 128);
# 2) pick the config with the best mean INNER-validation MRR over C0,C4,F0,F1;
# 3) run all arms, 3 seeds x 5 outer folds x K=2,3,5 (one process per seed), merge, summarise;
# 4) control: same v2 code with the ORIGINAL CPU hyper-parameters (isolates bug-fix/eval vs training).
cd "$(dirname "$0")"
until grep -q "done d256_lr1e-3_g6" /content/tune.log; do sleep 20; done
pkill -f colab_tune_mA06.sh; pkill -f "mA_06_experiment_v2.py --tune"; sleep 2
BEST=$(python - <<'EOF'
import glob, os, pandas as pd
best=None
for d in glob.glob('/content/tune/d*'):
    f=os.path.join(d,'raw_results.csv')
    if not os.path.isfile(f): continue
    r=pd.read_csv(f)
    if r.groupby('arm').size().min()<5: continue
    s=r.groupby('arm').MRR.mean().mean()
    if best is None or s>best[0]: best=(s,os.path.basename(d))
print(best[1])
EOF
)
DIM=$(echo $BEST | sed -E 's/d([0-9]+)_.*/\1/'); LR=$(echo $BEST | sed -E 's/.*_lr([^_]+)_.*/\1/'); G=$(echo $BEST | sed -E 's/.*_g([0-9.]+)$/\1/')
echo "BEST=$BEST dim=$DIM lr=$LR gamma=$G"
HP="--dim $DIM --lr $LR --gamma $G --epochs 200 --n-neg 64 --batch 256 --rounds 25 --local-epochs 5"
for s in 17 29 41; do
  python mA_06_experiment_v2.py --seeds $s $HP --outdir /content/full_s$s --no-summary > /content/full_s$s.log 2>&1 &
done
wait
mkdir -p mA_06_v2_out
python - <<'EOF'
import pandas as pd
pd.concat([pd.read_csv(f'/content/full_s{s}/raw_results.csv') for s in (17,29,41)]).to_csv('mA_06_v2_out/raw_results.csv',index=False)
EOF
python mA_06_experiment_v2.py $HP --outdir mA_06_v2_out > /content/full_summary.log 2>&1
echo "$BEST" > mA_06_v2_out/chosen_config.txt
python mA_06_experiment_v2.py --dim 32 --n-neg 8 --epochs 12 --batch 2048 --lr 8e-3 --gamma 6 --rounds 5 --local-epochs 3 --no-reciprocal \
   --outdir mA_06_v2_oldhp_out > /content/oldhp.log 2>&1
echo FULL_DONE
