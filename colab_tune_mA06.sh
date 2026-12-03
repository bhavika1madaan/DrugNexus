#!/usr/bin/env bash
# Hyper-parameter selection for mA_06_experiment_v2.py on INNER validation splits
# of each outer training fold (--tune): no outer test edge is ever scored.
set -e
cd "$(dirname "$0")"
OUT=/content/tune; mkdir -p $OUT
for dim in 128 256; do for lr in 1e-3 3e-3; do for gamma in 6 12; do
  tag=d${dim}_lr${lr}_g${gamma}
  python mA_06_experiment_v2.py --tune --seeds 17 --arms C0,C4,F0,F1 --ks 5 \
     --dim $dim --lr $lr --gamma $gamma --epochs 200 --n-neg 64 --rounds 25 --local-epochs 5 \
     --outdir $OUT/$tag --no-summary > $OUT/$tag.log 2>&1
  echo "done $tag"
done; done; done
python - <<'EOF'
import glob, os, pandas as pd
rows=[]
for d in sorted(glob.glob('/content/tune/d*')):
    if not os.path.isdir(d): continue
    r=pd.read_csv(os.path.join(d,'raw_results.csv'))
    for arm,g in r.groupby('arm'): rows.append(dict(config=os.path.basename(d),arm=arm,MRR=g.MRR.mean(),H1=g['Hits@1'].mean(),H10=g['Hits@10'].mean(),n=len(g)))
t=pd.DataFrame(rows); t.to_csv('/content/tune/tune_summary.csv',index=False)
p=t.pivot(index='config',columns='arm',values='MRR'); p['mean']=p.mean(1)
print(p.sort_values('mean',ascending=False).round(4).to_string())
EOF
