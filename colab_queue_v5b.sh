#!/usr/bin/env bash
# Start the second Stage-2 run (wide XGB grid + XGB/MLP ensemble) once the first v5 run has exited.
cd /content/dn
while pgrep -f "[m]A_08_recommendation_v5.py --outdir /content/dn/mA_08_v5_out" >/dev/null; do sleep 30; done
# also wait for the link-prediction run (it needs the 2 CPU cores more)
while pgrep -f "[c]olab_full_mA06.sh" >/dev/null; do sleep 30; done
python mA_08_recommendation_v5.py --models fedxgb_bag_wide,fedens --outdir /content/dn/mA_08_v5b_out
