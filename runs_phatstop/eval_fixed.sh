#!/bin/bash
# Approach 3: evaluate every p_hat-stopped model on the fixed instance (env_seed 0, seeds 1..500, same as
# approaches 1 and 2) together with TaS, TTPS and Uniform at delta = delta'. Run from the repo root:
#   bash runs_phatstop/eval_fixed.sh
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=runs_phatstop/fixed_instance
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -1 | cut -d, -f1)}
for js in runs_phatstop/dp*/models/sequential/*/phat_stop_1.json; do
    [ -f "$js" ] || { echo "no phat_stop_1.json yet"; exit 1; }
    mdir=$(dirname "$js"); dp=$(basename "$(dirname "$(dirname "$(dirname "$mdir")")")"); dp=${dp#dp}
    read -r step N stopped <<< "$($PY -c "import json; j=json.load(open('$js')); print(j['stopping_step'], '$mdir'.rsplit('_',2)[1], j['stopped'])")"
    x=$($PY -c "import math; print(round(math.log(1/$dp), 6))")
    echo "=== delta'=$dp  x=ln(1/delta')=$x  N=$N  model step $step (stopped by p_hat: $stopped)  GPU $CUDA_VISIBLE_DEVICES"
    nice -n 10 $PY eval_fixed_instance.py --algos TaS TTPS Uniform ICPE --logs $x --icpe_N $N --steps $step \
        --icpe_path "$mdir/icpe_{steps}_{seed}.pkl" --out $OUT
done
$PY make_results_table.py --dir $OUT
$PY make_error_table.py --dir $OUT
$PY plot_fixed_instance.py --dir $OUT
$PY make_results_png.py --dir $OUT
$PY make_phatstop_summary.py
