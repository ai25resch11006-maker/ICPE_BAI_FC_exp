#!/bin/bash
# Approach 3: train each run until the pooled p_hat exceeds 1 - delta', then stop (no Prop. B.12, no held-out test).
# Runs "delta':delta_train:N". A run starts only when fewer than MAX_RUNS of ours are active, a GPU not used
# by us has enough free memory (N=100: MIN_FREE_100 MiB, N=300: MIN_FREE_300 MiB) and <= MAX_UTIL % load,
# and the server has >= MIN_RAM_GB RAM available. Low CPU/IO priority. Start from the repo root:
#   nohup bash runs_phatstop/launch_polite.sh > runs_phatstop/launcher.log 2>&1 &  disown
cd "$(dirname "$0")/.."
PY=${PY:-python}
RUNS=${RUNS:-"0.1:0.09:100 0.05:0.04:100 0.01:0.005:300"}
MAX_RUNS=${MAX_RUNS:-2}
MIN_FREE_100=${MIN_FREE_100:-10000}
MIN_FREE_300=${MIN_FREE_300:-20000}
MAX_UTIL=${MAX_UTIL:-30}
MIN_RAM_GB=${MIN_RAM_GB:-80}
WAIT=${WAIT:-300}
SETTLE=${SETTLE:-180}
BUDGET=${BUDGET:-60000}
RULE=${RULE:-gt}
SEED=${SEED:-1}
K=${K:-4}

declare -A GPU_OF
reap() { for pid in "${!GPU_OF[@]}"; do kill -0 "$pid" 2>/dev/null || unset "GPU_OF[$pid]"; done; }
pick_gpu() {   # $1 = MiB needed
    local taken=" ${GPU_OF[*]:-} "
    nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv,noheader,nounits |
    while IFS=', ' read -r idx mem util; do
        if [ "$mem" -ge "$1" ] && [ "$util" -le "$MAX_UTIL" ] && [[ "$taken" != *" $idx "* ]]; then echo "$idx"; break; fi
    done
}

echo "p_hat-stop launcher started $(date): runs {$RUNS}, rule $RULE, budget $BUDGET, max $MAX_RUNS at once"
for run in $RUNS; do
    IFS=: read -r dp d N <<< "$run"
    need=$MIN_FREE_100; [ "$N" -gt 100 ] && need=$MIN_FREE_300
    while true; do
        reap
        ram=$(free -g | awk '/^Mem:/{print $7}')
        gpu=$(pick_gpu "$need")
        if [ "${#GPU_OF[@]}" -lt "$MAX_RUNS" ] && [ -n "$gpu" ] && [ "$ram" -ge "$MIN_RAM_GB" ]; then break; fi
        echo "$(date '+%F %T') waiting for delta'=$dp (N=$N, needs ${need} MiB): our runs ${#GPU_OF[@]}/$MAX_RUNS, free GPU '${gpu:-none}', RAM ${ram} GB"
        sleep "$WAIT"
    done
    window=$($PY -c "import math; print(max(1, math.ceil(0.1 / $d)))")
    acc=$($PY -c "print(round(1 - $dp, 10))")
    dir=runs_phatstop/dp$dp
    mkdir -p "$dir"
    echo "$(date '+%F %T') START delta'=$dp (stop when p_hat $RULE $acc) delta_train=$d N=$N window=$window on GPU $gpu"
    ( cd "$dir" && CUDA_VISIBLE_DEVICES=$gpu WANDB_MODE=offline PYTHONUNBUFFERED=1 \
        PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        nice -n 10 ionice -c 3 $PY ../../main.py --num_actions $K --seed $SEED --delta $d --horizon $N \
        --max_training_steps $BUDGET --p_hat_window $window --phat_stop $acc --phat_stop_rule $RULE \
        > train.log 2>&1 < /dev/null
      echo "$(date '+%F %T') END delta'=$dp (exit code $?)" ) &
    GPU_OF[$!]=$gpu
    sleep "$SETTLE"
done
wait
echo "all p_hat-stop runs finished $(date)"
