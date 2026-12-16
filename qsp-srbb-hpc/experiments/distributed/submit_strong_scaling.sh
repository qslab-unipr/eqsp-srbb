#!/bin/bash
# Strong scaling: fixed problem, increasing ranks, pure data parallel (G=1) and auto plan (G=0).
#   bash experiments/distributed/submit_strong_scaling.sh 8 reference 5
# Environment: REPS (5), RANKS (default "1 2 4 8 16 32 64 128"), CORES_PER_NODE (32), SBATCH_EXTRA

set -e
N=${1:?number of qubits}
BACKEND=${2:-reference}
EPOCHS=${3:-50}
REPS=${REPS:-5}
RANKS=${RANKS:-"1 2 4 8 16 32 64 128"}
CORES_PER_NODE=${CORES_PER_NODE:-32}
RUN_NAME="strong_N${N}_${BACKEND}_e${EPOCHS}"

for P in $RANKS; do
    NODES=$(( (P + CORES_PER_NODE - 1) / CORES_PER_NODE ))
    PPN=$(( (P + NODES - 1) / NODES ))
    for G in 1 0; do
        if [ "$P" -eq 1 ] && [ "$G" -eq 0 ]; then continue; fi
        sbatch --exclusive --nodes=$NODES --ntasks-per-node=$PPN --array=0-$((REPS - 1)) $SBATCH_EXTRA \
               --job-name="ss${N}_${BACKEND:0:3}_P${P}_G${G}" slurm/qsp_dist.sbatch \
               --state_config configs/state_config_${N}.py --backend $BACKEND --epochs $EPOCHS \
               --groups $G --run_name $RUN_NAME
    done
done
