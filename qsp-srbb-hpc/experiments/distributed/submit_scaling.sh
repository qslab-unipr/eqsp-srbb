#!/bin/bash
# Same runs as submit_campaign.sh on more cores (P ranks on P/32 exclusive nodes), same result directories.
#   bash experiments/distributed/submit_scaling.sh Af 8
#   RANKS=32 ARRAY=1-3 MEM=96G bash experiments/distributed/submit_scaling.sh A 10
# Sets: A, Af, A2, A2f. Environment: RANKS (default "64 96 192"), REPS (5), ARRAY, LIMIT (1-00:00:00),
#              MEM (per node, default 80G), ACCOUNT (g_qslab), QOS (cpu_g)

set -e
SET=${1:?set: A, Af, A2 or A2f}
N=${2:?number of qubits}
RANKS=${RANKS:-"64 96 192"}
REPS=${REPS:-5}
ARRAY=${ARRAY:-0-$((REPS - 1))}
LIMIT=${LIMIT:-1-00:00:00}
MEM=${MEM:-80G}
ACCOUNT=${ACCOUNT:-g_qslab}
QOS=${QOS:-cpu_g}

case $SET in
    A)   KERNEL=reference;  CONFIG="configs/state_config_${N}.py";   PHASE="" ;;
    A2)  KERNEL=vectorized; CONFIG="configs/state_config_${N}.py";   PHASE="" ;;
    Af)  KERNEL=reference;  CONFIG="configs/state_config_c_${N}.py"; PHASE="--state True" ;;
    A2f) KERNEL=vectorized; CONFIG="configs/state_config_c_${N}.py"; PHASE="--state True" ;;
    *)   echo "unknown set: $SET"; exit 1 ;;
esac

for P in $RANKS; do
    NODES=$(( (P + 31) / 32 ))
    sbatch --account="$ACCOUNT" --qos="$QOS" --exclusive --nodes="$NODES" --ntasks-per-node=$(( P / NODES )) \
        --array="$ARRAY" --time="$LIMIT" --mem="$MEM" --job-name="${SET}_N${N}_P${P}" \
        slurm/qsp_dist.sbatch --run_name "camp${SET}_N${N}" \
        --state_config "$CONFIG" --epochs 50 --groups 0 --backend "$KERNEL" $PHASE
done
