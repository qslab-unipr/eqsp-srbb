#!/bin/bash
# Joint experiments: distributed training (vectorized kernel, one exclusive 32-core node) combined with the
# optimization strategies. Repetition r has the same target state in every configuration, so the runs are paired;
# strategy "none" with keep_best False is the distributed baseline. One result directory per N:
# results_hpc/joint[f]_N<N>/, summarized with  python -m qsp_hpc.collect results_hpc/jointf_N8
#   bash experiments/joint/submit_joint.sh                                       # full set
#   QUBITS=4 REPS=1 LIMIT=00:20:00 bash experiments/joint/submit_joint.sh         # quick check
#   QUBITS="8" STRATEGIES="cosine restart" KEEP_BEST=False bash experiments/joint/submit_joint.sh
# Environment: QUBITS (default "6 8 10"), STRATEGIES (default: all), KEEP_BEST (default "False True"),
#              PHASE (1: moduli + phases on complex states, 0: moduli only), REPS (5), RANKS (32),
#              LIMIT (06:00:00), MEM (per node, default 32G, 200G for gd_switch with N >= 10),
#              ACCOUNT, QOS (needed above 32 ranks or 125G per job: g_qslab, cpu_g)

set -e
QUBITS=${QUBITS:-"6 8 10"}
STRATEGIES=${STRATEGIES:-"none cosine plateau gd_switch curriculum restart"}
KEEP_BEST=${KEEP_BEST:-"False True"}
PHASE=${PHASE:-1}
REPS=${REPS:-5}
RANKS=${RANKS:-32}
LIMIT=${LIMIT:-06:00:00}
MEM=${MEM:-}
ACCOUNT=${ACCOUNT:-}
QOS=${QOS:-}

NODES=$(( (RANKS + 31) / 32 ))
for N in $QUBITS; do
    if [ "$PHASE" = 1 ]; then
        CONFIG="configs/state_config_c_${N}.py"; EXTRA="--state True"; RUN="jointf_N${N}"
    else
        CONFIG="configs/state_config_${N}.py"; EXTRA=""; RUN="joint_N${N}"
    fi
    for S in $STRATEGIES; do
        JOB_MEM=$MEM
        # full-batch steps: about 5 GB per rank at 10 qubits
        if [ "$S" = gd_switch ] && [ "$N" -ge 10 ]; then JOB_MEM=${MEM:-200G}; fi
        for KB in $KEEP_BEST; do
            sbatch --exclusive --nodes="$NODES" --ntasks-per-node=$(( RANKS / NODES )) --array=0-$((REPS - 1)) \
                --time="$LIMIT" ${JOB_MEM:+--mem=$JOB_MEM} ${ACCOUNT:+--account=$ACCOUNT} ${QOS:+--qos=$QOS} \
                --job-name="${RUN}_${S}_kb${KB:0:1}" slurm/qsp_dist.sbatch --run_name "$RUN" \
                --state_config "$CONFIG" $EXTRA --epochs 50 --groups 0 --backend vectorized \
                --strategy "$S" --keep_best "$KB"
        done
    done
done
