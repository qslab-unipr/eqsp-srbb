#!/bin/bash
# Distributed campaign on 32 cores (one exclusive AMD EPYC node), 5 repetitions paired by target state.
#   bash experiments/distributed/submit_campaign.sh A     # original kernel
#   bash experiments/distributed/submit_campaign.sh A2    # vectorized kernel
#   bash experiments/distributed/submit_campaign.sh B     # vectorized, --keep_best, --patience 0 and 5
# Sets ending in "f" (Af, A2f, Bf) also train the phases on complex states.
# Environment: QUBITS (default "2 3 4 5 6 7 8"), REPS (5), SEQ=1 (also 1-core runs of A/A2), PAR=0 (skip 32 cores),
#              LIMIT, MEM

set -e
SET=${1:?set: A, A2, B, Af, A2f or Bf}
QUBITS=${QUBITS:-"2 3 4 5 6 7 8"}
REPS=${REPS:-5}
SEQ=${SEQ:-0}
PAR=${PAR:-1}
LIMIT=${LIMIT:-}
MEM=${MEM:-}

case $SET in
    *f) BASE=${SET%f}; TAG=f; PHASE="--state True" ;;
    *)  BASE=$SET;     TAG="";  PHASE="" ;;
esac

submit() {  # ranks job_name time_limit run_name [qsp_hpc.run options]
    local ranks=$1 name=$2 limit=$3 run=$4
    shift 4
    sbatch --exclusive --nodes=1 --ntasks-per-node="$ranks" --array=0-$((REPS - 1)) --time="${LIMIT:-$limit}" \
        ${MEM:+--mem=$MEM} --job-name="$name" slurm/qsp_dist.sbatch --run_name "$run" "$@"
}

for N in $QUBITS; do
    if [ -n "$TAG" ]; then CONFIG="configs/state_config_c_${N}.py"; else CONFIG="configs/state_config_${N}.py"; fi
    COMMON="--state_config $CONFIG --epochs 50 --groups 0 $PHASE"
    case $BASE in
        A|A2)
            if [ "$BASE" = A ]; then KERNEL=reference; else KERNEL=vectorized; fi
            if [ "$SEQ" = 1 ]; then
                submit 1 "${SET}_N${N}_P1" 1-12:00:00 "camp${SET}_N${N}" $COMMON --backend $KERNEL
            fi
            if [ "$PAR" = 1 ]; then
                submit 32 "${SET}_N${N}_P32" 04:00:00 "camp${SET}_N${N}" $COMMON --backend $KERNEL
            fi ;;
        B)
            for PAT in 0 5; do
                submit 32 "${SET}_N${N}_p${PAT}" 04:00:00 "keepbest${TAG}_N${N}_p${PAT}" $COMMON --backend vectorized \
                    --keep_best True --patience "$PAT"
            done ;;
        *)  echo "unknown set: $SET"; exit 1 ;;
    esac
done
