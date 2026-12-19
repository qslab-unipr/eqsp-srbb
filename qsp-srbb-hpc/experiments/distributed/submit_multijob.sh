#!/bin/bash
# Levels split over several SLURM jobs (at most MAX_RANKS ranks each) and assembled after all of them succeed.
# Run with the environment active (python -m qsp_hpc.plan is executed here).
#   bash experiments/distributed/submit_multijob.sh configs/state_config_8.py reference 50 64
# Environment: MAX_RANKS (32), REP (0), STATE (False), EXTRA_ARGS (more qsp_hpc.run options)

set -e
CONFIG=${1:?state config}
BACKEND=${2:?backend}
EPOCHS=${3:?epochs}
TOTAL=${4:?total number of ranks over all jobs}
RUN_NAME=${5:-multijob_$(basename "$CONFIG" .py)_${BACKEND}_e${EPOCHS}}
MAX_RANKS=${MAX_RANKS:-32}
REP=${REP:-0}
STATE=${STATE:-False}
EXTRA_ARGS=${EXTRA_ARGS:-}

PLAN=$(python -m qsp_hpc.plan --state_config "$CONFIG" --ranks "$TOTAL" --max_ranks_per_job "$MAX_RANKS" --state "$STATE")
echo "plan (ranks, tasks):"
echo "$PLAN"

JOBS=()
while read -r RANKS TASKS; do
    ID=$(sbatch --parsable --exclusive --nodes=1 --ntasks-per-node="$RANKS" --time=1-00:00:00 \
         --job-name="mj_${TASKS//,/_}" slurm/qsp_dist.sbatch \
         --state_config "$CONFIG" --backend "$BACKEND" --epochs "$EPOCHS" --groups 1 --state "$STATE" \
         --only_tasks "$TASKS" --rep_index "$REP" --run_name "$RUN_NAME" $EXTRA_ARGS)
    echo "training job $ID: $RANKS ranks, tasks $TASKS"
    JOBS+=("$ID")
done <<< "$PLAN"

DEPENDENCY=$(IFS=:; echo "${JOBS[*]}")
ID=$(sbatch --parsable --dependency=afterok:"$DEPENDENCY" slurm/assemble.sbatch "results_hpc/$RUN_NAME" --jobs "${JOBS[@]}")
echo "assembly job $ID, starts after ${JOBS[*]}"
