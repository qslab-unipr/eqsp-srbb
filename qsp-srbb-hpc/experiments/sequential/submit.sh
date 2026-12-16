#!/bin/bash
# Sequential campaign (main.py), one job array per number of qubits.
#   bash experiments/sequential/submit.sh                        # moduli, original training
#   PHASE=1 bash experiments/sequential/submit.sh                # moduli + phases (complex states)
#   STRATEGY=cosine bash experiments/sequential/submit.sh        # with an optimization strategy (strategies/)
# Environment: QUBITS (default "2 3 4 5 6 7 8"), STRATEGY (none, cosine, plateau, gd_switch, curriculum, restart),
#              PHASE (0/1), REPS (default 20, 30 with PHASE=1)

set -e
QUBITS=${QUBITS:-"2 3 4 5 6 7 8"}
STRATEGY=${STRATEGY:-none}
PHASE=${PHASE:-0}
if [ "$PHASE" = 1 ]; then REPS=${REPS:-30}; else REPS=${REPS:-20}; fi

for N in $QUBITS; do
    if [ "$PHASE" = 1 ]; then
        ARGS="--state_config configs/state_config_c_${N}.py --state True"; NAME="seq_${STRATEGY}_phase_${N}"
    else
        ARGS="--state_config configs/state_config_${N}.py"; NAME="seq_${STRATEGY}_${N}"
    fi
    sbatch --array=0-$((REPS - 1)) --job-name="$NAME" slurm/qsp_seq.sbatch $ARGS --strategy "$STRATEGY"
done
