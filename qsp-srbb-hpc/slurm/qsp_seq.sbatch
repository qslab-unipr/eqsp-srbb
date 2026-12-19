#!/bin/bash
#SBATCH --job-name=qsp_seq
#SBATCH --output=%x.o%j
#SBATCH --error=%x.e%j
#SBATCH --nodes=1
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --nodelist=wn80,wn81,wn82,wn83,wn84,wn85,wn86,wn88,wn90,wn92,wn95
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --ntasks-per-node=6

# Sequential pipeline (main.py), same resources as the original sequential campaign; the arguments are passed
# to main.py, the array index is --rep_index.
#   sbatch --array=0-19 slurm/qsp_seq.sbatch --state_config configs/state_config_8.py [--state True] [--strategy cosine]

set -e
source slurm/env.sh
activate_env

echo "job $SLURM_JOB_ID, repetition ${SLURM_ARRAY_TASK_ID:-0}: $*"
python main.py --rep_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
