#!/bin/bash
#SBATCH --job-name=qsp_dist
#SBATCH --output=%x.o%j
#SBATCH --error=%x.e%j
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --constraint=epyc7002

# Distributed run; the arguments are passed to qsp_hpc.run, the array index is the default --rep_index.
#   sbatch --exclusive --nodes=1 --ntasks-per-node=32 slurm/qsp_dist.sbatch --state_config configs/state_config_8.py

set -e
source slurm/env.sh
activate_env

echo "job $SLURM_JOB_ID: $SLURM_NTASKS ranks on $SLURM_JOB_NUM_NODES nodes ($SLURM_JOB_NODELIST)"
echo "arguments: $*"
mpirun -np "$SLURM_NTASKS" python -m qsp_hpc.run --rep_index "${SLURM_ARRAY_TASK_ID:-0}" "$@"
