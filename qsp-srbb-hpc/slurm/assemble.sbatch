#!/bin/bash
#SBATCH --job-name=assemble
#SBATCH --output=%x.o%j
#SBATCH --error=%x.e%j
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --ntasks=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00

set -e
source slurm/env.sh
activate_env
python -m qsp_hpc.assemble "$@"
