#!/bin/bash
#SBATCH --job-name=check_env
#SBATCH --output=%x.o%j
#SBATCH --error=%x.e%j
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=2
#SBATCH --mem=8GB
#SBATCH --time=0-00:30:00

# MPI across two nodes + test suite.

set -e
source slurm/env.sh
activate_env

mpirun -np "$SLURM_NTASKS" python -c "from mpi4py import MPI; c = MPI.COMM_WORLD; print(f'rank {c.rank}/{c.size} on {MPI.Get_processor_name()}')"
python -m pytest tests -q -p no:cacheprovider
echo "Environment $ENV_NAME OK"
