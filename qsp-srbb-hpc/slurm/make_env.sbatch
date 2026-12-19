#!/bin/bash
#SBATCH --job-name=make_env
#SBATCH --output=%x.o%j
#SBATCH --error=%x.e%j
#SBATCH --partition=cpu
#SBATCH --qos=cpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --mem=8GB
#SBATCH --time=0-01:00:00

# Conda environment of the repository, with mpi4py built against the cluster MPI.
#   sbatch slurm/make_env.sbatch && sbatch slurm/check_env.sbatch

set -e
source slurm/env.sh

module load miniconda3
source "$CONDA_PREFIX/etc/profile.d/conda.sh"
module load $MPI_MODULES

conda config --set solver classic
ENV_PATH="$HOME/.conda/envs/$ENV_NAME"
if [ -d "$ENV_PATH" ]; then
    conda remove --yes --prefix "$ENV_PATH" --all
fi
conda create --yes --prefix "$ENV_PATH" python=3.10 pip
conda activate "$ENV_PATH"

grep -v mpi4py requirements.txt > "/tmp/req_$SLURM_JOB_ID.txt"
pip install -r "/tmp/req_$SLURM_JOB_ID.txt"

# conda's compiler_compat/ld ignores the system library paths: linking against the cluster MPI would fail
if [ -f "$ENV_PATH/compiler_compat/ld" ]; then
    mv "$ENV_PATH/compiler_compat/ld" "$ENV_PATH/compiler_compat/ld.conda-bak"
fi
env MPICC="$(which mpicc)" pip install --no-binary=mpi4py --no-cache-dir "mpi4py>=4.0"
python -c "import mpi4py; from mpi4py import MPI; print('mpi4py', mpi4py.__version__, '|', MPI.Get_library_version().splitlines()[0])"
echo "Environment $ENV_NAME ready in $ENV_PATH"
