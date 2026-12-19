# Sourced by every job script: conda environment and MPI modules (GCC 8.3 + Open MPI 4.1.8).
ENV_NAME=${ENV_NAME:-qsp_srbb}
MPI_MODULES=${MPI_MODULES:-"gnu8/8.3.0 openmpi4/4.1.8"}

activate_env() {
    module load miniconda3
    source "$CONDA_PREFIX/etc/profile.d/conda.sh"
    conda activate "$ENV_NAME"
    module load $MPI_MODULES
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONWARNINGS=ignore MPLBACKEND=Agg
}
