# Variational QSP-SRBB: optimization strategies and distributed training

Variational quantum state preparation with the SRBB decomposition (QSP-SRBB), trained level by level. An *N*-qubit
state is prepared by one variational block per level (2, 3, ..., *N* qubits) for the moduli of the amplitudes and, for
complex states, one more block on *N* qubits for the phases. Each block is trained independently of the others.

The folder contains four versions of the training, the scripts to run them and their reference results:

| version | entry point | what changes |
|---|---|---|
| sequential | `main.py` | original training of each level (Adam) |
| optimization strategies | `main.py --strategy <name>` | training schedule of each level |
| distributed | `python -m qsp_hpc.run` | levels in parallel over groups of MPI ranks, data parallelism inside a level |
| joint | `python -m qsp_hpc.run --strategy <name>` | distributed training with the optimization strategies |

Contents: [Quick start](#quick-start-on-a-single-machine) · [Cluster setup](#cluster-setup) ·
[Reproducing the experiments](#reproducing-the-experiments) · [Reading the results](#reading-the-results) ·
[Reference results](#reference-results) · [Options](#options) · [Code layout](#code-layout) ·
[Known issues](#known-issues)

All commands are run from this folder (`qsp-srbb-hpc/`).

## Quick start on a single machine

Requirements: Python 3.10 and an MPI library (Open MPI or MPICH).

```bash
python3.10 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export MPLBACKEND=Agg OMP_NUM_THREADS=1      # no plot windows, one thread per MPI rank
python -m pytest tests -q                    # expected: 70 passed, 1 xfailed
```

**1. Distributed run**, 4 qubits, moduli and phases, 4 MPI ranks (about 10 s on a laptop):

```bash
mpirun -np 4 python -m qsp_hpc.run --state_config configs/state_config_c_4.py --state True \
    --backend vectorized --run_name quick
```

The run ends with the final metrics and the path of its JSON file in `results_hpc/quick/`. This is the same problem as
`results/distributed/campA2f_N4/N4_rep0_*.json`: the trace distance must be about 1e-15 and the trained parameters must
agree with the published ones up to rounding, although those were obtained on 32 ranks.

**2. Joint run**, same problem with a strategy, then the summary of the two runs:

```bash
mpirun -np 4 python -m qsp_hpc.run --state_config configs/state_config_c_4.py --state True \
    --backend vectorized --run_name quick --strategy cosine
python -m qsp_hpc.collect results_hpc/quick
```

**3. Sequential run**, 2 qubits, moduli only (about 1 min):

```bash
python main.py --state_config configs/state_config_2.py
```

Without `mpi4py`, `qsp_hpc` runs serially. If the pinned SciPy cannot be imported on a recent macOS, use Python 3.11 and
`pip install "scipy>=1.16"`: the test suite gives the same result.

## Cluster setup

The scripts are written for SLURM and for the cluster used in the experiments. On another cluster, first edit:

| file | what to adapt |
|---|---|
| `slurm/env.sh` | `module load miniconda3`, `MPI_MODULES` (default `gnu8/8.3.0 openmpi4/4.1.8`) |
| `slurm/*.sbatch` | `--partition`, `--qos`; `--constraint` in `qsp_dist.sbatch`; `--nodelist` in `qsp_seq.sbatch` |
| `experiments/distributed/submit_scaling.sh` | `ACCOUNT` and `QOS` (also as environment variables) |

The submission scripts assume 32 cores per node. Then create and check the environment, one job after the other:

```bash
sbatch slurm/make_env.sbatch      # conda environment "qsp_srbb", mpi4py compiled against the cluster MPI
sbatch slurm/check_env.sbatch     # after the first job: MPI on two nodes and test suite
```

`make_env.sbatch` deletes and recreates an existing environment with the same name; use another one with
`export ENV_NAME=<name>` before every submission. The last line of the `check_env.o<jobid>` log must be
`Environment qsp_srbb OK`.

## Reproducing the experiments

Every experiment uses 50 epochs (except where a strategy or early stopping changes them), 1000 training states, batch
size 64, learning rate 0.01 and the fidelity loss. *Moduli* experiments prepare random real positive states
(`configs/state_config_<N>.py`), *moduli + phases* experiments random complex states (`configs/state_config_c_<N>.py`).

The scripts submit one job array per configuration, one array task per repetition. To try a script with a few jobs,
restrict it with the environment variables listed in its header, for example `QUBITS=2 REPS=1`.

### 1. Sequential training and optimization strategies

6 cores and 64 GB per run, time limit 3 days.

| experiment | command | runs per *N* | reference results |
|---|---|---|---|
| moduli | `bash experiments/sequential/submit.sh` | 20 | `results/sequential/moduli/` |
| moduli + phases | `PHASE=1 bash experiments/sequential/submit.sh` | 30 | `results/sequential/phase/` |
| `cosine`, `curriculum`, `restart` | `STRATEGY=<name> PHASE=1 bash experiments/sequential/submit.sh` | 30 | `results/strategies/<name>/` |
| `plateau`, `gd_switch` | `QUBITS="6 7 8" STRATEGY=<name> PHASE=1 bash experiments/sequential/submit.sh` | 30 | `results/strategies/<name>/` |

The default is *N* = 2, ..., 8. The results are in the SLURM logs `seq_<strategy>[_phase]_<N>.o<jobid>`, written in this
folder. The sequential version does not fix the random seed: every run draws a new target state, so compare medians over
the repetitions and not single runs.

### 2. Distributed training

5 repetitions per configuration, exclusive AMD EPYC 7282 nodes with 32 cores. The sets are:

| set | kernel | phases | options |
|---|---|---|---|
| `A`, `Af` | `reference`: original simulation, one sample at a time | no, yes | |
| `A2`, `A2f` | `vectorized`: same loss, simulated on the whole batch | no, yes | |
| `B`, `Bf` | `vectorized` | no, yes | `--keep_best True`, with `--patience 0` and `--patience 5` |

**32 cores.** The larger problems need more memory and time than the default (32 GB, 4 h):

```bash
# original kernel
for SET in A Af; do
    bash experiments/distributed/submit_campaign.sh $SET                                        # N = 2..8
    QUBITS=9 MEM=64G LIMIT=12:00:00 bash experiments/distributed/submit_campaign.sh $SET
    RANKS=32 MEM=96G LIMIT=1-12:00:00 bash experiments/distributed/submit_scaling.sh $SET 10    # up to 28 h
done

# vectorized kernel, without and with --keep_best
for SET in A2 A2f B Bf; do
    QUBITS="2 3 4 5 6 7 8 9 10" bash experiments/distributed/submit_campaign.sh $SET
    QUBITS=11 MEM=64G bash experiments/distributed/submit_campaign.sh $SET
    QUBITS=12 MEM=128000M LIMIT=12:00:00 bash experiments/distributed/submit_campaign.sh $SET   # up to 3 h
done
```

**1 core**, baseline of the speedups, *N* = 2, ..., 8 (up to 15 h):

```bash
SEQ=1 PAR=0 bash experiments/distributed/submit_campaign.sh Af
```

**64, 96 and 192 cores** (2, 3 and 6 nodes):

```bash
bash experiments/distributed/submit_scaling.sh Af 8
bash experiments/distributed/submit_scaling.sh Af 10                                  # up to 23.5 h, limit 24 h
RANKS=64 MEM=120G bash experiments/distributed/submit_scaling.sh A2f 12
RANKS="96 192" bash experiments/distributed/submit_scaling.sh A2f 12
```

The results are in `results_hpc/<run_name>/`, one JSON per run, with the same folder names as in `results/distributed/`
(`campA_N8`, `keepbestf_N12_p5`, ...). The target state depends only on `--seed` and `--rep_index`, and the training data
and initial parameters of a level only on its seed. Therefore repetition *r* is the same problem for every kernel, option
and number of cores, and a run gives the published numbers up to floating-point summation order.

Two more scripts cover cases without reference results here: `submit_strong_scaling.sh` (fixed problem on 1 to 128
cores, with and without level parallelism) and `submit_multijob.sh` (levels split over several jobs, for sites that
limit the cores of a job). Their usage is in the header of each script.

### 3. Joint experiments

Vectorized kernel on 32 cores, moduli + phases, 5 repetitions. *N* = 2..10: all the strategies with and without
`--keep_best` (60 jobs per *N*); *N* = 11, 12: `plateau` and `cosine` only (20 jobs per *N*):

```bash
QUBITS=4 REPS=1 LIMIT=00:20:00 bash experiments/joint/submit_joint.sh     # check, 12 short jobs (then remove them)
QUBITS="2 3 4 5 6 7 8" bash experiments/joint/submit_joint.sh
QUBITS=9 MEM=64G bash experiments/joint/submit_joint.sh
ACCOUNT=g_qslab QOS=cpu_g QUBITS=10 bash experiments/joint/submit_joint.sh
QUBITS=11 STRATEGIES="plateau cosine" MEM=64G bash experiments/joint/submit_joint.sh
QUBITS=12 STRATEGIES="plateau cosine" MEM=128000M LIMIT=12:00:00 bash experiments/joint/submit_joint.sh
python -m qsp_hpc.collect results_hpc/jointf_N8                           # summary of one N
```

Run each line once: a second submission adds a second copy of every repetition to the same folder. `gd_switch` ends with
full-batch steps: at 10 qubits a job used 102 GB, so the script requests 200 GB for `gd_switch` with *N* ≥ 10, and
`ACCOUNT` and `QOS` select an account that allows it, if the default one does not. At 11 and 12 qubits `gd_switch` would
need about 0.4 and 1.6 TB (estimate), and it was not run; neither were `none` (identical to `campA2f` and `keepbestf`,
see below), `restart` and `curriculum`. With the limits above, the whole set takes about 150 node-hours.

The runs with `--strategy none` have the same target states as `campA2f` (`--keep_best False`) and `keepbestf_N<N>_p0`
(`--keep_best True`) and give the same results, up to 5e-16 in the trace distance.

## Reading the results

**Distributed and joint runs.** Each JSON holds the arguments, target state, execution plan, trained parameters, loss
history, timings of each level, final metrics and the hardware and software of the run. To summarize a folder:

```bash
python -m qsp_hpc.collect results_hpc/campA2f_N8              # or results/distributed/campA2f_N8
```

prints one line per configuration and writes `runs.csv` (one row per run) and `summary.csv` (medians) in that folder.
`makespan` is the training time in seconds. `speedup` refers to the 1-core runs in the same folder and is `nan` when
there are none.

**Sequential runs.** The last lines of each log contain the trace distance and the run time:

```bash
grep -h "Trace Distance Error (PennyLane)" results/sequential/phase/eqsp_srbb_phase_6.o* | awk '{print $NF}' | sort -g
grep -h "Elapsed" results/sequential/phase/eqsp_srbb_phase_6.o*
```

## Reference results

`results/` contains the outputs of the experiments above. User names and home paths were replaced by `<user>` and conda
environment names by `<env>`; nothing else was changed. Some messages in the SLURM logs are in Italian: the code
printed them in that language when the runs were made.

| folder | content |
|---|---|
| `results/sequential/moduli/` | *N* = 2..8, 20 logs per *N* |
| `results/sequential/phase/` | *N* = 2..7, 30 logs per *N*; *N* = 8, 19 logs, one without final result |
| `results/strategies/{cosine,curriculum,restart}/` | *N* = 2..8, 30 logs per *N* |
| `results/strategies/{plateau,gd_switch}/` | *N* = 6..8, 30 logs per *N* |
| `results/distributed/camp{A,Af}_N<N>/` | *N* = 2..10, 32 cores; `campAf` also 1 core (*N* = 2..8) and 64, 96, 192 cores (*N* = 8, 10) |
| `results/distributed/camp{A2,A2f}_N<N>/` | *N* = 2..12, 32 cores; `campA2f_N12` also 64, 96, 192 cores |
| `results/distributed/keepbest{,f}_N<N>_p{0,5}/` | sets `B` and `Bf`, *N* = 2..12, 32 cores |
| `results/joint/jointf_N<N>/` | joint experiments, 60 runs per *N* = 2..10, 20 per *N* = 11, 12 |

Some runs of the strategies have no final result or no run time: see [Known issues](#known-issues). The original kernel
did not finish within 48 h with 11 qubits and needs more than 500 GB with 12, so `campA` and `campAf` stop at *N* = 10.

The following medians can be used to check a reproduction.

**Moduli + phases, median training time** (sequential: whole run, 6 cores):

| *N* | sequential | `Af`, 1 core | `Af`, 32 cores | `A2f`, 32 cores |
|---|---|---|---|---|
| 2 | 460 s | 445 s | 17 s | 3 s |
| 4 | 2353 s | 2274 s | 93 s | 12 s |
| 6 | 3.0 h | 2.8 h | 365 s | 54 s |
| 8 | 13.5 h | 14.3 h | 2031 s | 256 s |
| 10 | | | 28.0 h | 1547 s |
| 12 | | | | 2.8 h |

**Moduli + phases, median trace distance** from the target state:

| *N* | sequential | `cosine` | `plateau` | `gd_switch` | `curriculum` | `restart` | `A2f` | `Bf`, patience 0 |
|---|---|---|---|---|---|---|---|---|
| 6 | 1.3e-4 | 1.8e-11 | 3.4e-8 | 8.8e-14 | 1.5e-3 | 2.8e-4 | 5.3e-4 | 1.7e-9 |
| 7 | 1.3e-3 | 4.7e-12 | 4.4e-8 | 1.3e-13 | 2.8e-3 | 1.3e-3 | 1.2e-3 | 4.9e-10 |
| 8 | 3.1e-3 | 3.9e-11 | 6.7e-8 | 1.4e-3 | 4.5e-3 | 3.0e-3 | 3.1e-3 | 2.2e-9 |

The columns from sequential to `restart` are medians over the logs with a final result (at most 30 random states), the
last two over 5 states. The `cosine` logs were produced by an earlier version of `strategies/cosine.py`, which is not in
this repository: the current script, which creates a new Adam optimizer at every epoch, gives about 1e-5 (see the joint
results below, which use the same schedule).

**Joint experiments, median trace distance** over 5 states (32 cores; kb: `--keep_best True`):

| *N* | `none` | `plateau` | `gd_switch` | `curriculum` | `restart` | `cosine` | `none` + kb | `plateau` + kb | time, `none` |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1.2e-14 | 5.8e-10 | 1.2e-14 | 8.0e-16 | 6.4e-15 | 1.7e-6 | 3.8e-10 | 8.1e-10 | 3 s |
| 3 | 9.1e-15 | 2.1e-9 | 9.1e-15 | 9.5e-16 | 2.1e-15 | 2.8e-6 | 3.9e-12 | 6.0e-9 | 6 s |
| 4 | 1.7e-15 | 3.8e-9 | 1.7e-15 | 3.0e-4 | 1.7e-15 | 5.2e-6 | 4.9e-10 | 8.6e-9 | 12 s |
| 5 | 2.6e-15 | 1.2e-8 | 2.6e-15 | 6.0e-4 | 2.6e-15 | 9.4e-6 | 1.2e-9 | 1.4e-8 | 26 s |
| 6 | 5.3e-4 | 2.7e-8 | 7.6e-14 | 1.8e-3 | 5.3e-4 | 1.1e-5 | 1.7e-9 | 2.2e-8 | 56 s |
| 7 | 1.2e-3 | 4.0e-8 | 1.7e-13 | 2.5e-3 | 1.2e-3 | 2.4e-5 | 4.9e-10 | 3.3e-8 | 120 s |
| 8 | 3.1e-3 | 6.6e-8 | 1.1e-3 | 4.2e-3 | 3.1e-3 | 2.9e-5 | 2.2e-9 | 5.2e-8 | 263 s |
| 9 | 5.3e-3 | 1.0e-7 | 2.9e-3 | 6.7e-3 | 5.3e-3 | 3.6e-5 | 5.6e-9 | 7.2e-8 | 622 s |
| 10 | 9.1e-3 | 1.2e-7 | 6.0e-3 | 1.1e-2 | 9.1e-3 | 6.9e-5 | 2.6e-8 | 1.1e-7 | 1577 s |
| 11 | 1.4e-2\* | 1.6e-7 | | | | 1.1e-4 | 1.8e-7\* | 1.6e-7 | 1.2 h |
| 12 | 2.0e-2\* | 2.2e-7 | | | | 1.2e-4 | 2.3e-6\* | 2.1e-7 | 2.8 h |

\* from `campA2f` and `keepbestf_N<N>_p0`, the same problems as the joint runs. The training time is about the same for
all the strategies except `gd_switch` (11-18% shorter from 6 qubits) and `curriculum` (up to 3.7 times longer at 10 qubits).

## Options

Optimization strategies (`--strategy`), with the same constants in the sequential and distributed versions:

| name | training of a level |
|---|---|
| `none` | Adam, constant learning rate |
| `cosine` | cosine annealing of the learning rate from `lr` to 1e-6, new Adam optimizer every epoch |
| `plateau` | learning rate / 10 (min 1e-6) after 5 epochs without a decrease > 1e-7 of the mean epoch loss |
| `gd_switch` | on levels with ≥ 6 qubits, full-batch gradient descent with `lr / 10` from 80% of the epochs |
| `curriculum` | targets with the first 2, 4, ..., 2^k phases (others set to 0), 15 epochs each, warm start, then the full target |
| `restart` | at epoch 15, if the gate fidelity is < 0.9999, new training set and initial parameters (≤ 5 restarts per level, ≤ 3 for the phases) |

Main options of `python -m qsp_hpc.run` (the full list is in `--help`):

| option | default | meaning |
|---|---|---|
| `--state_config` | required | number of qubits and type of target state, see `configs/` |
| `--state` | `False` | `True`: train the phases too |
| `--backend` | `reference` | simulation kernel, `reference` or `vectorized` |
| `--groups` | 0 | groups of ranks training different levels; 0: chosen automatically, 1: one level at a time |
| `--strategy` | `none` | optimization strategy |
| `--keep_best` | `False` | return the parameters with the lowest mini-batch loss instead of the last ones |
| `--patience` | 0 | stop a level after this many epochs without a new best loss; 0: never |
| `--rep_index`, `--seed` | 0, 1234 | select the target state, the data and the initial parameters |
| `--run_name` | from the config | folder of the results in `results_hpc/` |

In `main.py` the values in the state config (`n_qubits`, `epochs`, `run_name`) take precedence over the command line, and
`--state` must be omitted for moduli only: any value, also `False`, is read as true.

With one rank, the distributed `cosine`, `plateau` and `gd_switch` reproduce the sequential training bitwise (`tests/`).
With several ranks, every rank sees the same loss, so the schedules stay synchronized; the restart decision is taken on
rank 0 and broadcast.

## Code layout

```
main.py, eval.py             sequential pipeline: command line, training and evaluation
qsp_srbb_circuit.py          SRBB circuits
utils.py, losses.py          classical precomputation, data sets, loss functions
config.py, debug_config.py   simulator device, debug output
circuits/, configs/          ideal circuits; state configs (state_config_<N>: real, state_config_c_<N>: complex)
strategies/                  sequential pipeline with a modified training, one file per strategy
qsp_hpc/                     distributed training: run, training, tasks, schedule, plan, assemble, collect
slurm/                       environment and job scripts
experiments/                 submission scripts: sequential/, distributed/, joint/
results/                     reference results
tests/                       test suite
```

## Known issues

- `strategies/restart.py`: when the last attempt also falls below the fidelity threshold, the run stops with a
  `TypeError` (3 of the runs in `results/strategies/restart/`). The distributed `restart` always completes the last
  attempt and does not have this problem.
- `strategies/{cosine,plateau,gd_switch,restart}.py`: from 6 qubits, the drawing of the final circuit can exceed the
  matplotlib size limit. The run then stops with a `ValueError` after printing the metrics and before the `Elapsed`
  line, so 240 of the logs have no run time.
- 17 logs of `gd_switch` with 6 qubits stop before printing any result.
