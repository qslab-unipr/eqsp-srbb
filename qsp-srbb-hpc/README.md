# SRBB-based quantum state preparation: optimization strategies and distributed training

Variational quantum state preparation with the SRBB decomposition (QSP-SRBB), trained level by level. This folder
holds two lines of work built on the same sequential pipeline, their combination, and the published results:

| version | entry point | what changes |
|---|---|---|
| sequential baseline | `main.py` → `eval.py` | original per-level training (Adam) |
| optimization strategies | `main.py --strategy <name>` → `strategies/<name>.py` | training schedule of each level |
| distributed | `python -m qsp_hpc.run` | levels in parallel (MPI groups) + data parallelism inside a level |
| joint | `python -m qsp_hpc.run --strategy <name>` | distributed training with the strategies |

## Layout

```
main.py, eval.py, qsp_srbb_circuit.py, utils.py, losses.py, config.py, debug_config.py   sequential pipeline
circuits/, configs/          ideal circuits; state configs (state_config_N: real states, state_config_c_N: complex)
strategies/                  sequential pipeline with a modified training: cosine, plateau, gd_switch, curriculum, restart
qsp_hpc/                     distributed training (run, training, tasks, schedule, plan, assemble, collect)
slurm/                       environment and job scripts
experiments/                 submission scripts: sequential/, distributed/, joint/
results/                     results of the published experiments (see Results)
tests/                       python -m pytest tests -q
```

## Strategies

| name | training of a level |
|---|---|
| `none` | Adam, constant learning rate |
| `cosine` | cosine annealing of the learning rate from `lr` to 1e-6, new Adam optimizer every epoch |
| `plateau` | learning rate / 10 (min 1e-6) after 5 epochs without a decrease > 1e-7 of the mean epoch loss |
| `gd_switch` | on levels with ≥ 6 qubits, full-batch gradient descent with `lr / 10` from 80% of the epochs |
| `curriculum` | targets with the first 2, 4, ..., 2^k phases (others set to 0), 15 epochs each, warm start, then the full target |
| `restart` | at epoch 15, if the gate fidelity is < 0.9999, new training set and initial parameters (≤ 5 restarts per level, ≤ 3 for the phases) |

In the distributed version the strategies use the same constants. The loss after Allreduce is identical on every
rank, so learning-rate schedules and plateau detection agree across ranks; the restart decision is taken on rank 0
and broadcast, and the new data and parameters are drawn from `(task seed, attempt)`. With one rank, `cosine`,
`plateau` and `gd_switch` reproduce the sequential `training()` bitwise (`tests/`). Difference: in the distributed
`restart` the last attempt always runs to the end.

## Environment

Python 3.10, pinned packages in `requirements.txt`. On the cluster (from the repository root):

```bash
sbatch slurm/make_env.sbatch      # conda env "qsp_srbb", mpi4py built against gnu8/openmpi4 (slurm/env.sh)
sbatch slurm/check_env.sbatch     # MPI on 2 nodes + test suite
```

Locally: `pip install -r requirements.txt` (mpi4py needs an MPI library; without it qsp_hpc runs serially).

## Reproducing the experiments

All scripts are submitted from the repository root.

**Sequential** (20 repetitions, 30 with phases, 6 cores and 64 GB per run, `slurm/qsp_seq.sbatch`; output in the SLURM `.o` logs):

```bash
bash experiments/sequential/submit.sh                       # moduli, N = 2..8
PHASE=1 bash experiments/sequential/submit.sh               # moduli + phases
STRATEGY=cosine bash experiments/sequential/submit.sh       # any strategy, with or without PHASE=1
```

**Distributed** (5 repetitions paired by target state, exclusive AMD EPYC 7282 nodes, `slurm/qsp_dist.sbatch`;
one JSON per run in `results_hpc/<run_name>/`):

```bash
bash experiments/distributed/submit_campaign.sh A2f         # sets A, A2, B and their phase variants Af, A2f, Bf
SEQ=1 PAR=0 bash experiments/distributed/submit_campaign.sh A2   # 1-core runs of the same code
bash experiments/distributed/submit_scaling.sh A2f 12       # 64, 96, 192 cores (account g_qslab, QOS cpu_g)
bash experiments/distributed/submit_strong_scaling.sh 8 reference 50
bash experiments/distributed/submit_multijob.sh configs/state_config_8.py reference 50 64
```

Sets: `A` original per-sample kernel, `A2` vectorized kernel, `B` vectorized with `--keep_best` (parameters with
the lowest mini-batch loss) and `--patience 0/5`.

**Joint** (vectorized kernel, 32 cores, every strategy with and without `--keep_best`, moduli + phases):

```bash
bash experiments/joint/submit_joint.sh                      # N = 6, 8, 10
python -m qsp_hpc.collect results_hpc/jointf_N8             # runs.csv, summary.csv
```

## Outputs

`qsp_hpc.run` writes `results_hpc/<run_name>/N<N>_rep<r>_P<ranks>_G<groups>_<backend>_<jobid>.json` with the
arguments, target state, execution plan, trained parameters, loss history, per-task timings, final metrics
(infidelity of moduli and state, trace distance) and the hardware and software environment. The target state depends
only on `(--seed, --rep_index)`, the data and initial parameters of a level only on its seed, so a run gives the
same numbers, up to floating-point summation order, for any number of ranks and groups.

## Results

User names and home paths were replaced by `<user>`, conda environment names by `<env>`; nothing else was changed.

**`results/sequential/`**: SLURM logs of the sequential pipeline (`main.py`), one `.o` file per run, with the lines
`Trace Distance Error (PennyLane)` and `Elapsed`.

| folder | command | runs |
|---|---|---|
| `moduli/` | `bash experiments/sequential/submit.sh` | N = 2..8, 20 per N |
| `phase/` | `PHASE=1 bash experiments/sequential/submit.sh` | N = 2..7: 30 per N, N = 8: 19 |

**`results/strategies/<name>/`**: the same logs for the sequential pipeline with an optimization strategy, moduli +
phases on complex states, 30 repetitions per N: `STRATEGY=<name> PHASE=1 bash experiments/sequential/submit.sh`.

| folder | N | notes |
|---|---|---|
| `cosine/` | 2..8 | |
| `curriculum/` | 2..8 | |
| `restart/` | 2..8 | 3 runs stop with `TypeError` (see Known issues) |
| `plateau/` | 6..8 | |
| `gd_switch/` | 6..8 | 17 runs at N = 6 stopped before printing any result |

**`results/distributed/<set>_N<N>/`**: one JSON per run (see Outputs), 5 repetitions paired by target state,
exclusive AMD EPYC 7282 nodes, 50 epochs, batch 64, lr 0.01, 1000 training states.

| set | command | kernel | phases | N | ranks |
|---|---|---|---|---|---|
| `campA` | `submit_campaign.sh A` | reference | no | 2..10 | 32 |
| `campA2` | `submit_campaign.sh A2` | vectorized | no | 2..12 | 32 |
| `campAf` | `submit_campaign.sh Af` (`SEQ=1` for 1 rank), `submit_scaling.sh Af` | reference | yes | 2..10 | 1, 32, 64, 96, 192 |
| `campA2f` | `submit_campaign.sh A2f`, `submit_scaling.sh A2f` | vectorized | yes | 2..12 | 32, 64, 96, 192 |
| `keepbest` (`_p0`, `_p5`) | `submit_campaign.sh B` | vectorized + `--keep_best`, `--patience 0/5` | no | 2..12 | 32 |
| `keepbestf` (`_p0`, `_p5`) | `submit_campaign.sh Bf` | vectorized + `--keep_best`, `--patience 0/5` | yes | 2..12 | 32 |

The reference kernel at 11 qubits did not finish within 48 h and at 12 qubits exceeds the 500 GB per job, so `campA`
and `campAf` stop at N = 10. `python -m qsp_hpc.collect results/distributed/<set>_N<N>` writes the CSV summaries.

## Known issues

- `strategies/restart.py`: when the last attempt also falls below the fidelity threshold, `training()` returns
  `U_approx = None` and `eval()` fails (`TypeError`). The distributed `restart` does not have this problem.
- `strategies/{cosine,plateau,gd_switch,restart}.py`: at the end of `eval()` the circuit is drawn with
  `qml.draw_mpl`; from 6 qubits the image exceeds the matplotlib size limit and the run stops with `ValueError` after
  the metrics are printed, before the `Elapsed` line, so those logs have no run time.
