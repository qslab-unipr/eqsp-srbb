# Exact Quantum State Preparation with the Standard Recursive Block Basis (EQSP-SRBB)

## Description
The Standard Recursive Block Basis (SRBB) has been used to implement diagonal Uniformly Controlled Gates (UCGs) within the traditional framework for Quantum State Preparation (QSP), which consists of a UCG ladder structure over the entire quantum register (*arXiv:2503.13647*). The corresponding QSP algorithm, named **QSP-SRBB**, works by means of a Quantum Neural Network (QNN) and is available on the GitHub repository *https://github.com/qslab-unipr/aquaman-sp*.

This repository documents the transition to the *exact* version of **QSP-SRBB**, thanks to the definition of the analytical parametric map that identifies the exact rotation angles for each UCG layer. This new exact QSP algorithm, based on the SRBB-decomposition and named **EQSP-SRBB**, represents a computational framework for traditional QSP without training limitations of the variational approach (local minima and barren plateaus). This work is linked to the paper submitted to RC26, awaiting review. 

## Repository contents
| path | content |
|---|---|
| `main_eqsp_srbb.py` | **EQSP-SRBB**: exact algorithm, interactive script |
| `eqsp_utils.py`, `qsp_srbb_circuit.py`, `srbb_circuit.py` | classical computation of the angles and SRBB circuits |
| `qsp-srbb-hpc/` | variational **QSP-SRBB**: optimization strategies, distributed training on HPC clusters, reference results |

## Requirements
The project has been implemented using *Python* 3.10 and *PennyLane* 0.40. The implementation also makes use of the *numpy* and *matplotlib* modules.

```bash
pip install pennylane==0.40 autoray==0.7.2 numpy matplotlib
```

*PennyLane* 0.40 does not import with the latest versions of *autoray*, hence the fixed version.

The folder `qsp-srbb-hpc/` has its own `requirements.txt`, with a different version of *PennyLane*: use a separate environment.

## Running EQSP-SRBB
```bash
python main_eqsp_srbb.py
```

The script asks for the target state: a known one (Bell, GHZ, W, Dicke), a custom one with real coefficients, or a random one, dense or sparse, with real positive, real or complex coefficients. It then computes the angles of every level, checks the linear systems, simulates the circuit and prints the fidelity and the other error metrics. For example, a GHZ state on 3 qubits and a random dense complex state on 4 qubits:

```bash
printf 's\n5\n' | python main_eqsp_srbb.py
printf 'r\n4\nd\nc\n' | python main_eqsp_srbb.py
```

In both cases the fidelity must be 1 up to rounding errors.

## Variational QSP-SRBB on HPC
The folder `qsp-srbb-hpc/` is a self-contained package for the variational **QSP-SRBB**, in which the rotation angles of each level are trained. It contains the sequential training, five optimization strategies (cosine annealing, learning-rate reduction on plateau, switch to gradient descent, curriculum, restart), the distributed MPI training and the combination of the two. Its [README](qsp-srbb-hpc/README.md) explains how to run a first example on a laptop, how to set up a SLURM cluster and how to reproduce every experiment.

## License
This project is licensed under the MIT License – see the LICENSE file for details.
