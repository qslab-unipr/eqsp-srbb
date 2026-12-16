"""Decomposition of the training into independent per-level tasks."""
from dataclasses import dataclass

import numpy as np

from utils import generateThetaVect, b_from_theta_level, b_from_state_phases_mean


@dataclass
class LevelTask:
	"""Diagonal Z-factor on n_qubits qubits fitted to diag(exp(1j * target_phases)); kind is "mod" or "phase"."""
	task_id: int
	kind: str
	n_qubits: int
	target_phases: np.ndarray
	seed: int

	@property
	def is_phase(self):
		return self.kind == "phase"

	@property
	def n_params(self):
		return 2**self.n_qubits - 1

	@property
	def label(self):
		return f"{self.kind}{self.n_qubits}"

	def target_matrix(self):
		return np.diag(np.exp(1j * self.target_phases))


def build_tasks(state, n_qubits, include_phase, seed_seq):
	"""BST precomputation; returns the tasks (mod2..modN, then phaseN), the BST angles and the removed global phase."""
	theta_vector = generateThetaVect(state, n_qubits)
	targets = [("mod", l + 1, b_from_theta_level(theta_vector, l)) for l in range(1, n_qubits)]

	alpha_total = None
	if include_phase:
		b1, _, alpha_total = b_from_state_phases_mean(state)
		targets.append(("phase", n_qubits, b1))

	seeds = [int(child.generate_state(1)[0]) for child in seed_seq.spawn(len(targets))]
	tasks = [LevelTask(i, kind, k, np.asarray(b, dtype=float), seed)
			 for i, ((kind, k, b), seed) in enumerate(zip(targets, seeds))]
	return tasks, theta_vector, alpha_total
