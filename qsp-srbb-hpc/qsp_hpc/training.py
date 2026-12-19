"""Data-parallel training of one LevelTask, optionally with the optimization strategies of strategies/."""
import math

import numpy as np
import pennylane as qml
from pennylane import numpy as pnp

import config
import eval as legacy_eval
import qsp_srbb_circuit as USC
from qsp_hpc.mpi_utils import allreduce_sum, allreduce_max, wtime

STRATEGIES = ("none", "cosine", "plateau", "gd_switch", "curriculum", "restart")
# same constants as the sequential implementations in strategies/
LR_MIN = 1e-6
PLATEAU_PATIENCE, PLATEAU_DELTA = 5, 1e-7
GD_SWITCH_MIN_QUBITS, GD_SWITCH_AT = 6, 0.8
CURRICULUM_EPOCHS = 15
RESTART_EPOCH, RESTART_FIDELITY = 15, 0.9999
MAX_RESTARTS = {"mod": 5, "phase": 3}


def make_dataset(rng, n_qubits, num_samples):
	dim = 2**n_qubits
	X = rng.normal(size=(num_samples, dim)) + 1j * rng.normal(size=(num_samples, dim))
	return X / np.linalg.norm(X, axis=1, keepdims=True)


def init_task(task, num_samples, attempt=0):
	"""Training set and initial parameters, determined only by (task.seed, attempt)."""
	seed = task.seed if attempt == 0 else [task.seed, attempt]
	rng_data, rng_init = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
	X = make_dataset(rng_data, task.n_qubits, num_samples)
	params = pnp.array(rng_init.standard_normal(task.n_params), requires_grad=True)
	return X, params


def batch_bounds(num_samples, batch_size):
	return [(b, min(b + batch_size, num_samples)) for b in range(0, num_samples, batch_size)]


def shard(start, stop, rank, size):
	return np.arange(start + rank, stop, size)


class ReferenceKernel:
	"""Unmodified per-sample kernel of eval.cost (density matrices)."""

	def __init__(self, task, loss):
		self.task = task
		self.loss = loss
		self.device = config.set_device(task.n_qubits, "sim")

	def labels(self, psi_ideal):
		return [np.outer(p, np.conj(p)) for p in psi_ideal]

	def __call__(self, params, X, Y):
		return legacy_eval.cost(params, list(X), Y, self.task.n_qubits, self.loss, 0, self.task.n_params,
								"Adam", self.task.is_phase, self.device, False)


class VectorizedKernel:
	"""Same loss, broadcast over the batch, pure-state formulas F = |<psi_ideal|psi>|^2, D = sqrt(1 - F)."""

	def __init__(self, task, loss):
		k = task.n_qubits
		simpli_Gray_collection = USC.Simplification_Gray_matrix(USC.Gray_matrix(k - 1, False), k)

		@qml.qnode(config.set_device(k, "sim"), diff_method="backprop")
		def circuit(params, X):
			qml.AmplitudeEmbedding(X, wires=range(k), normalize=True)
			USC.SU_approx_circuit(params, simpli_Gray_collection, task.is_phase, k, pure_diagonal=not task.is_phase)
			return qml.state()

		self.circuit = circuit
		self.loss = loss

	def labels(self, psi_ideal):
		return np.asarray(psi_ideal)

	def __call__(self, params, X, Y):
		out = self.circuit(params, np.asarray(X))
		overlap = qml.math.sum(qml.math.conj(Y) * out, axis=1)
		fid = qml.math.real(overlap * qml.math.conj(overlap))
		if self.loss == "fidelity":
			return qml.math.mean(1 - fid)
		# floor: sqrt has an infinite derivative at F = 1
		return qml.math.mean(qml.math.sqrt(qml.math.maximum(1 - fid, 1e-30)))


KERNELS = {"reference": ReferenceKernel, "vectorized": VectorizedKernel}


def level_diagonal(params, task):
	"""Diagonal of the (diagonal) level circuit from one simulation of U|+...+>."""
	k = task.n_qubits
	simpli_Gray_collection = USC.Simplification_Gray_matrix(USC.Gray_matrix(k - 1, False), k)

	@qml.qnode(config.set_device(k, "sim"))
	def circuit(p):
		for wire in range(k):
			qml.Hadamard(wires=wire)
		USC.SU_approx_circuit(p, simpli_Gray_collection, task.is_phase, k, pure_diagonal=not task.is_phase)
		return qml.state()

	return np.asarray(circuit(np.asarray(params))) * np.sqrt(2**k)


def level_matrix(params, task):
	device = config.set_device(task.n_qubits, "sim")
	qnode = USC.make_circuit_qnode(device, task.n_qubits)
	return qml.matrix(qnode, wire_order=range(task.n_qubits))(
		params, 0, task.n_params, [], [], False, task.is_phase,
		target_level=task.n_qubits, pure_diagonal=not task.is_phase)


def gate_fidelity(params, task, phases):
	return float(np.abs(np.vdot(np.exp(1j * phases), level_diagonal(params, task))) / 2**task.n_qubits)


def _shards(kernel, X, phases, batch_size, rank, size):
	bounds = batch_bounds(len(X), batch_size)
	shards = [shard(a, b, rank, size) for a, b in bounds]
	diag = np.exp(1j * phases)
	return bounds, [X[idx] for idx in shards], [kernel.labels(X[idx] * diag) for idx in shards]


def _fit(task, cfg, comm, kernel, X, params, phases, epochs, strategy, check_epoch, log):
	rank, size = comm.Get_rank(), comm.Get_size()
	patience = getattr(cfg, "patience", 0)
	bounds, X_local, Y_local = _shards(kernel, X, phases, cfg.batch_size, rank, size)
	lr = cfg.lr
	opt = qml.AdamOptimizer(stepsize=lr)
	best_cost, best_params, best_epoch = np.inf, params, -1
	plateau_best, plateau_count = np.inf, 0
	buf = np.zeros(task.n_params + 1)
	history, n_steps, t_comm, aborted = [], 0, 0.0, False

	for epoch in range(epochs):
		if strategy == "cosine":
			# a new optimizer every epoch, as in strategies/cosine.py
			opt = qml.AdamOptimizer(stepsize=LR_MIN + 0.5 * (cfg.lr - LR_MIN) * (1 + math.cos(epoch / epochs * math.pi)))
		elif strategy == "gd_switch" and task.n_qubits >= GD_SWITCH_MIN_QUBITS and epoch == int(epochs * GD_SWITCH_AT):
			opt = qml.GradientDescentOptimizer(stepsize=cfg.lr / 10.0)
			bounds, X_local, Y_local = _shards(kernel, X, phases, len(X), rank, size)
			if rank == 0:
				log(f"[{task.label}] epoch {epoch}: switch to full-batch gradient descent, lr {cfg.lr / 10.0:.1e}")

		batch_costs = []
		for (a, b), Xs, Ys in zip(bounds, X_local, Y_local):
			buf[:] = 0.0
			if len(Xs) > 0:
				weight = len(Xs) / (b - a)
				grad_fn = qml.grad(lambda p: weight * kernel(p, Xs, Ys))
				buf[:-1] = grad_fn(params)
				buf[-1] = np.real(grad_fn.forward)
			t0 = wtime()
			total = allreduce_sum(comm, buf)
			t_comm += wtime() - t0
			if total[-1] < best_cost:
				best_cost, best_params, best_epoch = float(total[-1]), params, epoch
			params = opt.apply_grad((total[:-1],), (params,))[0]
			batch_costs.append(float(total[-1]))
		n_steps += len(bounds)

		mean_cost = float(np.mean(batch_costs))
		history.append({"epoch": epoch, "last_batch_cost": batch_costs[-1], "mean_cost": mean_cost})
		if rank == 0:
			log(f"[{task.label}] epoch {epoch:3d}  cost(last batch) {batch_costs[-1]:+.6e}  mean {mean_cost:+.6e}")

		if strategy == "plateau":
			if mean_cost < plateau_best - PLATEAU_DELTA:
				plateau_best, plateau_count = mean_cost, 0
			else:
				plateau_count += 1
			if plateau_count >= PLATEAU_PATIENCE:
				lr = max(lr / 10.0, LR_MIN)
				opt = qml.AdamOptimizer(stepsize=lr)
				plateau_count = 0
				if rank == 0:
					log(f"[{task.label}] plateau: lr -> {lr:.1e}")
		if epoch == check_epoch:
			fid = comm.bcast(gate_fidelity(params, task, phases) if rank == 0 else None, root=0)
			if fid < RESTART_FIDELITY:
				if rank == 0:
					log(f"[{task.label}] gate fidelity {fid:.6f} at epoch {epoch}: restart")
				aborted = True
				break
		if patience and epoch - best_epoch >= patience:
			if rank == 0:
				log(f"[{task.label}] early stop: no new best for {patience} epochs (best {best_cost:+.3e} at epoch {best_epoch})")
			break

	return {"params": params, "best_cost": best_cost, "best_params": best_params, "best_epoch": best_epoch,
			"history": history, "n_steps": n_steps, "t_comm": t_comm, "aborted": aborted}


def train_task(task, cfg, comm, X=None, params=None, log=print):
	"""
	Train one task data-parallel over `comm`: the mini-batch is sharded over the ranks and the weighted shard
	gradients are summed with Allreduce, so every update equals the sequential one (bitwise with one rank).
	cfg: epochs, batch_size, lr, loss, num_samples, backend; optional keep_best, patience, strategy.
	"""
	rank, size = comm.Get_rank(), comm.Get_size()
	t_start = wtime()
	strategy = getattr(cfg, "strategy", "none")
	keep_best = getattr(cfg, "keep_best", False)
	if X is None or params is None:
		X, params = init_task(task, cfg.num_samples)
	kernel = KERNELS[cfg.backend](task, cfg.loss)
	t_setup = wtime() - t_start

	stages = [(task.target_phases, cfg.epochs)]
	if strategy == "curriculum":
		dim = 2**task.n_qubits
		stages = [(np.where(np.arange(dim) < s, task.target_phases, 0.0), CURRICULUM_EPOCHS if s < dim else cfg.epochs)
				  for s in (2**i for i in range(1, task.n_qubits + 1))]
	max_restarts = MAX_RESTARTS[task.kind] if strategy == "restart" else 0

	history, n_steps, t_comm = [], 0, 0.0
	t_train_start = wtime()
	for attempt in range(max_restarts + 1):
		if attempt:
			X, params = init_task(task, cfg.num_samples, attempt)
		# the last attempt always runs to the end
		check_epoch = RESTART_EPOCH if attempt < max_restarts else None
		for stage, (phases, epochs) in enumerate(stages):
			fit = _fit(task, cfg, comm, kernel, X, params, phases, epochs, strategy, check_epoch, log)
			params = fit["params"]
			history += [dict(h, attempt=attempt, stage=stage) for h in fit["history"]]
			n_steps += fit["n_steps"]
			t_comm += fit["t_comm"]
		if not fit["aborted"]:
			break
	t_train = wtime() - t_train_start

	last_params = np.asarray(params)
	if keep_best:
		params = fit["best_params"]
	params = np.asarray(params)
	params_root = comm.bcast(params if rank == 0 else None, root=0)
	divergence = allreduce_max(comm, float(np.max(np.abs(params - params_root))))

	result = {
		"task_id": task.task_id, "kind": task.kind, "n_qubits": task.n_qubits, "seed": task.seed,
		"n_ranks": size, "strategy": strategy, "attempts": attempt + 1, "n_steps": n_steps, "epochs_run": len(history),
		"history": history, "final_cost": history[-1]["last_batch_cost"] if history else None,
		"best_cost": fit["best_cost"], "best_epoch": fit["best_epoch"], "keep_best": keep_best,
		"params": params_root, "param_divergence_across_ranks": divergence,
		"time_setup": t_setup, "time_train": t_train, "time_allreduce": t_comm,
	}
	if rank == 0:
		t0 = wtime()
		result["gate_fidelity"] = gate_fidelity(params_root, task, task.target_phases)
		if keep_best:
			result["gate_fidelity_last"] = gate_fidelity(last_params, task, task.target_phases)
			result["params_last"] = last_params
		result["time_eval"] = wtime() - t0
	result["time_total"] = wtime() - t_start
	return result
