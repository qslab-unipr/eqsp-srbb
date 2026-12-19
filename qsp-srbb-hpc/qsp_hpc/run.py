"""
Distributed training of the SRBB-based QSP algorithm.

	mpirun -np P python -m qsp_hpc.run --state_config configs/state_config_8.py [options]

Without mpi4py (or with P = 1) the same code runs serially.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

import numpy as np
import pennylane as qml

import config
import eval as legacy_eval
import qsp_srbb_circuit as USC
from qsp_hpc.hardware import node_specs, slurm_nodes
from qsp_hpc.mpi_utils import get_world, wtime, mpi_library_version
from qsp_hpc.schedule import plan_groups, task_cost
from qsp_hpc.tasks import build_tasks
from qsp_hpc.training import STRATEGIES, train_task, level_diagonal


def str2bool(value):
	if isinstance(value, bool):
		return value
	if value.lower() in ("true", "1", "yes"):
		return True
	if value.lower() in ("false", "0", "no"):
		return False
	raise argparse.ArgumentTypeError(f"expected True/False, got {value!r}")


def get_args(argv=None):
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('--state_config', type=str, required=True, help='state config (file path or dotted module)')
	parser.add_argument('--n_qubits', type=int, default=None)
	parser.add_argument('--epochs', type=int, default=None, help='default: state config, else 50')
	parser.add_argument('--run_name', type=str, default=None)
	parser.add_argument('--batch_size', type=int, default=64)
	parser.add_argument('--lr', type=float, default=0.01)
	parser.add_argument('--loss', type=str, default='fidelity', choices=['fidelity', 'trace_distance'])
	parser.add_argument('--num_samples', type=int, default=1000)
	parser.add_argument('--state', type=str2bool, default=False, help='True: also train the phase block')
	parser.add_argument('--backend', type=str, default='reference', choices=['reference', 'vectorized'])
	parser.add_argument('--groups', type=int, default=0, help='0 = auto, 1 = pure data parallel')
	parser.add_argument('--cost_base', type=float, default=2.0)
	parser.add_argument('--serial_fraction', type=float, default=0.01)
	parser.add_argument('--seed', type=int, default=1234)
	parser.add_argument('--rep_index', type=int, default=0)
	parser.add_argument('--keep_best', type=str2bool, default=False)
	parser.add_argument('--patience', type=int, default=0, help='early stop after this many epochs without a new best (0 = off)')
	parser.add_argument('--strategy', type=str, default='none', choices=STRATEGIES, help='optimization strategy (strategies/)')
	parser.add_argument('--only_tasks', type=str, default=None, help='e.g. mod8 or mod2,mod3,phase8 (multi-job runs)')
	parser.add_argument('--out', type=str, default=os.path.join(os.getcwd(), 'results_hpc'))
	args = parser.parse_args(argv)

	cfg = legacy_eval._load_state_config(args.state_config)
	if args.n_qubits is None:
		args.n_qubits = int(getattr(cfg, 'n_qubits'))
	if args.epochs is None:
		args.epochs = int(getattr(cfg, 'epochs', 50))
	if args.run_name is None:
		args.run_name = str(getattr(cfg, 'run_name', 'qsp_hpc'))
	return args


def assemble_and_evaluate(state, n_qubits, theta_vector, tasks, results, alpha_total):
	by_id = {r["task_id"]: r for r in results}
	mod_tasks = sorted((t for t in tasks if t.kind == "mod"), key=lambda t: t.n_qubits)
	total_params = np.concatenate([[2 * theta_vector[0]]] + [by_id[t.task_id]["params"] for t in mod_tasks])

	simpli_Gray_collection = USC.Simplification_Gray_matrix(USC.Gray_matrix(n_qubits - 1, False), n_qubits)

	@qml.qnode(config.set_device(n_qubits, "sim"))
	def total_circuit(params):
		USC.SU_approx_total_circuit(params, simpli_Gray_collection, False, n_qubits)
		return qml.state()

	generated = np.asarray(total_circuit(total_params))

	target_moduli = np.abs(state)
	generated_moduli = np.abs(generated) / np.linalg.norm(np.abs(generated))
	metrics = {"infidelity_moduli": float(1 - np.abs(np.vdot(target_moduli, generated_moduli))**2)}

	phase_tasks = [t for t in tasks if t.kind == "phase"]
	if phase_tasks:
		phase_diag = level_diagonal(by_id[phase_tasks[0].task_id]["params"], phase_tasks[0])
		generated = phase_diag * np.exp(1j * alpha_total) * generated
		metrics["infidelity_state"] = float(1 - np.abs(np.vdot(state, generated))**2)

	rho = np.outer(state, np.conj(state))
	sigma = np.outer(generated, np.conj(generated))
	metrics["trace_distance"] = float(qml.math.trace_distance(sigma, rho))
	return metrics, generated


def environment_info(specs):
	try:
		repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
		commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=repo, timeout=10).stdout.strip()
		dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, cwd=repo, timeout=10).stdout.strip())
	except Exception:
		commit, dirty = None, None
	try:
		import mpi4py
		mpi4py_version = mpi4py.__version__
	except ImportError:
		mpi4py_version = None
	slurm = {key: value for key, value in os.environ.items() if key.startswith("SLURM_")}
	return {
		"date": datetime.now().isoformat(timespec="seconds"),
		"git_commit": commit, "git_dirty": dirty,
		"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
		"numpy": np.__version__, "pennylane": qml.__version__, "mpi4py": mpi4py_version,
		"mpi_library": mpi_library_version(),
		"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
		"hostnames": [spec["hostname"] for spec in specs], "n_nodes": len({spec["hostname"] for spec in specs}),
		"nodes": {spec["hostname"]: {k: v for k, v in spec.items() if k != "affinity"} for spec in specs},
		"rank_affinity": [spec["affinity"] for spec in specs],
		"slurm_nodes": slurm_nodes({spec["hostname"] for spec in specs}),
		"slurm": slurm,
	}


def to_json(obj):
	if isinstance(obj, dict):
		return {str(k): to_json(v) for k, v in obj.items()}
	if isinstance(obj, (list, tuple)):
		return [to_json(v) for v in obj]
	if isinstance(obj, np.ndarray):
		return to_json(obj.tolist())
	if isinstance(obj, (complex, np.complexfloating)):
		return [float(obj.real), float(obj.imag)]
	if isinstance(obj, np.generic):
		return obj.item()
	return obj


def log(message):
	print(message, flush=True)


def main(argv=None):
	world = get_world()
	rank, n_ranks = world.Get_rank(), world.Get_size()
	args = get_args(argv)
	t_main = wtime()

	if rank == 0:
		log(f"Start: {datetime.now():%Y-%m-%d %H:%M:%S}  ranks={n_ranks}")
		log(str(vars(args)))
		state_seq, tasks_seq = np.random.SeedSequence([args.seed, args.rep_index]).spawn(2)
		np.random.seed(int(state_seq.generate_state(1)[0]))  # build_state_from_config uses the global RNG
		N, coefficients = legacy_eval.build_state_from_config(args.state_config, args.n_qubits)
		state = np.array(coefficients, dtype=complex)
		assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-12), "State not normalized"
		t0 = wtime()
		tasks, theta_vector, alpha_total = build_tasks(state, N, args.state, tasks_seq)
		time_precompute = wtime() - t0
		payload = (N, state, tasks, theta_vector, alpha_total)
	else:
		payload = None
	N, state, tasks, theta_vector, alpha_total = world.bcast(payload, root=0)

	selected = tasks
	if args.only_tasks:
		wanted = [label.strip() for label in args.only_tasks.split(",") if label.strip()]
		unknown = sorted(set(wanted) - {t.label for t in tasks})
		if unknown:
			raise SystemExit(f"--only_tasks: unknown tasks {unknown}, available {[t.label for t in tasks]}")
		selected = [t for t in tasks if t.label in wanted]
	partial = len(selected) < len(tasks)

	groups, idle_ranks = plan_groups(selected, n_ranks, args.groups, args.cost_base, batch_size=args.batch_size,
									 serial_fraction=args.serial_fraction)
	my_group = next((g for g in groups if rank in g.ranks), None)
	group_comm = world.Split(color=my_group.group_id if my_group else len(groups), key=rank)
	tasks_by_id = {t.task_id: t for t in tasks}

	if rank == 0:
		log("\n=== EXECUTION PLAN ===")
		for g in groups:
			labels = ", ".join(tasks_by_id[i].label for i in g.task_ids)
			log(f"group {g.group_id}: ranks {g.ranks[0]}..{g.ranks[-1]} ({len(g.ranks)})  tasks [{labels}]  "
				f"cost {g.cost:.0f}  predicted time {g.predicted_time:.1f}")
		if idle_ranks:
			log(f"idle ranks: {idle_ranks}")

	world.Barrier()
	t_train_start = wtime()
	wall_train_start = time.time()
	my_results = []
	if my_group is not None:
		for task_id in my_group.task_ids:
			result = train_task(tasks_by_id[task_id], args, group_comm, log=log)
			result["group_id"] = my_group.group_id
			result["finished_at"] = wtime() - t_train_start
			if group_comm.Get_rank() == 0:
				log(f"[{tasks_by_id[task_id].label}] done in {result['time_total']:.2f}s on {result['n_ranks']} ranks, "
					f"gate fidelity {result['gate_fidelity']:.10f}")
				my_results.append(result)
	t_group = wtime() - t_train_start
	world.Barrier()
	makespan = wtime() - t_train_start
	wall_train_end = time.time()

	gathered = world.gather((my_results, t_group, node_specs()), root=0)
	if rank != 0:
		return None

	results = sorted((r for res, _, _ in gathered for r in res), key=lambda r: r["task_id"])
	specs = [spec for _, _, spec in gathered]
	time_per_rank = [t for _, t, _ in gathered]

	metrics, generated, time_assembly = None, None, None
	if not partial:
		t0 = wtime()
		metrics, generated = assemble_and_evaluate(state, N, theta_vector, tasks, results, alpha_total)
		time_assembly = wtime() - t0
		log("\n=== FINAL METRICS ===")
		for key, value in metrics.items():
			log(f"{key}: {value:.6e}")
	else:
		log(f"\npartial run ({', '.join(t.label for t in selected)}): assemble with python -m qsp_hpc.assemble")
	log(f"makespan (training): {makespan:.2f}s   sum of task times: {sum(r['time_total'] for r in results):.2f}s")

	plan = [{"group_id": g.group_id, "ranks": g.ranks, "task_ids": g.task_ids, "cost": g.cost,
			 "predicted_time": g.predicted_time,
			 "measured_time": max(time_per_rank[r] for r in g.ranks)} for g in groups]
	output = {
		"args": vars(args),
		"n_qubits": N, "n_ranks": n_ranks, "n_groups": len(groups), "n_jobs": 1, "idle_ranks": idle_ranks,
		"partial": partial, "selected_task_ids": [t.task_id for t in selected],
		"target_state": state, "theta_vector": theta_vector, "alpha_total": alpha_total,
		"tasks": [{"task_id": t.task_id, "kind": t.kind, "n_qubits": t.n_qubits, "seed": t.seed,
				   "cost": task_cost(t, args.cost_base), "target_phases": t.target_phases} for t in tasks],
		"plan": plan, "predicted_makespan": max(g.predicted_time for g in groups), "results": results, "metrics": metrics, "generated_state": generated,
		"timing": {"precompute": time_precompute, "training_makespan": makespan, "assembly": time_assembly,
				   "total": wtime() - t_main, "group_time_per_rank": time_per_rank,
				   "wall_clock_train_start": wall_train_start, "wall_clock_train_end": wall_train_end},
		"environment": environment_info(specs),
	}
	out_dir = os.path.join(args.out, args.run_name)
	os.makedirs(out_dir, exist_ok=True)
	tag = os.environ.get("SLURM_JOB_ID", datetime.now().strftime("%Y%m%d-%H%M%S"))
	suffix = "_part-" + "-".join(t.label for t in selected) if partial else ""
	path = os.path.join(out_dir, f"N{N}_rep{args.rep_index}_P{n_ranks}_G{len(groups)}_{args.backend}_{tag}{suffix}.json")
	with open(path, "w") as f:
		json.dump(to_json(output), f, indent=1)
	log(f"results written to {path}")
	return output


if __name__ == "__main__":
	main()
