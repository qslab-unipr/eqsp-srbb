"""
Plan of a multi-job run, one line per job: "<ranks> <task labels>".

	python -m qsp_hpc.plan --state_config configs/state_config_8.py --ranks 64 --max_ranks_per_job 32
"""
import argparse
import sys

import numpy as np

import qsp_hpc  # noqa: F401
import eval as legacy_eval
from qsp_hpc.schedule import plan_groups
from qsp_hpc.tasks import LevelTask


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('--state_config', type=str, required=True)
	parser.add_argument('--n_qubits', type=int, default=None)
	parser.add_argument('--state', type=str, default='False')
	parser.add_argument('--ranks', type=int, required=True)
	parser.add_argument('--max_ranks_per_job', type=int, default=32)
	parser.add_argument('--groups', type=int, default=0)
	parser.add_argument('--batch_size', type=int, default=64)
	parser.add_argument('--cost_base', type=float, default=2.0)
	parser.add_argument('--serial_fraction', type=float, default=0.01)
	args = parser.parse_args(argv)

	n_qubits = args.n_qubits or int(legacy_eval._load_state_config(args.state_config).n_qubits)
	tasks = [LevelTask(i, "mod", k, np.zeros(2**k), 0) for i, k in enumerate(range(2, n_qubits + 1))]
	if args.state.lower() in ("true", "1", "yes"):
		tasks.append(LevelTask(len(tasks), "phase", n_qubits, np.zeros(2**n_qubits), 0))

	groups, idle = plan_groups(tasks, args.ranks, args.groups, args.cost_base, batch_size=args.batch_size,
							   serial_fraction=args.serial_fraction, max_ranks_per_group=args.max_ranks_per_job)
	labels = {t.task_id: t.label for t in tasks}
	for g in groups:
		print(len(g.ranks), ",".join(labels[i] for i in g.task_ids))
	print(f"predicted makespan {max(g.predicted_time for g in groups):.2f} (model units), "
		  f"{len(groups)} jobs, {len(idle)} unused ranks", file=sys.stderr)
	return groups


if __name__ == "__main__":
	main()
