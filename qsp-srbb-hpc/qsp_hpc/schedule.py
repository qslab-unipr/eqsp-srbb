"""Mapping of tasks and MPI ranks onto groups."""
import math
from dataclasses import dataclass, field


@dataclass
class Group:
	group_id: int
	task_ids: list = field(default_factory=list)
	cost: float = 0.0
	ranks: list = field(default_factory=list)
	predicted_time: float = 0.0


def task_cost(task, cost_base):
	return float(cost_base) ** task.n_qubits


def parallel_time(cost, ranks, serial_fraction, batch_size=None):
	"""T = c * (s + (1 - s) * ceil(B / r) / B)."""
	share = math.ceil(batch_size / ranks) / batch_size if batch_size else 1.0 / ranks
	return cost * (serial_fraction + (1.0 - serial_fraction) * share)


def next_useful_ranks(ranks, batch_size=None):
	"""Smallest rank count above `ranks` that shrinks the largest shard (None if none)."""
	if not batch_size:
		return ranks + 1
	shard = math.ceil(batch_size / ranks)
	return math.ceil(batch_size / (shard - 1)) if shard > 1 else None


def _pack_tasks(tasks, n_groups, cost_base):
	groups = [Group(g) for g in range(n_groups)]
	for task in sorted(tasks, key=lambda t: (-task_cost(t, cost_base), t.task_id)):
		target = min(groups, key=lambda g: (g.cost, g.group_id))
		target.task_ids.append(task.task_id)
		target.cost += task_cost(task, cost_base)
	return groups


def _assign_ranks(groups, n_ranks, serial_fraction, batch_size, cap=None):
	counts = [1] * len(groups)
	free = n_ranks - len(groups)
	while free > 0:
		options = []
		for g, group in enumerate(groups):
			target = next_useful_ranks(counts[g], batch_size)
			if target is not None and target - counts[g] <= free and (cap is None or target <= cap):
				options.append((parallel_time(group.cost, counts[g], serial_fraction, batch_size), -g, g, target))
		if not options:
			break
		_, _, g, target = max(options)
		free -= target - counts[g]
		counts[g] = target
	return counts


def plan_groups(tasks, n_ranks, n_groups=0, cost_base=2.0, batch_size=None, serial_fraction=0.01,
				max_ranks_per_group=None):
	"""LPT packing of the tasks into groups, then ranks to the slowest group; n_groups=0 picks the best G."""
	max_groups = min(n_ranks, len(tasks))
	candidates = range(1, max_groups + 1) if n_groups <= 0 else [min(n_groups, max_groups)]

	best = None
	for G in candidates:
		groups = _pack_tasks(tasks, G, cost_base)
		counts = _assign_ranks(groups, n_ranks, serial_fraction, batch_size, max_ranks_per_group)
		makespan = max(parallel_time(g.cost, c, serial_fraction, batch_size) for g, c in zip(groups, counts))
		if best is None or makespan < best[0] * (1 - 1e-9):
			best = (makespan, groups, counts)
	_, groups, counts = best

	for group, count in zip(groups, counts):
		group.ranks = [None] * count
		group.predicted_time = parallel_time(group.cost, count, serial_fraction, batch_size)
	groups.sort(key=lambda g: (-g.cost, g.group_id))
	next_rank = 0
	for new_id, group in enumerate(groups):
		group.group_id = new_id
		group.ranks = list(range(next_rank, next_rank + len(group.ranks)))
		next_rank += len(group.ranks)
	return groups, list(range(next_rank, n_ranks))
