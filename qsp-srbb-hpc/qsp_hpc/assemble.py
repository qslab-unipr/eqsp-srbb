"""
Assemble the levels trained by separate jobs (qsp_hpc.run --only_tasks) into the total VQC.

	python -m qsp_hpc.assemble results_hpc/<run_name> --jobs 2577101 2577102
"""
import argparse
import glob
import json
import os
from datetime import datetime

import numpy as np

import qsp_hpc  # noqa: F401
from qsp_hpc.run import assemble_and_evaluate, log, to_json
from qsp_hpc.tasks import LevelTask

RUN_KEYS = ("n_qubits", "epochs", "batch_size", "lr", "loss", "num_samples", "state", "backend", "seed", "rep_index",
			"strategy", "keep_best", "patience")


def find_parts(paths, jobs=None):
	files = []
	for path in paths:
		files += sorted(glob.glob(os.path.join(path, "*_part-*.json"))) if os.path.isdir(path) else [path]
	if jobs:
		files = [f for f in files if any(f"_{job}_part-" in os.path.basename(f) for job in jobs)]
	return files


def check_same_run(files, parts):
	ref = parts[0]
	task_key = lambda d: [(t["task_id"], t["kind"], t["n_qubits"], t["seed"]) for t in d["tasks"]]
	for path, d in zip(files[1:], parts[1:]):
		different = [k for k in RUN_KEYS if d["args"].get(k) != ref["args"].get(k)]
		if different or task_key(d) != task_key(ref) or not np.allclose(d["theta_vector"], ref["theta_vector"]):
			raise SystemExit(f"{path} does not belong to the same run as {files[0]} (differences: {different or 'tasks'})")

	trained = sorted(r["task_id"] for d in parts for r in d["results"])
	expected = [t["task_id"] for t in ref["tasks"]]
	if trained != expected:
		raise SystemExit(f"trained tasks {trained}, expected {expected}: missing or duplicated levels")


def main(argv=None):
	parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
	parser.add_argument('paths', nargs='+', help='partial result files, or directories containing them')
	parser.add_argument('--jobs', nargs='*', default=None, help='keep only the parts written by these SLURM job ids')
	parser.add_argument('--out', type=str, default=None)
	args = parser.parse_args(argv)

	files = find_parts(args.paths, args.jobs)
	if not files:
		raise SystemExit(f"no partial result files (*_part-*.json) in {args.paths}")
	parts = []
	for path in files:
		with open(path) as f:
			parts.append(json.load(f))
	check_same_run(files, parts)

	ref = parts[0]
	N = ref["n_qubits"]
	state = np.array([complex(re, im) for re, im in ref["target_state"]])
	tasks = [LevelTask(t["task_id"], t["kind"], t["n_qubits"], np.array(t["target_phases"]), t["seed"]) for t in ref["tasks"]]
	results = sorted((r for d in parts for r in d["results"]), key=lambda r: r["task_id"])
	for r in results:
		r["params"] = np.array(r["params"])

	metrics, generated = assemble_and_evaluate(state, N, np.array(ref["theta_vector"]), tasks, results, ref["alpha_total"])
	log("=== FINAL METRICS (assembled from %d jobs) ===" % len(parts))
	for key, value in metrics.items():
		log(f"{key}: {value:.6e}")

	timing = [d["timing"] for d in parts]
	makespan = max(t["training_makespan"] for t in timing)
	span = max(t["wall_clock_train_end"] for t in timing) - min(t["wall_clock_train_start"] for t in timing)
	log(f"training makespan (slowest job): {makespan:.2f}s   wall-clock span including queue: {span:.2f}s")

	hostnames = [h for d in parts for h in d["environment"]["hostnames"]]
	n_ranks = sum(d["n_ranks"] for d in parts)
	output = {
		"args": {**ref["args"], "only_tasks": None},
		"n_qubits": N, "n_ranks": n_ranks, "n_groups": sum(d["n_groups"] for d in parts), "n_jobs": len(parts),
		"idle_ranks": [d["idle_ranks"] for d in parts], "partial": False,
		"parts": [os.path.basename(f) for f in files],
		"target_state": state, "theta_vector": ref["theta_vector"], "alpha_total": ref["alpha_total"],
		"tasks": ref["tasks"],
		"plan": [{**g, "job": i} for i, d in enumerate(parts) for g in d["plan"]],
		"predicted_makespan": max(d["predicted_makespan"] for d in parts),
		"results": results, "metrics": metrics, "generated_state": generated,
		"timing": {"training_makespan": makespan, "wall_clock_span": span,
				   "per_job_training_makespan": [t["training_makespan"] for t in timing],
				   "precompute": ref["timing"]["precompute"]},
		"environment": {"n_nodes": len(set(hostnames)), "hostnames": hostnames,
						"nodes": {h: n for d in parts for h, n in d["environment"].get("nodes", {}).items()},
						"jobs": [d["environment"] for d in parts]},
	}
	out_dir = args.out or os.path.dirname(os.path.abspath(files[0]))
	os.makedirs(out_dir, exist_ok=True)
	tag = os.environ.get("SLURM_JOB_ID", datetime.now().strftime("%Y%m%d-%H%M%S"))
	path = os.path.join(out_dir, f"N{N}_rep{ref['args']['rep_index']}_P{n_ranks}_J{len(parts)}_{ref['args']['backend']}_assembled_{tag}.json")
	with open(path, "w") as f:
		json.dump(to_json(output), f, indent=1)
	log(f"results written to {path}")
	return output


if __name__ == "__main__":
	main()
