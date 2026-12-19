"""
Aggregate the JSON outputs of qsp_hpc.run into runs.csv and summary.csv.

	python -m qsp_hpc.collect results_hpc/<run_name>

Speedups are against the median makespan of the P=1 runs of the same configuration.
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np


def load_runs(directory):
	rows = []
	for path in sorted(glob.glob(os.path.join(directory, "*.json"))):
		with open(path) as f:
			d = json.load(f)
		if d.get("partial"):
			continue
		results = d["results"]
		rows.append({
			"file": os.path.basename(path),
			"n_qubits": d["n_qubits"], "backend": d["args"]["backend"], "epochs": d["args"]["epochs"],
			"phase": d["args"]["state"], "strategy": d["args"].get("strategy", "none"), "rep": d["args"]["rep_index"],
			"n_ranks": d["n_ranks"], "n_groups": d["n_groups"], "n_nodes": d["environment"]["n_nodes"],
			"n_jobs": d.get("n_jobs", 1),
			"cpu_model": "; ".join(sorted({n.get("cpu_model") or "?" for n in d["environment"].get("nodes", {}).values()})) or None,
			"makespan": d["timing"]["training_makespan"], "predicted_makespan": d.get("predicted_makespan"),
			"sum_task_time": sum(r["time_total"] for r in results),
			"max_allreduce_time": max(r["time_allreduce"] for r in results),
			"min_gate_fidelity": min(r["gate_fidelity"] for r in results),
			"keep_best": d["args"].get("keep_best", False), "patience": d["args"].get("patience", 0),
			"max_epochs_run": max(r.get("epochs_run", d["args"]["epochs"]) for r in results),
			"max_attempts": max(r.get("attempts", 1) for r in results),
			"max_param_divergence": max(r["param_divergence_across_ranks"] for r in results),
			**{f"metric_{k}": v for k, v in d["metrics"].items()},
		})
	return rows


def summarize(rows):
	config_key = lambda r: (r["n_qubits"], r["backend"], r["epochs"], r["phase"], r["strategy"], r["keep_best"])
	baseline = defaultdict(list)
	for r in rows:
		if r["n_ranks"] == 1:
			baseline[config_key(r)].append(r["makespan"])

	groups = defaultdict(list)
	for r in rows:
		groups[config_key(r) + (r["n_ranks"], r["n_groups"], r["n_nodes"], r["n_jobs"])].append(r)

	summary = []
	for key, runs in sorted(groups.items()):
		times = np.array([r["makespan"] for r in runs])
		t1 = np.median(baseline[key[:6]]) if baseline[key[:6]] else np.nan
		median = float(np.median(times))
		summary.append({
			"n_qubits": key[0], "backend": key[1], "epochs": key[2], "phase": key[3], "strategy": key[4],
			"keep_best": key[5], "n_ranks": key[6], "n_groups": key[7], "n_nodes": key[8], "n_jobs": key[9],
			"runs": len(runs), "makespan_median": median, "makespan_min": float(times.min()),
			"makespan_max": float(times.max()), "speedup": t1 / median, "efficiency": t1 / median / key[6],
			"predicted_makespan": runs[0]["predicted_makespan"],
			"metric_trace_distance_median": float(np.median([r["metric_trace_distance"] for r in runs])),
		})
	return summary


def write_csv(rows, path):
	if not rows:
		return
	with open(path, "w", newline="") as f:
		writer = csv.DictWriter(f, fieldnames=list(rows[0]))
		writer.writeheader()
		writer.writerows(rows)


def main(directory):
	rows = load_runs(directory)
	if not rows:
		print(f"no result files (*.json) in {os.path.abspath(directory)}")
		return
	summary = summarize(rows)
	write_csv(rows, os.path.join(directory, "runs.csv"))
	write_csv(summary, os.path.join(directory, "summary.csv"))
	for s in summary:
		print(f"N={s['n_qubits']} {s['backend']:10s} {s['strategy']:10s} keep_best={s['keep_best']!s:5s} P={s['n_ranks']:4d} "
			  f"G={s['n_groups']:2d} runs={s['runs']}  makespan {s['makespan_median']:9.2f}s  speedup {s['speedup']:6.2f}  "
			  f"trace distance {s['metric_trace_distance_median']:.2e}")


if __name__ == "__main__":
	main(sys.argv[1])
