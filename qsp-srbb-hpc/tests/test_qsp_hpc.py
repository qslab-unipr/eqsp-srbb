"""python -m pytest tests -q"""
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pennylane as qml
import pytest
from pennylane import numpy as pnp

import qsp_hpc  # noqa: F401
import eval as legacy_eval
import qsp_srbb_circuit as USC
from qsp_hpc import assemble, plan, training
from qsp_hpc.mpi_utils import SerialComm
from qsp_hpc.run import main
from qsp_hpc.schedule import plan_groups
from qsp_hpc.tasks import LevelTask, build_tasks
from qsp_hpc.training import ReferenceKernel, VectorizedKernel, init_task, level_diagonal, level_matrix, train_task

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def random_tasks(n_qubits, include_phase, seed=0):
	rng = np.random.default_rng(seed)
	state = rng.normal(size=2**n_qubits) + 1j * rng.normal(size=2**n_qubits)
	state /= np.linalg.norm(state)
	tasks, theta_vector, alpha_total = build_tasks(state, n_qubits, include_phase, np.random.SeedSequence(seed))
	return state, tasks


def config(**overrides):
	cfg = dict(epochs=2, batch_size=16, lr=0.01, loss="fidelity", num_samples=40, backend="reference")
	cfg.update(overrides)
	return SimpleNamespace(**cfg)


def sequential_training(module, task, cfg, X, params0, tmp_path, monkeypatch):
	"""training() of a sequential module (eval.py or strategies/*.py) on the data and initial parameters of train_task."""
	Y = [np.outer(p, np.conj(p)) for p in X * np.exp(1j * task.target_phases)]
	monkeypatch.setattr(USC, "Theta_array_gen",
						lambda state, n, single_level=False: (pnp.array(np.array(params0), requires_grad=True), task.n_params))
	args = SimpleNamespace(n_qubits=task.n_qubits, opt="Adam", lr=cfg.lr, epochs=cfg.epochs,
						   batch_size=cfg.batch_size, loss=cfg.loss, path=str(tmp_path) + "/")
	os.makedirs(tmp_path / f"{task.n_qubits}qubit" / "0", exist_ok=True)
	device = qml.device("default.qubit", wires=task.n_qubits)
	params, *_ = module.training(list(X), Y, "", 0, device, "random", "test", task.is_phase, args, False, 0)
	return np.asarray(params)


@pytest.mark.parametrize("kind_index", [0, -1])
@pytest.mark.parametrize("loss", ["fidelity", "trace_distance"])
def test_vectorized_kernel_matches_reference(kind_index, loss):
	_, tasks = random_tasks(4, include_phase=True)
	task = tasks[kind_index]
	X, params = init_task(task, 12)
	psi = X * np.exp(1j * task.target_phases)
	ref, vec = ReferenceKernel(task, loss), VectorizedKernel(task, loss)
	f_ref = lambda p: ref(p, X, ref.labels(psi))
	f_vec = lambda p: vec(p, X, vec.labels(psi))
	assert np.isclose(f_ref(params), f_vec(params), atol=1e-6)
	assert np.allclose(qml.grad(f_ref)(params), qml.grad(f_vec)(params), atol=1e-5)


@pytest.mark.parametrize("kind", ["mod", "phase"])
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_level_diagonal_matches_full_matrix(kind, k):
	task = LevelTask(0, kind, k, np.zeros(2**k), 0)
	params = np.random.default_rng(k).normal(size=task.n_params)
	M = level_matrix(params, task)
	assert np.allclose(M, np.diag(np.diag(M)), atol=1e-13)
	assert np.allclose(np.diag(M), level_diagonal(params, task), atol=1e-13)


def test_reference_backend_reproduces_legacy_training(tmp_path, monkeypatch):
	_, tasks = random_tasks(3, include_phase=False)
	task = tasks[-1]
	cfg = config()
	X, params0 = init_task(task, cfg.num_samples)
	legacy = sequential_training(legacy_eval, task, cfg, X, params0, tmp_path, monkeypatch)
	result = train_task(task, cfg, SerialComm(), X=X, params=pnp.array(np.array(params0), requires_grad=True))
	assert np.array_equal(legacy, result["params"])


@pytest.mark.parametrize("strategy, k, epochs, lr", [("cosine", 3, 4, 0.01), ("plateau", 3, 12, 0.5), ("gd_switch", 6, 5, 0.01)])
def test_strategies_reproduce_sequential_training(strategy, k, epochs, lr, tmp_path, monkeypatch):
	_, tasks = random_tasks(k, include_phase=False)
	task = tasks[-1]
	cfg = config(strategy=strategy, epochs=epochs, lr=lr, num_samples=24, batch_size=8)
	X, params0 = init_task(task, cfg.num_samples)
	sequential = sequential_training(importlib.import_module(f"strategies.{strategy}"), task, cfg, X, params0, tmp_path, monkeypatch)
	result = train_task(task, cfg, SerialComm(), X=X, params=pnp.array(np.array(params0), requires_grad=True))
	assert np.array_equal(sequential, result["params"])


def test_curriculum_stages():
	_, tasks = random_tasks(4, include_phase=False)
	task = tasks[-1]
	result = train_task(task, config(strategy="curriculum", backend="vectorized", epochs=3), SerialComm())
	assert [h["stage"] for h in result["history"]] == [0] * 15 + [1] * 15 + [2] * 15 + [3] * 3
	assert result["epochs_run"] == training.CURRICULUM_EPOCHS * (task.n_qubits - 1) + 3


def test_restart(monkeypatch):
	_, tasks = random_tasks(3, include_phase=True)
	cfg = config(strategy="restart", backend="vectorized", epochs=17)
	for task in (tasks[-2], tasks[-1]):
		monkeypatch.setattr(training, "RESTART_FIDELITY", 0.0)
		once = train_task(task, cfg, SerialComm())
		assert once["attempts"] == 1
		assert np.array_equal(once["params"], train_task(task, config(backend="vectorized", epochs=17), SerialComm())["params"])
		monkeypatch.setattr(training, "RESTART_FIDELITY", 2.0)
		always = train_task(task, cfg, SerialComm())
		n = training.MAX_RESTARTS[task.kind]
		assert always["attempts"] == n + 1
		assert always["epochs_run"] == n * (training.RESTART_EPOCH + 1) + cfg.epochs


def test_strategy_none_history_matches_plain_run():
	_, tasks = random_tasks(3, include_phase=False)
	task = tasks[-1]
	plain = train_task(task, config(backend="vectorized", epochs=5), SerialComm())
	none = train_task(task, config(backend="vectorized", epochs=5, strategy="none"), SerialComm())
	assert np.array_equal(plain["params"], none["params"]) and plain["history"] == none["history"]


def test_keep_best_and_patience_do_not_change_the_trajectory():
	_, tasks = random_tasks(3, include_phase=False)
	task = tasks[-1]
	cfg = dict(epochs=30, backend="vectorized", num_samples=64, lr=0.3)
	last = train_task(task, config(**cfg), SerialComm())
	best = train_task(task, config(**cfg, keep_best=True), SerialComm())
	stopped = train_task(task, config(**cfg, patience=2), SerialComm())

	assert best["history"] == last["history"] and best["best_cost"] == last["best_cost"]
	assert best["gate_fidelity_last"] == last["gate_fidelity"]
	assert best["best_cost"] <= min(h["last_batch_cost"] for h in last["history"])
	assert stopped["history"] == last["history"][:stopped["epochs_run"]]
	assert stopped["epochs_run"] == 30 or stopped["epochs_run"] - 1 - stopped["best_epoch"] == 2


@pytest.mark.parametrize("n_ranks", [1, 2, 3, 5, 8, 16, 64, 200])
@pytest.mark.parametrize("n_groups", [0, 1, 2, 3])
def test_plan_groups_is_a_partition(n_ranks, n_groups):
	_, tasks = random_tasks(6, include_phase=True)
	groups, idle = plan_groups(tasks, n_ranks, n_groups, batch_size=64)
	ranks = [r for g in groups for r in g.ranks] + idle
	assert ranks == list(range(n_ranks))
	assert sorted(t for g in groups for t in g.task_ids) == [t.task_id for t in tasks]
	assert all(1 <= len(g.ranks) <= 64 for g in groups)
	if n_groups == 1:
		assert len(groups) == 1


def test_plan_groups_balances_the_cost_model():
	_, tasks = random_tasks(8, include_phase=False)
	groups, _ = plan_groups(tasks, 16, n_groups=2)
	assert [len(g.ranks) for g in groups] == [8, 8]
	assert [t.n_qubits for t in tasks if t.task_id in groups[0].task_ids] == [8]


def test_plan_groups_uses_only_rank_counts_that_shorten_a_step():
	_, tasks = random_tasks(6, include_phase=False)
	groups, idle = plan_groups(tasks, 17, n_groups=1, batch_size=64)
	assert len(groups[0].ranks) == 16 and idle == [16]


@pytest.mark.parametrize("n_ranks", [2, 4, 8, 32, 128])
def test_auto_plan_is_never_worse_than_fixed_plans(n_ranks):
	_, tasks = random_tasks(8, include_phase=True)
	auto = max(g.predicted_time for g in plan_groups(tasks, n_ranks, 0, batch_size=64)[0])
	for G in range(1, min(n_ranks, len(tasks)) + 1):
		fixed = max(g.predicted_time for g in plan_groups(tasks, n_ranks, G, batch_size=64)[0])
		assert auto <= fixed * (1 + 1e-9)


def test_end_to_end_serial(tmp_path):
	args = ["--state_config", os.path.join(REPO, "configs", "state_config_3.py"), "--epochs", "2",
			"--num_samples", "64", "--backend", "vectorized", "--state", "True", "--out", str(tmp_path)]
	output = main(args)
	assert set(output["metrics"]) == {"infidelity_moduli", "infidelity_state", "trace_distance"}
	assert [r["kind"] + str(r["n_qubits"]) for r in output["results"]] == ["mod2", "mod3", "phase3"]
	assert len(glob.glob(str(tmp_path / "*" / "*.json"))) == 1


def test_multijob_matches_single_job(tmp_path):
	common = ["--state_config", os.path.join(REPO, "configs", "state_config_4.py"), "--epochs", "2",
			  "--num_samples", "64", "--backend", "vectorized", "--state", "True"]
	single = main(common + ["--out", str(tmp_path / "single")])
	main(common + ["--only_tasks", "mod4", "--out", str(tmp_path / "parts")])
	main(common + ["--only_tasks", "mod2,mod3,phase4", "--out", str(tmp_path / "parts")])
	assembled = assemble.main([str(tmp_path / "parts" / single["args"]["run_name"])])

	assert assembled["n_jobs"] == 2
	for r, s in zip(assembled["results"], single["results"]):
		assert np.array_equal(np.asarray(r["params"]), s["params"])
	for key, value in single["metrics"].items():
		assert np.isclose(assembled["metrics"][key], value, rtol=1e-12, atol=1e-15)


def test_plan_respects_the_per_job_core_limit(capsys):
	plan.main(["--state_config", os.path.join(REPO, "configs", "state_config_8.py"), "--ranks", "128",
			   "--max_ranks_per_job", "32"])
	lines = [line.split() for line in capsys.readouterr().out.splitlines()]
	assert all(int(ranks) <= 32 for ranks, _ in lines)
	labels = sorted(label for _, tasks in lines for label in tasks.split(","))
	assert labels == sorted(f"mod{k}" for k in range(2, 9))


@pytest.mark.parametrize("strategy", ["none", "cosine", "plateau", "gd_switch", "curriculum", pytest.param("restart", marks=pytest.mark.xfail(
	reason="strategies/restart.py: when the last attempt also restarts, training() returns U_approx=None and eval() fails"))])
def test_sequential_pipeline_runs(strategy, tmp_path):
	cfg = tmp_path / "cfg.py"
	cfg.write_text("run_name = 'smoke'\nn_qubits = 2\nepochs = 17\nstate_type = 'r'\nspecific_state = None\n"
				   "custom_coefficients = None\ndensity = 'd'\ncoefficient_type = 'c'\n")
	env = dict(os.environ, MPLBACKEND="Agg", PYTHONWARNINGS="ignore")
	subprocess.run([sys.executable, os.path.join(REPO, "main.py"), "--state_config", str(cfg), "--num_samples", "8",
					"--state", "True", "--strategy", strategy, "--path", str(tmp_path) + "/"],
				   check=True, cwd=tmp_path, env=env, capture_output=True)


@pytest.mark.skipif(shutil.which("mpiexec") is None, reason="mpiexec not available")
@pytest.mark.parametrize("strategy", ["none", "curriculum", "restart"])
def test_mpi_matches_serial(strategy, tmp_path):
	common = [sys.executable, "-m", "qsp_hpc.run", "--state_config", os.path.join(REPO, "configs", "state_config_4.py"),
			  "--epochs", "17" if strategy == "restart" else "2", "--num_samples", "100", "--backend", "vectorized",
			  "--state", "True", "--strategy", strategy]
	env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONWARNINGS="ignore")
	runs = {"serial": ([], 0), "data": (["mpiexec", "-n", "3"], 1), "hybrid": (["mpiexec", "-n", "4"], 0)}
	params = {}
	for name, (launcher, groups) in runs.items():
		out = tmp_path / name
		subprocess.run(launcher + common + ["--groups", str(groups), "--out", str(out)],
					   check=True, cwd=REPO, env=env, capture_output=True)
		data = json.load(open(glob.glob(str(out / "*" / "*.json"))[0]))
		params[name] = [np.array(r["params"]) for r in data["results"]]
	for name in ("data", "hybrid"):
		for p, q in zip(params[name], params["serial"]):
			assert np.allclose(p, q, atol=1e-12, rtol=0)
