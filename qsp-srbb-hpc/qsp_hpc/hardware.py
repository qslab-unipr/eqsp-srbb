"""Hardware description of the nodes of a run."""
import glob
import os
import platform
import socket
import subprocess


def _read(path):
	try:
		with open(path) as f:
			return f.read().strip()
	except OSError:
		return None


def node_specs():
	spec = {"hostname": socket.gethostname(), "machine": platform.machine(), "kernel": platform.release(),
			"logical_cpus": os.cpu_count()}

	models, sockets, cores = set(), set(), set()
	phys = core = None
	for line in (_read("/proc/cpuinfo") or "").splitlines() + [""]:
		key, _, value = (part.strip() for part in line.partition(":"))
		if key == "model name":
			models.add(value)
		elif key == "physical id":
			phys = value
			sockets.add(value)
		elif key == "core id":
			core = value
		elif not line.strip():
			if phys is not None and core is not None:
				cores.add((phys, core))
			phys = core = None
	spec["cpu_model"] = ", ".join(sorted(models)) or platform.processor() or None
	spec["sockets"] = len(sockets) or None
	spec["physical_cores"] = len(cores) or None
	spec["threads_per_core"] = spec["logical_cpus"] // len(cores) if cores and spec["logical_cpus"] else None

	max_khz = _read("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")
	spec["cpu_max_ghz"] = round(int(max_khz) / 1e6, 2) if max_khz and max_khz.isdigit() else None
	spec["l3_cache"] = _read("/sys/devices/system/cpu/cpu0/cache/index3/size")
	spec["numa_nodes"] = len(glob.glob("/sys/devices/system/node/node[0-9]*")) or None

	mem_kb = next((line.split()[1] for line in (_read("/proc/meminfo") or "").splitlines() if line.startswith("MemTotal:")), None)
	spec["memory_gb"] = round(int(mem_kb) / 1024**2, 1) if mem_kb else None

	os_release = dict(line.split("=", 1) for line in (_read("/etc/os-release") or "").splitlines() if "=" in line)
	spec["os"] = os_release.get("PRETTY_NAME", "").strip('"') or platform.platform()

	spec["infiniband"] = [
		{"device": port.split("/")[4], "port": port.split("/")[6], "rate": _read(port + "/rate"),
		 "state": _read(port + "/state"), "link_layer": _read(port + "/link_layer")}
		for port in sorted(glob.glob("/sys/class/infiniband/*/ports/*"))]

	try:
		spec["affinity"] = sorted(os.sched_getaffinity(0))
	except AttributeError:
		spec["affinity"] = None
	return spec


def slurm_nodes(hosts):
	if not hosts or "SLURM_JOB_ID" not in os.environ:
		return {}
	try:
		out = subprocess.run(["scontrol", "show", "node", ",".join(sorted(hosts))],
							 capture_output=True, text=True, timeout=20).stdout
	except Exception:
		return {}
	keep = ("CPUTot", "Sockets", "CoresPerSocket", "ThreadsPerCore", "RealMemory", "AvailableFeatures", "Partitions", "OS")
	nodes, current = {}, None
	for token in out.split():
		key, _, value = token.partition("=")
		if key == "NodeName":
			current = nodes.setdefault(value, {})
		elif current is not None and key in keep:
			current[key] = value
	return nodes
