"""MPI layer with a serial fallback."""
import time

import numpy as np

try:
	from mpi4py import MPI
except ImportError:
	MPI = None


class SerialComm:

	def Get_rank(self):
		return 0

	def Get_size(self):
		return 1

	def Barrier(self):
		pass

	def bcast(self, obj, root=0):
		return obj

	def gather(self, obj, root=0):
		return [obj]

	def allreduce(self, obj, op=None):
		return obj

	def Split(self, color=0, key=0):
		return self

	def Allreduce(self, sendbuf, recvbuf, op=None):
		recvbuf[...] = sendbuf


def get_world():
	return MPI.COMM_WORLD if MPI is not None else SerialComm()


def wtime():
	return MPI.Wtime() if MPI is not None else time.perf_counter()


def allreduce_sum(comm, array):
	array = np.ascontiguousarray(array, dtype=np.float64)
	out = np.empty_like(array)
	comm.Allreduce(array, out, op=MPI.SUM if MPI is not None else None)
	return out


def allreduce_max(comm, value):
	return comm.allreduce(value, op=MPI.MAX if MPI is not None else None)


def mpi_library_version():
	if MPI is None:
		return "serial (mpi4py not available)"
	return MPI.Get_library_version().strip().splitlines()[0]
