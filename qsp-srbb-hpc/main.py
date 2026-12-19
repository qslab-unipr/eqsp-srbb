import config
import importlib
import argparse
import autograd.numpy as anp
import os
import eval
from datetime import datetime
import time


def get_args():
	parser = argparse.ArgumentParser()

	parser.add_argument('--run_name', type=str, default="run_1", help='name of current run')

	parser.add_argument('--epochs', type=int, default=50, help='number of epochs')
	parser.add_argument('--batch_size', type=int, default=64, help='number of elements in batch')

	parser.add_argument('--lr', type=float, default=0.01, help='learning rate')
	parser.add_argument('--opt', type=str, default='Adam', choices=['Adam', 'Nelder_Mead'], help = 'optimizer used for training')

	parser.add_argument('--loss', type=str, default = 'fidelity', choices=['trace_distance', 'frob', 'fidelity'], help='loss function')
	parser.add_argument('--num_samples', type=int, default=1000, help="if trace or fidelity losses are used, you can set number of states for training set")
	parser.add_argument('--test_size', type=int, default=500, help="size of testset")

	parser.add_argument('--num_layer', type=int, default = 1, choices=range(1, 10), help = 'number of circuit repetition')
	parser.add_argument('--only_test', type=bool, default=False, help='True if you do not want to train the network, but retrieve the data from file')

	parser.add_argument('--device', type = str, default = "sim", choices = ["sim", "hw", "iqm"], help = 'choose if you want to execute on the pennylane simulator or on real hw')
	parser.add_argument('--n_qubits', type = int, default = 2, help = 'number of qubits')

	parser.add_argument('--path', type=str, default=os.path.join(os.getcwd(), "resultsNew/"), help="where to save/load the files")

	parser.add_argument('--state_config', type=str, default='configs/state_config.py', help='Python state-config: either a file path (configs/state_config.py) or a dotted module name (configs.state_config)')

	parser.add_argument('--rep_index', type=int, default=0, help='index used to differentiate output directories per HPC array task')

	parser.add_argument('--state', type=bool, default=False, choices=[True, False], help = "if True, the VQC will achieve the desired state, otherwise it will achieve the probabilities associated to it")

	parser.add_argument('--initial_state', type=str, default='zero', choices=['zero', 'random'], help='choose if we want to start from |0> and arrive to |phi> or from another random state |psi> -> |0> -> |phi>')

	parser.add_argument('--strategy', type=str, default='none', choices=['none', 'cosine', 'plateau', 'gd_switch', 'curriculum', 'restart'], help='optimization strategy: none = eval.py, otherwise strategies/<name>.py')

	return parser.parse_args()


def main(args, start_time):

	dev = config.set_device(args.n_qubits, args.device)
	print("Device: ", dev)

	ideal_module_name=f'circuits.ideal_circuitN{args.n_qubits}'
	ideal_module=importlib.import_module(ideal_module_name)

	pipeline = eval if args.strategy == 'none' else importlib.import_module(f'strategies.{args.strategy}')
	pipeline.eval("random", ideal_module, args, args.rep_index, dev, start_time=start_time)


if __name__ == "__main__":
	start_time = time.time()
	print("Start:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
	args = get_args()
	args = eval.apply_config_overrides(args)
	print(args)
	main(args, start_time)
