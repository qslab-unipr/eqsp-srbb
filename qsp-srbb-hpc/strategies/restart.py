import qsp_srbb_circuit as USC
import pennylane as qml
import numpy as np
import autograd.numpy as anp
import pickle
import scipy.optimize
from scipy.linalg import sqrtm
import time
import os
import math
import sys
import matplotlib.pyplot as plt
from utils import (
	print_state_components,
	generateThetaVect,
	print_theta_grouped,
	b_from_state_phases_mean,
	b_from_theta_level,
	create_dataset,
	format_matrix,
	check_y_ideal_density,
	print_qsp_circuit
	)
import losses
import importlib
import config
import debug_config as debug
import copy


# preset known states for the 's' branch: maps choice id -> (required N, coefficients)
_KNOWN_STATES = {
	1:  (2, [math.sqrt(1/2), 0, 0, math.sqrt(1/2)]),
	2:  (2, [math.sqrt(1/2), 0, 0, -math.sqrt(1/2)]),
	3:  (2, [0, math.sqrt(1/2), math.sqrt(1/2), 0]),
	4:  (2, [0, math.sqrt(1/2), -math.sqrt(1/2), 0]),
	5:  (3, [math.sqrt(1/2), 0, 0, 0, 0, 0, 0, math.sqrt(1/2)]),
	6:  (4, [math.sqrt(1/2), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, math.sqrt(1/2)]),
	7:  (3, [0, math.sqrt(1/3), math.sqrt(1/3), 0, math.sqrt(1/3), 0, 0, 0]),
	8:  (4, [0, math.sqrt(1/4), math.sqrt(1/4), 0, math.sqrt(1/4), 0, 0, 0, math.sqrt(1/4), 0, 0, 0, 0, 0, 0, 0]),
	9:  (3, [0, 0, 0, math.sqrt(1/3), 0, math.sqrt(1/3), math.sqrt(1/3), 0]),
	10: (4, [0, 0, 0, math.sqrt(1/6), 0, math.sqrt(1/6), math.sqrt(1/6), 0, 0, math.sqrt(1/6), math.sqrt(1/6), 0, math.sqrt(1/6), 0, 0, 0]),
}


def _random_coefficients(n_qubits, coefficient_type):
	if coefficient_type == 'p':
		return np.abs(np.random.normal(size=2**n_qubits))
	if coefficient_type == 'n':
		return np.random.normal(size=2**n_qubits)
	if coefficient_type == 'c':
		return np.random.normal(size=2**n_qubits) + 1j * np.random.normal(size=2**n_qubits)
	raise Exception(f"Invalid coefficient_type in state config: {coefficient_type!r} (expected 'p', 'n' or 'c')")


def _load_state_config(state_config):
	"""
	Load a Python state-config either by file path (e.g. 'configs/state_config.py')
	or by dotted module name (e.g. 'configs.state_config'). File path takes precedence
	when the string ends with '.py' or points to an existing file: this is robust on HPC
	where the configs directory may not be on sys.path.
	"""
	if state_config.endswith('.py') or os.path.isfile(state_config):
		import importlib.util
		spec = importlib.util.spec_from_file_location("state_config", state_config)
		if spec is None or spec.loader is None:
			raise Exception(f"state_config: cannot load Python module from path {state_config!r}")
		cfg = importlib.util.module_from_spec(spec)
		spec.loader.exec_module(cfg)
		return cfg
	return importlib.import_module(state_config)


def apply_config_overrides(args):
	"""
	Override args fields with values from the Python state-config module when present.

	args.state_config can be either a file path ('configs/state_config.py') or a dotted
	module name ('configs.state_config'). Honored attributes: n_qubits (int), epochs (int),
	run_name (str). Config values win over CLI defaults.
	"""
	cfg = _load_state_config(args.state_config)

	if getattr(cfg, 'n_qubits', None) is not None:
		args.n_qubits = int(cfg.n_qubits)
	if getattr(cfg, 'epochs', None) is not None:
		args.epochs = int(cfg.epochs)
	if getattr(cfg, 'run_name', None) is not None:
		args.run_name = str(cfg.run_name)

	return args


def build_state_from_config(state_config, n_qubits):
	"""
	Read state-construction choices from a Python config (file path or dotted module
	name) and return (N, coefficients).

	Expected module attributes:
		state_type:           "s" (specific) or "r" (random)
		specific_state:       int 1..11 (only when state_type == "s")
		custom_coefficients:  list of floats (only when specific_state == 11)
		density:              "d" (dense) or "s" (sparse) (only when state_type == "r")
		coefficient_type:     "p", "n" or "c" (only when state_type == "r")
	"""
	cfg = _load_state_config(state_config)

	state_type = str(getattr(cfg, 'state_type', '')).strip().lower()

	if state_type == 's':
		specific_state = getattr(cfg, 'specific_state', None)
		if specific_state is None:
			raise Exception("state_config: 'specific_state' is required when state_type == 's'")
		specific_state = int(specific_state)

		if specific_state in _KNOWN_STATES:
			required_N, coefficients = _KNOWN_STATES[specific_state]
			if n_qubits != required_N:
				raise Exception(f"state_config: specific_state={specific_state} requires --n_qubits {required_N}, got {n_qubits}")
			return required_N, list(coefficients)

		if specific_state == 11:
			custom = getattr(cfg, 'custom_coefficients', None)
			if custom is None:
				raise Exception("state_config: 'custom_coefficients' is required when specific_state == 11")
			coefficients = [float(x) for x in custom]
			if len(coefficients) != 2**n_qubits:
				raise Exception(f"state_config: custom_coefficients has length {len(coefficients)}, expected {2**n_qubits} for n_qubits={n_qubits}")
			return n_qubits, coefficients

		raise Exception(f"state_config: invalid specific_state {specific_state} (expected 1..11)")

	if state_type == 'r':
		density = str(getattr(cfg, 'density', '')).strip().lower()
		coefficient_type = str(getattr(cfg, 'coefficient_type', '')).strip().lower()

		numbers = _random_coefficients(n_qubits, coefficient_type)

		if density == 's':
			zero_indices = np.random.choice(2**n_qubits, np.random.randint(1, 2**n_qubits), replace=False)
			numbers[zero_indices] = 0
		elif density != 'd':
			raise Exception(f"Invalid density in state config: {density!r} (expected 'd' or 's')")

		numbers = numbers / np.linalg.norm(numbers, ord=2)
		return n_qubits, numbers.tolist()

	raise Exception(f"Invalid state_type in state config: {state_type!r} (expected 's' or 'r')")


def eval(c, ideal_module, args, index, device, U_approxIS = None, initial_state = None, start_time = None):
	"""
    Main evaluation pipeline for the approximate Quantum State Preparation (QSP) algorithm.
    
    This function manages the classical pre-processing (BST), the generation of local target 
    matrices for each structural level, and the parallelized training of the Variational 
    Quantum Circuits (VQCs) based on the SRBB diagonal sub-algebra.

    Args:
        c (str): Name of the ideal circuit to consider.
        ideal_module (module): Module containing the ideal circuit.
        args (Namespace): Parsed command-line arguments.
        index (int): State index identifier.
        device (qml.Device): The selected PennyLane device.
        U_approxIS (np.ndarray, optional): Approximated unitary for the initial state.
        initial_state (np.ndarray, optional): Custom initial state.
        start_time (float, optional): Timestamp of execution start.

    Returns:
        tuple: (U_tot, initial_state) where U_tot is the final combined unitary matrix.
    """

	dir = args.path + str(args.n_qubits) + 'qubit/' + args.run_name + '_N' + str(args.n_qubits) + args.loss + args.opt + str(args.epochs)

	pathName = 'state' + str(index) + args.run_name + c + 'LR' + str(args.lr) + args.opt + args.loss + str(args.epochs) + str(args.num_samples) + "BS" + str(args.batch_size)

	if not os.path.exists(args.path + str(args.n_qubits) + 'qubit/'):
		os.makedirs(args.path + str(args.n_qubits) + 'qubit/')

	if not os.path.exists(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/'):
		os.makedirs(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/')

	np.set_printoptions(precision=3, suppress=True, linewidth=120)

	try:
		N, coefficients = build_state_from_config(args.state_config, args.n_qubits)
	except Exception as e:
		print(e)
		sys.exit(1)

	state = np.array(coefficients, dtype=complex)
	assert np.isclose(np.linalg.norm(state), 1.0, atol=1e-12), "State not normalized"
	if debug.DEBUG_STATE:
		print_state_components(state, N)

    # the moduli block is in SU(2^n); the phases are a diagonal U(2^n), mapped to SU(2^n) by removing the mean global phase

	param_start_time = time.perf_counter()

	theta_vector = generateThetaVect(state, N)  # BST angles (len = 2^n - 1)
	if debug.DEBUG_THETA:
		print_theta_grouped(theta_vector, N)

	print("\n=== CLASSICAL PRECOMPUTATION: UCG (UCRy) levels for moduli ===")

	for l in range(1, N):
		if debug.DEBUG_LEVELS:
			print(f"\n--- Level l={l}  [UCG (UCRy) on {l+1} qubits] ---")

        # UCRy -> UCRz: same angles, entering as diag(exp{-i\theta1}, exp{i\theta1}, ...); b is the phase vector of each level
		b = b_from_theta_level(theta_vector, l)

		if debug.DEBUG_LEVELS:
			print(f"b (len={len(b)}): {b}")

	param_end_time = time.perf_counter()

	# standard QSP, starting from |0>
	IS = False

	X_train,X_test=create_dataset(args)

	np.set_printoptions(precision=3, suppress=True, linewidth=120)

	N = args.n_qubits

	y_ideal_k = []
	X_train_k = []
	X_test_k = []
	matrix_k = []

	for l in range(1, N):
		ideal_module_name = f'circuits.ideal_circuitN{l+1}'
		ideal_module = importlib.import_module(ideal_module_name)
		circuit_func = getattr(ideal_module, "random")
		device = config.set_device(l+1, args.device)
		args.n_qubits = l+1
		X_train_tmp,X_test_tmp=create_dataset(args)
		X_train_k.append(X_train_tmp)
		X_test_k.append(X_test_tmp)
		print(f"Level {l}: Device Dimension={l+1}, Data Length={len(X_train_tmp[0])}")

		try:
			b = b_from_theta_level(theta_vector, l)
		except IndexError:
			print(f"ERRORE: theta_vector troppo corto per generare il livello l={l}")
			break

		diag_vals = np.exp(1j * b)
		matrix_l = np.diag(diag_vals)
		matrix_k.append(matrix_l)

		if debug.DEBUG_LEVELS_MATRICES:
			print(f"\n" + "="*30 + f" Level l={l+1} [UCG on {l+1} qubits] " + "="*30)
			det = np.prod(diag_vals)
			print(f"Size b: {len(b)} -> Matrix {matrix_l.shape}")
			print(f"Determinant: {det:.5f}")

			print("Matrix:")
			print(matrix_l)

		current_y_ideal = [
			circuit_func(device, l+1)(x, matrix_l, args.device)
			for x in X_train_k[l-1]
		]

		y_ideal_k.append(current_y_ideal)

		if debug.DEBUG_LEVELS_MATRICES:
			print(f"-> Calculated y_ideal for level {l}. Processed samples: {len(current_y_ideal)}")
			print(f"\n" + "="*30 + f" ALGEBRAIC VERIFICATION " + "="*30)
			ok, stats = check_y_ideal_density(X_train_k[l-1], y_ideal_k[l-1], matrix_l)
			print(f"Level {l+1} ok={ok} stats={stats}")

	print("\nTarget levels generation completed.")

	x_max=2**(args.n_qubits-1)-1 # number of ProdT_factors and M_factors of the Z block

	if args.only_test==False:

		start_time=time.time()
		trained_total_params = [2 * theta_vector[0]]

		for l in range(1, N):
			print("MODULO TRAINING LEVEL: ", l+1)
			args_k = copy.deepcopy(args)
			args_k.n_qubits = l+1
			device = config.set_device(l+1, args.device)

			curr_X_train = X_train_k[l-1]
			curr_Y_ideal = y_ideal_k[l-1]
			target_matrix = matrix_k[l-1]

			max_restarts = 5

			for attempt in range(max_restarts + 1):
				if attempt > 0:
					print(f"\n--- TENTATIVO DI RESTART {attempt}/{max_restarts} PER IL LIVELLO {l+1} ---")
					print("Generazione di un nuovo dataset (X_train) e ricalcolo etichette ideali...")

					# a new training set changes the loss landscape
					curr_X_train, _ = create_dataset(args_k)

					ideal_module_name = f'circuits.ideal_circuitN{l+1}'
					ideal_module = importlib.import_module(ideal_module_name)
					circuit_func = getattr(ideal_module, "random")

					curr_Y_ideal = [
					    circuit_func(device, l+1)(x, target_matrix, args.device)
					    for x in curr_X_train
					]

				params, loss, U_approx, rot_count, needs_restart = training(
					curr_X_train, curr_Y_ideal, dir, x_max, device, c, pathName,
					False, args_k, IS, index, target_matrix=target_matrix
				)

				if not needs_restart:
					break
			num_params_reali = 2**(args_k.n_qubits) - 1
			trained_total_params.extend(params[:num_params_reali])

			end_time=time.time()
			elapsed_time=end_time-start_time

			# gate fidelity: |Tr(U_ideal^dagger * U_approx)| / 2^n
			U_ideal_corrente = matrix_k[l-1]
			traccia = np.trace(np.dot(np.conj(U_ideal_corrente).T, U_approx))
			gate_fidelity = np.abs(traccia) / (2**args_k.n_qubits)

			print(f"Gate Fidelity (Z-factor vs U_ideal): {gate_fidelity:.8f}")

		device_tot = config.set_device(N, args.device)
		SU_total_approx = qml.matrix(USC.make_total_circuit_qnode(device_tot, args.n_qubits))(trained_total_params, x_max, rot_count, [], [], initial_state, False, target_level=args.n_qubits, pure_diagonal=False)

		generated_state = SU_total_approx[:, 0]
		target_moduli = np.abs(state)

		device_tot = config.set_device(N, args.device)
		SU_total_approx = qml.matrix(USC.make_total_circuit_qnode(device_tot, args.n_qubits))(trained_total_params, x_max, rot_count, [], [], initial_state, False, target_level=args.n_qubits, pure_diagonal=False)

		generated_state_moduli = SU_total_approx[:, 0]
		target_moduli = np.abs(state)
		final_generated_state = generated_state_moduli

		if args.state:
			print("\n" + "="*30 + " PHASE TRAINING " + "="*30)
			print(f"Livello N={args.n_qubits} [Z-factor su {args.n_qubits} qubits]")

			b1, g0, alpha_total = b_from_state_phases_mean(state)
			SU_phase_target = np.diag(np.exp(1j * b1))

			if debug.DEBUG_LEVELS_MATRICES:
				det_phase = np.prod(np.diag(SU_phase_target))
				print(f"Determinant SU_phase_target: {det_phase:.5f}")

			ideal_module_name = f'circuits.ideal_circuitN{args.n_qubits}'
			ideal_module = importlib.import_module(ideal_module_name)
			circuit_func = getattr(ideal_module, "random")

			curr_X_train_phase = X_train
			max_restarts = 3

			for attempt in range(max_restarts + 1):
				if attempt > 0:
					print(f"\n--- TENTATIVO DI RESTART {attempt}/{max_restarts} PER LE FASI ---")
					curr_X_train_phase, _ = create_dataset(args)

				print("Evolving X_train to generate y_ideal_phase...")
				y_ideal_phase = [
                    circuit_func(device_tot, args.n_qubits)(x, SU_phase_target, args.device)
                    for x in curr_X_train_phase
                ]

				print("Starting QNN training for the phase components...")
				params_phase, cost_phase, SU_approx_phase, rot_count_phase, needs_restart = training(
                    curr_X_train_phase, y_ideal_phase, dir, x_max, device_tot, c, pathName,
                    True, args, IS, index, target_matrix=SU_phase_target
                )

				if not needs_restart:
					break

			traccia_phase = np.trace(np.dot(np.conj(SU_phase_target).T, SU_approx_phase))
			gate_fidelity_phase = np.abs(traccia_phase) / (2**args.n_qubits)
			print(f"Gate Fidelity (Phase Z-factor vs SU_phase_target): {gate_fidelity_phase:.8f}")

            # restore the global phase
			U_approx_phase = SU_approx_phase * np.exp(1j * alpha_total)
			print(f"Global phase ({alpha_total:.5f} rad) restored in U_approx_phase.")

			final_generated_state = U_approx_phase @ generated_state_moduli

		print("\n" + "="*30 + " FINAL EVALUATION METRICS " + "="*30)

		generated_moduli = np.abs(final_generated_state)
		generated_moduli_normalized = generated_moduli / np.linalg.norm(generated_moduli)
		fidelity_moduli = np.abs(np.vdot(target_moduli, generated_moduli_normalized))**2
		print(f"1 - fidelity_moduli (amplitude-only error): {1 - fidelity_moduli:.16e}")

		if args.state:
			fidelity_totale = np.abs(np.vdot(state, final_generated_state))**2
			print(f"1 - total fidelity (complex state error): {1 - fidelity_totale:.16e}")

		def wrap_to_pi(angle):
			return (angle + np.pi) % (2 * np.pi) - np.pi

		def phase_align(psi_t, psi_o):
			g = np.angle(np.vdot(psi_t, psi_o))
			return psi_o * np.exp(-1j * g)

		psi_out_al = phase_align(state, final_generated_state)
		l2 = np.linalg.norm(state - psi_out_al)
		linf = np.max(np.abs(state - psi_out_al))
		print(f"Phase-aligned L2 error = {l2:.3e}")
		print(f"Phase-aligned Linf error = {linf:.3e}")

		p = np.abs(state)**2
		q = np.abs(final_generated_state)**2
		tvd = 0.5 * np.sum(np.abs(p - q))
		print(f"TVD(probs) = {tvd:.3e}")

		# phase RMS error, only where the amplitude is significant
		ph_t = np.angle(state)
		ph_o = np.angle(psi_out_al)
		mask = np.abs(state) > 1e-10

		if np.any(mask):
			dph = np.array([wrap_to_pi(x) for x in (ph_o[mask] - ph_t[mask])])
			w = (np.abs(state)[mask]**2)
			phase_mse = np.sum(w * dph**2) / np.sum(w)
			print(f"Weighted phase RMS = {np.sqrt(phase_mse):.3e}")
		else:
			print("Weighted phase RMS = n/a (all magnitudes ~0)")

		rho = np.outer(state, np.conj(state))
		sigma = np.outer(final_generated_state, np.conj(final_generated_state))
		print(f"\n" + "="*30 + f" DENSITY MATRIX VERIFICATION " + "="*30)

		tr_rho = np.trace(rho)
		tr_sigma = np.trace(sigma)
		print(f"Trace Rho: {tr_rho}")
		print(f"Trace Sigma: {tr_sigma}")

		# pure states: rho == rho^2
		rho_sq = rho @ rho
		sigma_sq = sigma @ sigma
		print(f"ρ == ρ^2: {np.allclose(rho, rho_sq)}")
		print(f"σ == σ^2: {np.allclose(sigma, sigma_sq)}")

		diff = rho - sigma

		trace_distance = np.real(np.trace(sqrtm(np.dot(np.conj(diff).T, diff))))

		trace_distance_pennylane = qml.math.trace_distance(sigma, rho)

		print(f"\n" + "="*30 + f" TRACE DISTANCE " + "="*30)
		print(f"Trace Distance Error (Our): {trace_distance:.8e}")
		print(f"Trace Distance Error (PennyLane): {trace_distance_pennylane:.8e}")

		device_vis = config.set_device(args.n_qubits, args.device)
		simpli_Gray = USC.Simplification_Gray_matrix(USC.Gray_matrix(args.n_qubits - 1, False), args.n_qubits)

		@qml.qnode(device_vis)
		def full_circuit_vis():
			USC.SU_approx_total_circuit(trained_total_params, simpli_Gray, False, args.n_qubits)
			USC.SU_approx_total_circuit(params_phase, simpli_Gray, True, args.n_qubits)
			return qml.state()

		print("\n" + "="*80)
		print("EQSP-SRBB circuit (MODULUS + PHASE)")
		print("="*80)
		qml.draw_mpl(full_circuit_vis)()
		plt.savefig("circuito_finale.png", bbox_inches="tight")

	if start_time is not None:
		elapsed = int(time.time() - start_time)
		print(f"Elapsed: {elapsed // 3600}h {(elapsed % 3600) // 60}m {elapsed % 60}s")
	sys.exit()

	if args.initial_state == 'zero':
		ideal_probs = []
		print("Ideal Probabilities: ")
		for s in state:
			print(s.real**2 + s.imag**2, end=" ")
			ideal_probs.append(s.real**2 + s.imag**2)

		print("\nApproximated probabilities: ")
		print(USC.test_srbb_method(device, args.n_qubits)(U_approx, False))
		print("Hellinger Distance between ideal and approximated probabilities: ")
		print(losses.hellinger(ideal_probs, USC.test_srbb_method(device, args.n_qubits)(U_approx, False)))

	if args.state:
		U_tot = U_approx_phase @ U_approx

		dm = USC.amplitude_density(device, args.n_qubits)(state)
		print("\n\n\n\nIdeal State: ")
		print(state)
		print("Approximated state: ")
		print(USC.test_srbb_method(device, args.n_qubits)(U_tot, True))
		print("Trace distance between ideal and approximated state: ")
		print(qml.math.trace_distance(dm, USC.test_srbb_method(device, args.n_qubits)(U_tot, True, U_approxIS, initial_state, True)))

	print("\n\n\n Unitary matrix:")
	utils.format_matrix(U_approx)

	with open(dir + '_results' + '.txt', 'a') as file:
		file.write("Unitary matrix:")
		file.write(utils.format_matrix1(U_approx))
		if args.initial_state == 'zero':
			file.write("\nIdeal probs: \n")
			for prob in ideal_probs:
				file.write(str(prob) + " ")
			file.write('\nApprox probs:\n' + str(USC.test_srbb_method(device, args.n_qubits)(U_approx, False, U_approxIS, initial_state)))
			file.write('\nHellinger dist: ' + str(losses.hellinger(ideal_probs, USC.test_srbb_method(device, args.n_qubits)(U_approx, False, U_approxIS, initial_state))))

		if args.state:
			file.write('\nIdeal State:\n' + str(state))
			file.write('\nApprox State:\n' + str(USC.test_srbb_method(device, args.n_qubits)(U_tot, True, U_approxIS, initial_state)))
			file.write('\nTrace:\n' + str(qml.math.trace_distance(dm, USC.test_srbb_method(device, args.n_qubits)(U_tot, True, U_approxIS, initial_state, True))))
		if not args.only_test:
			file.write('\ntime: ' + str(elapsed_time))
		file.write('\n\n')

	return U_tot, initial_state


def callback(params):
	"""
		Used with Nelder Mead to print parameters

		Args:
			params (np.array): trained theta angles
	"""
	print("Current params:", params)

def cost(params, X, Y_ideal, n_qubit, loss, x_max, rot_count, opt, state, device, initial_state):
	"""
	Choose which cost function to calculate
	
	Args:
		params (np.array): List of theta parameters just trained
		X (): the training dataset
		Y_ideal (): the ideal density matrices
		n_qubit (int): number of qubits
		loss (str): which loss to use
		x_max (int): number of ProdT_factors and M_factors
		rot_count (int): number of rot 
		opt (str): selected optimizer: 'Adam' or 'Nelder_Mead'
		state (bool): if true train the phase, if false train the modulus

	Returns:
		loss: the loss value 
	
	"""
	use_pure_diag = not state

	if loss == 'trace_distance' or loss == 'fidelity':

		predictions = [USC.make_circuit_qnode(device, n_qubit)(params, x_max, rot_count, X[i], [], initial_state, state, target_level=n_qubit, pure_diagonal=use_pure_diag) for i in range(len(X))]

		predictions, states, probs = zip(*predictions)
		predictions, states, probs = list(predictions), list(states), list(probs)

		if loss == 'trace_distance':
			return losses.traceDistanceLoss(Y_ideal, predictions)
		elif loss == 'fidelity':
			return losses.fidelityLoss(Y_ideal, predictions)

def training(X_train, Y_ideal, dir, x_max, device, circuit, pathName, state, args, initial_state, index, target_matrix=None):
    params, rot_count = USC.Theta_array_gen(state, args.n_qubits, single_level=True)

    if args.opt=='Adam':
        opt=qml.AdamOptimizer(stepsize=args.lr)
    elif args.opt=='GDO':
        opt=qml.GradientDescentOptimizer(stepsize=args.lr)
    else:
        opt=qml.QNGOptimizer(stepsize=args.lr)

    epoca_decay = int(args.epochs * 0.8)
    epoca_controllo = 15

    current_batch_size = args.batch_size

    for e in range(args.epochs):
        use_pure_diag = not state
        cost_epoch = 0.0
        num_batches = 0

        for b in range(0, len(X_train), current_batch_size):
            if (b + current_batch_size) <= len(X_train):
                X_batch = [X_train[i] for i in range(b, b + current_batch_size)]
                Y_batch = [Y_ideal[i] for i in range(b, b + current_batch_size)]
            else:
                X_batch = [X_train[i] for i in range(b, len(X_train))]
                Y_batch = [Y_ideal[i] for i in range(b, len(X_train))]

            if args.opt == 'Adam':
                params, cost_new = opt.step_and_cost(lambda v: cost(v, X_batch, Y_batch, args.n_qubits, args.loss, x_max, rot_count, args.opt, state, device, initial_state), params)
            cost_epoch += cost_new
            num_batches += 1

        cost_epoch /= num_batches
        print(f"EPOCH: {e} | cost: {cost_epoch:.8e}")

        # restart if the level is stuck at the check epoch
        if e == epoca_controllo and target_matrix is not None:
            SU_approx_current = qml.matrix(USC.make_circuit_qnode(device, args.n_qubits))(params, x_max, rot_count, [], [], initial_state, state, target_level=args.n_qubits, pure_diagonal=use_pure_diag)
            traccia = np.trace(np.dot(np.conj(target_matrix).T, SU_approx_current))
            gate_fidelity_corrente = np.abs(traccia) / (2**args.n_qubits)

            print(f"--- Checking epoch {e} | Gate Fidelity value: {gate_fidelity_corrente:.6f} ---")

            if gate_fidelity_corrente < 0.9999:
                print("Restarting...")
                return params, cost_epoch, None, rot_count, True

    print("Training completed.")
    SU_approx = qml.matrix(USC.make_circuit_qnode(device, args.n_qubits))(params, x_max, rot_count, [], [], initial_state, state, target_level=args.n_qubits, pure_diagonal=use_pure_diag)

    if not state:
        fileParams = open(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/' + 'paramsModulo' + pathName + '.obj', 'wb')
    else:
        fileParams = open(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/' + 'paramsPhase' + pathName + '.obj', 'wb')

    pickle.dump(params, fileParams)
    fileParams.close()

    if state:
        print(" ")
        fileu_app = open(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/' + 'SU_appPhase' + pathName + '.obj', 'wb')
        file_rot_count = open(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/' + 'rot_countPhase' + pathName + '.obj', 'wb')
        pickle.dump(SU_approx, fileu_app)
        fileu_app.close()
        pickle.dump(rot_count, file_rot_count)
        file_rot_count.close()
        return params, cost_epoch, SU_approx, rot_count, False
    else:
        fileu_app = open(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/' + 'SU_appModulo' + pathName + '.obj', 'wb')
        file_rot_count = open(args.path + str(args.n_qubits) + 'qubit/' + str(index) + '/' + 'rot_countModulo' + pathName + '.obj', 'wb')
        pickle.dump(SU_approx, fileu_app)
        fileu_app.close()
        pickle.dump(rot_count, file_rot_count)
        file_rot_count.close()
        return params, cost_epoch, SU_approx, rot_count, False
