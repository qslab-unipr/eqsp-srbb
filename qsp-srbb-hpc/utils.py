import numpy as np
from math import acos
import pennylane as qml


def format_matrix(matrix):
	M=('\n'.join(''.join('{:11}'.format(np.round(item,1)) for item in row) for row in matrix))
	return M

def format_matrix1(matrix):

	M=('\n'.join(''.join('{:21}'.format(np.round(item, 20)) for item in row) for row in matrix))
	return str(M)

def format_matrix2(matrix):

	M=('\n\n'.join(''.join('{:21}'.format(np.round(item, 20)) for item in row) for row in matrix))
	return print(M)

def create_dataset(args):
	"""
	Create the training dataset if fidelity or trace distance are selected as loss function
	
	Args:
		args (): given arguments

	Returns:
		X_train (): training set
		X_test (): test set
	"""
	# Step 1: normalized complex random vectors for training
	X_train=[]
	for i in range(args.num_samples):
		real_part=np.random.normal(size=2**args.n_qubits)
		imag_part=np.random.normal(size=2**args.n_qubits)
		random_complex_vector=real_part+1j*imag_part
		norm=np.linalg.norm(random_complex_vector)
		normalized_vector=random_complex_vector/norm
		X_train.append(normalized_vector)

	# Step 2: normalized complex random vectors for testing
	X_test=[]
	for i in range(args.test_size):
		real_part=np.random.normal(size=2**args.n_qubits)
		imag_part=np.random.normal(size=2**args.n_qubits)
		random_complex_vector=real_part+1j*imag_part
		norm=np.linalg.norm(random_complex_vector)
		normalized_vector=random_complex_vector/norm
		X_test.append(normalized_vector)

	return X_train,X_test

def bitstring(i: int, n: int) -> str:
    return format(i, f"0{n}b")

def print_state_components(unit_vector: np.ndarray, n: int, *, atol=1e-14):
    print("\n=== TARGET STATE COMPONENTS ===")
    for i, amp in enumerate(unit_vector):
        r = abs(amp)
        phi = np.angle(amp)
        if r < atol:
            phi = 0.0
        print(f"|{bitstring(i,n)}>  amp={amp.real:+.6e}{amp.imag:+.6e}j   |amp|={r:.6e}   phase={phi:+.6f} rad")

def cartesian_to_polar(vector):
    magnitudes = np.abs(vector)
    angles = np.angle(vector)
    return magnitudes, angles

class Node:
    def __init__(self, value, arc):
        self._value = value # Value of the node
        self._arc_val = arc # Value of the arc from node to parent
        self._children = [] # Children nodes

    def addChild(self, node: 'Node'):
        self._children.append(node)

    def nodeVal(self) -> float: # Value of the node
        return self._value

    def arcVal(self) -> str: # Value of the arc
        return self._arc_val

    def explore(self, string : str) -> float: # Explore the tree recursively down to the desired state
        if not string:
            return self.nodeVal()

        token = string[0]
        for childe in self._children:
            if childe.arcVal() == token:
                return childe.explore(string[1:])

    def printTree(self, depth : int = 0):
        for childe in self._children:
            childe.printTree(depth + 1)
        ind = '-' * depth
        print(ind + str(self.nodeVal()))

def generateBinTree(vector_v : list, bit : str, k : int): # Generate a binary search tree of depth 'k' from a list of coefficients
    value = np.linalg.norm(vector_v, ord = 2)
    node = Node(value, bit)

    if k != 0:
        vector0 = vector_v[:len(vector_v)//2]
        vector1 = vector_v[len(vector_v)//2:]

        node.addChild(generateBinTree(vector0, '0', k - 1))
        node.addChild(generateBinTree(vector1, '1', k - 1))

    return node

def encodeMultiplexor(binary_vector : np.ndarray, n : int) -> np.ndarray: # Generate all the binary strings to use for the exploration of the binary tree
    n = n - 1

    if n == 0:
        return binary_vector

    elem_0 = '0' + binary_vector[-1]
    branch_0 = np.append(binary_vector, elem_0)
    branch_0 = encodeMultiplexor(branch_0, n)

    elem_1 = '1' + binary_vector[-1]
    branch_1 = np.append(binary_vector, elem_1)
    branch_1 = encodeMultiplexor(branch_1, n)

    binary_vector = np.union1d(branch_0, branch_1)

    return binary_vector

def generateThetaVect(unit_vector : np.ndarray, n : int): # Generate the theta vector of a multiplexor from its binary strings
    theta = np.array([])

    binary_strings = encodeMultiplexor(np.array(['0']), n)
    binary_strings = sorted(binary_strings, key=len)

    bst = generateBinTree(unit_vector, None, n)

    for child_string in binary_strings:

        parent_string = child_string[:-1]
        child = bst.explore(child_string)
        parent = bst.explore(parent_string)

        if parent == 0:
            theta = np.append(theta, acos(0))
        else:
            theta = np.append(theta, acos(child / parent))

    return theta

def print_theta_grouped(theta_vector: np.ndarray, N: int):
    print("\n=== THETA VECTOR FROM BST (FULL) ===")
    print(theta_vector)

    print("\n=== THETA VECTOR GROUPED BY LEVEL ===")
    print(f"level 0: theta0 = {theta_vector[0]:+.3e}  (single Ry)")
    start = 1
    for l in range(1, N):
        count = 2**l
        block = theta_vector[start:start+count]
        print(f"level {l}: thetas[{start}:{start+count-1}] (len={count}) = {block}")
        start += count

def wrap_to_pi(x: np.ndarray) -> np.ndarray:
    """Map angles to (-pi, pi]."""
    return (x + np.pi) % (2*np.pi) - np.pi


def circular_mean_phase(phases: np.ndarray) -> float:
    """
    Circular mean of angles: arg(sum exp(i*phi)).
    Returns a value in (-pi, pi].
    """
    z = np.sum(np.exp(1j * phases))
    # if z ~ 0, mean direction is undefined; choose 0
    if np.abs(z) < 1e-15:
        return 0.0
    return float(np.angle(z))


def b_from_state_phases_mean(unit_vector: np.ndarray, eps: float = 1e-14) -> tuple[np.ndarray, float, float]:
    """
    Build b_phase (len=2^N) for the linear system M_N @ x = b_phase,
    using a *clean* global phase choice based on the circular mean of phases.

    Steps:
      1) extract phases phi_j = arg(a_j); set phi_j=0 if |a_j|<eps (phase irrelevant)
      2) choose global phase g0 as circular mean of phi
      3) b = wrap(phi - g0)
      4) enforce solvability: sum(b)=0 by subtracting mean(b), then wrap again

    Returns:
      b_phase: float array length 2^N, with mean ~ 0 (exact up to floating error)
      g0: global phase removed (rad)
    """
    v = np.asarray(unit_vector, dtype=complex)
    r = np.abs(v)
    phi = np.angle(v)

    # phase undefined if the amplitude is ~0: set to 0 (physically irrelevant)
    phi = np.where(r < eps, 0.0, phi)

    g0 = circular_mean_phase(phi)
    print(f"Circular mean phase g0: {g0:+.9e}")
    b0 = wrap_to_pi(phi - g0)

    # SU solvability constraint: 1^T b = 0
    mu  = float(np.mean(b0))
    print(f"Mean on b0, named mu: {mu}")
    b1  = b0 - mu
    alpha_total = g0 + mu              # total global phase removed
    print(f"Total global phase (g0+mu) removed: {alpha_total}")

    diag_equivalence_checks(phi, b1, alpha=alpha_total, label="explicit alpha")

    return b1.astype(float), g0, alpha_total

def diag_equivalence_checks(phi, b_final, alpha=None, eps=1e-12, label=""):
    """
    phi: original phases (float), any range
    b_final: final phases passed to the solver (float)
    alpha: total global phase removed; estimated if None
    """

    D_target = np.exp(1j * phi)
    D_out = np.exp(1j * b_final)

    # alpha minimizing ||D_out - e^{-i alpha} D_target||: arg(sum_k D_out_k * conj(D_target_k))
    if alpha is None:
        z = np.vdot(D_target, D_out)
        alpha = -np.angle(z)

    D_corr = np.exp(-1j * alpha) * D_target

    err_inf = np.max(np.abs(D_out - D_corr))
    err_rms = np.sqrt(np.mean(np.abs(D_out - D_corr)**2))

    # residual phase per component (~0 after the global correction)
    residual = np.angle(D_out * np.conj(D_corr))
    residual = wrap_to_pi(residual)

    ok = err_inf < eps
    print(f"[{label}] equivalent up to global phase? {ok}")

    score, ov = check_overlap(D_target, D_out)
    print("\nGlobal-phase-invariant score =", score)
    print("Estimated alpha =", -np.angle(ov))

    return alpha, err_inf, residual

def check_overlap(D_target, D_out):
    # both are complex vectors with |component| = 1
    ov = np.vdot(D_target, D_out)
    score = np.abs(ov) / len(D_target)     # in [0,1]
    return score, ov

def check_y_ideal_density(X_level, y_ideal_level, U_level, atol=1e-10, rtol=1e-10):
    # Check y_ideal_k of one level against U_k applied to X_train
    max_abs = 0.0
    max_fro = 0.0

    for i, x in enumerate(X_level):
        state = U_level @ x
        rho_alg = np.outer(state, np.conjugate(state))
        rho_pl  = y_ideal_level[i]

        diff = rho_pl - rho_alg
        max_abs = max(max_abs, np.max(np.abs(diff)))
        max_fro = max(max_fro, np.linalg.norm(diff, ord="fro"))

        if not np.allclose(rho_pl, rho_alg, atol=atol, rtol=rtol):
            return False, {"first_bad_index": i, "max_abs": max_abs, "max_fro": max_fro}

    return True, {"max_abs": max_abs, "max_fro": max_fro}

def print_qsp_circuit(qnode, paramsMod, paramsPhase, state=True, initial_state=None, title=None):
    """
    Print the QSP-SRBB circuit with the current parameters.
    state=True -> returns the statevector
    """
    if title is not None:
        print("\n" + "=" * 80)
        print(title)
        print("=" * 80)

    drawer = qml.draw(qnode)
    print(
        drawer(
            paramsMod,
            paramsPhase,
            state,
            initial_state,
            False
        )
    )

def b_from_theta_level(theta_vector: np.ndarray, level_l: int) -> np.ndarray:
    """
    Build b for the modulus-UCG level 'l' (with l>=1).
    Convention of qspParameters_mod:

      angles = theta_have_index = theta_vector[2^l + p - 1],  p=0..2^l-1
      b = [-angle1,+angle1, -angle2,+angle2, ...]  (length 2^(l+1))

    This corresponds to a diagonal diag(exp(-i*angle), exp(+i*angle)) repeated.
    """
    if level_l < 1:
        raise ValueError("level_l must be >= 1 (level 0 is the single Ry).")

    theta_vector = np.asarray(theta_vector, dtype=float)
    angles = []
    for p in range(2**level_l):
        angles.append(theta_vector[(2**level_l) + p - 1])

    b = np.empty(2 * len(angles), dtype=float)
    for j, a in enumerate(angles):
        b[2*j] = -a
        b[2*j + 1] = +a
    return b
