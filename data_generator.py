import numpy as np
import random

# Pauli operators
PAULIS = ['I', 'X', 'Y', 'Z']
PAULI_TO_IDX = {p: i for i, p in enumerate(PAULIS)}

# Generate 1D repetition code stabilizers for n qubits (bit parity and phase parity)
def generate_1d_stabilizers(n):
    bit_stabilizers = []
    phase_stabilizers = []
    # Bit parity stabilizers: Z_i Z_{i+1}
    for i in range(n-1):
        stab = ['I'] * n
        stab[i] = 'Z'
        stab[i+1] = 'Z'
        bit_stabilizers.append(stab)
    # Phase parity stabilizers: X_i X_{i+1}
    for i in range(n-1):
        stab = ['I'] * n
        stab[i] = 'X'
        stab[i+1] = 'X'
        phase_stabilizers.append(stab)
    return bit_stabilizers + phase_stabilizers

def single_anticommute(pa, pb):
    if pa == 'I' or pb == 'I' or pa == pb:
        return False
    return pa != pb

def multi_anticommute(E, S):
    count = 0
    for e, s in zip(E, S):
        if single_anticommute(e,s):
            count += 1
    return (count % 2) == 1

def sample_error(n, p_x, p_z):
    error = []
    for _ in range(n):
        x = random.random() < p_x
        z = random.random() < p_z
        if x and z:
            error.append('Y')
        elif x:
            error.append('X')
        elif z:
            error.append('Z')
        else:
            error.append('I')
    return error

def syndrome_from_error(E, stabilizers):
    s = [1 if multi_anticommute(E, stab) else 0 for stab in stabilizers]
    return np.array(s, dtype=np.int64)

def minimal_correction_label_from_error(E):
    return np.array([PAULI_TO_IDX[e] for e in E], dtype=np.int64)

def generate_dataset(n_samples, n_qubits, p_x, p_z, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    stabilizers = generate_1d_stabilizers(n_qubits)
    X = []
    Y = []
    for _ in range(n_samples):
        E = sample_error(n_qubits, p_x, p_z)
        s = syndrome_from_error(E, stabilizers)
        label = minimal_correction_label_from_error(E)
        X.append(s)
        Y.append(label)
    X = np.vstack(X)
    Y = np.vstack(Y)
    return X, Y, stabilizers

if __name__ == "__main__":
    N = 10000
    n_qubits = 10
    p_x = 0.05
    p_z = 0.03
    X, Y, stabilizers = generate_dataset(N, n_qubits, p_x, p_z)

    print(f"Syndrome shape (samples, syndrome_length): {X.shape}")
    print(f"Labels shape (samples, qubits): {Y.shape}")
    print(f"Number of stabilizers (syndrome length): {len(stabilizers)}")
